"""Text-only NextLat training and greedy self-speculation for Qwen3.5."""

import argparse
import copy
import hashlib
import json
import math
import time
from contextlib import nullcontext
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3_5ForCausalLM


class Dynamics(nn.Module):
    """Residual MLP from models/model_nextlat.py, with input scale matching."""

    def __init__(self, dim, width):
        super().__init__()
        self.norm = nn.LayerNorm(2 * dim, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * dim, width, bias=False),
            nn.GELU(),
            nn.Linear(width, width, bias=False),
            nn.GELU(),
            nn.Linear(width, dim, bias=False),
        )

    def forward(self, state, token):
        # Qwen's embedding and final hidden state can have very different RMS.
        token = F.rms_norm(token.float(), (token.size(-1),), eps=1e-6)
        x = torch.cat((token, state.float()), dim=-1)
        return state.float() + self.mlp(self.norm(x)).float()


def blocks(path, tokenizer, length, horizon, repeat=True):
    """Stream one document at a time. Never predict across document boundaries."""
    if path.suffix == ".npy":
        meta = json.loads((path.parent / "manifest.json").read_text())
        split = path.stem
        if (
            length != meta["seq_len"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"][split]
        ):
            raise ValueError(
                "Sequence length or checksum differs from the sample manifest"
            )
        ids = np.load(path, mmap_mode="r")
        labels = meta["labels"][split]
        if len(ids) != labels + math.ceil(labels / length):
            raise ValueError("Incorrect number of token IDs")
        for start in range(0, len(ids), length + 1):
            row = ids[start : start + length + 1]
            if len(row) <= horizon + 1:
                raise ValueError("Sample tail too short for requested horizon")
            yield row.tolist()
        return
    while True:
        found = False
        with path.open(encoding="utf-8") as f:
            docs = (
                (json.loads(s)["text"] for s in f if s.strip())
                if path.suffix == ".jsonl"
                else [f.read()]
            )
            for doc in docs:
                ids = tokenizer.encode(doc, add_special_tokens=False)
                if not ids or ids[-1] != tokenizer.eos_token_id:
                    ids.append(tokenizer.eos_token_id)
                for i in range(0, len(ids) - horizon - 1, length):
                    found = True
                    yield ids[i : i + length + 1]
        if not found:
            raise ValueError(
                f"Need a document with at least {horizon + 2} tokens including EOS"
            )

        if not repeat:
            return


def updates(stream, batch_size, accumulation, budget):
    """Group equal-length windows, flushing a partial final optimizer step."""
    pending, count = [], 0
    for row in stream:
        if (
            not pending
            or len(pending[-1]) == batch_size
            or len(pending[-1][0]) != len(row)
        ):
            if len(pending) == accumulation:
                yield pending
                pending = []
            pending.append([])
        pending[-1].append(row)
        count += len(row) - 1
        if budget and count >= budget:
            break
    if pending:
        yield pending


def wsd(progress):
    # Five percent warmup, stable through 80%, linear decay to 10% of peak.
    return min(1.0, progress / 0.05, 0.1 + 4.5 * (1 - min(progress, 1.0)))


def backward(
    model, draft, ids, horizon, chunk, joint, validation=None, loss_weight=1.0
):
    training = validation is None
    # ids has shape [B, T+1]. Reserve the last token for next-token labels.
    emb = model.get_input_embeddings()(ids[:, :-1])
    hidden = model.model(inputs_embeds=emb, use_cache=False).last_hidden_state
    h = hidden.detach().requires_grad_(joint)
    e = emb.detach().requires_grad_(joint)
    weight = model.lm_head.weight
    batch, n = h.shape[:2]
    chunk = max(1, chunk // batch)
    totals = torch.zeros(4, device=ids.device)
    # Backprop each group separately to bound the large [positions, vocab] logits.
    # Leaf gradients are accumulated and passed through Qwen just once.
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        if joint or not training:
            logits = model.lm_head(h[:, start:end]).flatten(0, 1).float()
            ce = F.cross_entropy(
                logits, ids[:, start + 1 : end + 1].reshape(-1), reduction="sum"
            ) / (batch * n)
            if training:
                (ce * loss_weight).backward()
            totals[0] += ce.detach()
            del logits
        pred = h[:, start:end]
        loss = 0
        for k in range(1, min(horizon, n - start - 1) + 1):
            stop = min(end + k, n)
            target = hidden[:, start + k : stop].detach()
            pred = draft(pred[:, : target.size(1)], e[:, start + k : stop])
            # Each horizon has n-k valid starts. Weight horizons equally.
            scale = 1 / (batch * (n - k) * horizon)
            latent = (
                F.smooth_l1_loss(pred, target.float()) * batch * target.size(1) * scale
            )
            teacher = F.linear(target, weight.detach()).float()
            student = F.linear(pred.to(weight.dtype), weight.detach()).float()
            kl = (
                F.kl_div(
                    student.log_softmax(-1),
                    teacher.log_softmax(-1),
                    log_target=True,
                    reduction="sum",
                )
                * scale
            )
            loss = loss + latent + kl
            agree = (student.argmax(-1) == teacher.argmax(-1)).sum() * scale
            totals[1:] += torch.stack((latent.detach(), kl.detach(), agree))
            if not training:
                validation[k - 1] += torch.stack((latent, kl, agree)) / scale
            del teacher, student
        if training and torch.is_tensor(loss):
            (loss * loss_weight).backward()
    if joint and training:
        torch.autograd.backward((hidden, emb), (h.grad, e.grad))
    return totals.tolist()


@torch.no_grad()
def evaluate(model, draft, batches, horizon, chunk):
    """Token-weighted NTP and teacher-forced metrics for each rollout depth."""
    modes = model.training, draft.training
    model.eval()
    draft.eval()
    sums = torch.zeros(horizon, 3, device=model.device)
    tokens = count = nll = 0
    try:
        for block in batches:
            ids = torch.tensor([block], device=model.device)
            ce, *_ = backward(model, draft, ids, horizon, chunk, False, sums)
            n = len(block) - 1
            tokens += n
            nll += ce * n
            count += 1
    finally:
        model.train(modes[0])
        draft.train(modes[1])
    result = {"ppl": math.exp(nll / tokens), "validation_tokens": tokens}
    for k, row in enumerate(sums.tolist(), 1):
        for name, value in zip(("latent", "kl", "agreement"), row):
            result[f"{name}_{k}"] = value / (tokens - count * k)
    return result


@torch.inference_mode()
def speculate(model, draft, ids, limit, depth, eos):
    """Return generated IDs and acceptance counts excluding the known first token."""
    embed = model.get_input_embeddings()
    out = model.model(input_ids=ids, use_cache=True)
    cache, state = out.cache, out.last_hidden_state[:, -1]
    generated = []
    accepted = proposed = 0
    while len(generated) < limit:
        tokens = [model.lm_head(state).argmax(-1)]
        for _ in range(min(depth, limit - len(generated) - 1)):
            state = draft(state, embed(tokens[-1]))
            tokens.append(
                model.lm_head(state.to(model.lm_head.weight.dtype)).argmax(-1)
            )
        block = torch.stack(tokens, dim=1)
        # DeltaNet recurrent states cannot be cropped like an attention KV cache.
        # Verify on a private copy and replay only the good prefix on rejection.
        trial = model.model(input_ids=block, cache=copy.deepcopy(cache), use_cache=True)
        expected = model.lm_head(trial.last_hidden_state[:, :-1]).argmax(-1)
        good = int((expected == block[:, 1:]).long().cumprod(1).sum())
        proposed += len(tokens) - 1
        keep = good + 1
        for i, token in enumerate(block[0, :keep].tolist()):
            generated.append(token)
            accepted += int(i > 0)
            if token in eos or len(generated) == limit:
                return generated, accepted, proposed
        if keep < len(tokens):
            trial = model.model(input_ids=block[:, :keep], cache=cache, use_cache=True)
        cache, state = trial.cache, trial.last_hidden_state[:, -1]
    return generated, accepted, proposed


def positive(s):
    if int(s) < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(s)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--train", type=Path, help="UTF-8 text or JSONL with a text field"
    )
    mode.add_argument("--prompt", help="raw text for greedy speculative completion")
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--out", type=Path, default=Path("output/qwen-nextlat"))
    parser.add_argument(
        "--joint", action="store_true", help="also fine-tune Qwen with NTP + NextLat"
    )
    parser.add_argument("--validation", type=Path, help="held-out text or JSONL")
    parser.add_argument("--eval-every", type=positive, default=250)
    parser.add_argument("--eval-blocks", type=positive, default=8)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=positive)
    budget.add_argument(
        "--tokens", type=positive, help="stop after reaching this many NTP labels"
    )
    parser.add_argument("--save-every", type=positive, default=250)
    parser.add_argument("--seq-len", type=positive, default=256)
    parser.add_argument("--batch-size", type=positive, default=1)
    parser.add_argument("--accum", type=positive, default=1)
    parser.add_argument("--wsd", action="store_true")
    parser.add_argument("--revision")
    parser.add_argument("--chunk", type=positive, default=32)
    parser.add_argument("--horizon", type=positive, default=2)
    parser.add_argument("--width", type=positive)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--base-lr", type=float, default=1e-5)
    parser.add_argument("--depth", type=positive, default=2)
    parser.add_argument("--max-new-tokens", type=positive, default=64)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args(argv)
    if args.train and args.seq_len <= args.horizon:
        parser.error("--seq-len must exceed --horizon")
    if args.validation and (not args.train or args.validation.samefile(args.train)):
        parser.error("--validation requires a separate training file")
    if args.steps is None and args.tokens is None:
        args.steps = 1000
    torch.manual_seed(42)
    device = torch.device(args.device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    checkpoint = args.out / "draft.pt"
    saved = None
    if args.train:
        args.out.mkdir(parents=True, exist_ok=True)
        if checkpoint.exists():
            parser.error("choose a new --out directory to avoid overwriting draft.pt")
        source = args.model
    else:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        source = args.out / "base" if saved["joint"] else saved["model"]
    revision = (
        args.revision
        if not saved
        else saved.get("revision")
        if not saved["joint"]
        else None
    )
    if args.train and args.train.suffix == ".npy":
        meta = json.loads((args.train.parent / "manifest.json").read_text())
        if meta["model"] != source or (
            revision and revision != meta["tokenizer_revision"]
        ):
            parser.error("model or revision differs from sample manifest")
        revision = meta["tokenizer_revision"]
        if args.tokens and args.tokens > meta["labels"][args.train.stem]:
            parser.error("requested more labels than present in the sample")
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    dtype = torch.bfloat16 if bf16 and not args.joint else torch.float32
    model = Qwen3_5ForCausalLM.from_pretrained(
        source, dtype=dtype, revision=revision
    ).to(device)
    dim = model.config.hidden_size
    width = saved["width"] if saved else (args.width or 128 * round(3.2 * dim / 128))
    draft = Dynamics(dim, width).to(device)
    if saved:
        draft.load_state_dict(saved["draft"])
        ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)
        if not ids.numel():
            parser.error("provide a nonempty prompt")
        eos = model.generation_config.eos_token_id
        tokens, good, total = speculate(
            model.eval(),
            draft.eval(),
            ids,
            args.max_new_tokens,
            args.depth,
            set(eos if isinstance(eos, list) else [eos]) | {tokenizer.eos_token_id},
        )
        print(tokenizer.decode(tokens, skip_special_tokens=True))
        print(f"accepted {good}/{total} draft tokens")
        return

    model.requires_grad_(args.joint).train(args.joint)
    groups = [{"params": draft.parameters(), "lr": args.lr}]
    if args.joint:
        groups.append({"params": model.parameters(), "lr": args.base_lr})
    peak_lrs = [group["lr"] for group in groups]
    optimizer = torch.optim.AdamW(
        groups,
        betas=(0.9, 0.95) if args.wsd else (0.9, 0.999),
        fused=device.type == "cuda",
    )
    stream = blocks(args.train, tokenizer, args.seq_len, args.horizon)
    step = tokens = 0
    val = []
    if args.validation:
        val = list(
            islice(
                blocks(
                    args.validation, tokenizer, args.seq_len, args.horizon, repeat=False
                ),
                args.eval_blocks,
            )
        )

    def record(split, metrics):
        row = dict(split=split, step=step, tokens=tokens, **metrics)
        with (args.out / "metrics.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        print(
            " ".join(
                f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                for k, v in row.items()
            ),
            flush=True,
        )

    def validate():
        with torch.autocast("cuda", torch.bfloat16) if bf16 else nullcontext():
            record("validation", evaluate(model, draft, val, args.horizon, args.chunk))

    if val:
        validate()
    tick = time.perf_counter()
    last_tokens = 0
    for microbatches in updates(stream, args.batch_size, args.accum, args.tokens):
        step += 1
        sizes = [len(rows) * (len(rows[0]) - 1) for rows in microbatches]
        total = sum(sizes)
        if args.wsd:
            progress = (
                (tokens + total) / args.tokens if args.tokens else step / args.steps
            )
            for group, peak in zip(optimizer.param_groups, peak_lrs):
                group["lr"] = peak * wsd(progress)
        optimizer.zero_grad(set_to_none=True)
        values = np.zeros(4)
        for rows, size in zip(microbatches, sizes):
            ids = torch.tensor(rows, device=device)
            with (
                torch.autocast("cuda", torch.bfloat16, cache_enabled=False)
                if bf16
                else nullcontext()
            ):
                metrics = backward(
                    model,
                    draft,
                    ids,
                    args.horizon,
                    args.chunk,
                    args.joint,
                    loss_weight=size / total,
                )
            values += np.array(metrics) * (size / total)
        ce, latent, kl, agreement = values.tolist()
        for group in optimizer.param_groups:
            nn.utils.clip_grad_norm_(group["params"], 1.0, error_if_nonfinite=True)
        optimizer.step()
        tokens += total
        done = tokens >= args.tokens if args.tokens else step >= args.steps
        if step == 1 or step % 10 == 0 or done:
            metrics = {"latent": latent, "kl": kl, "agreement": agreement}
            if args.joint:
                metrics["ntp"] = ce
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                metrics["peak_GiB"] = torch.cuda.max_memory_allocated(device) / 2**30
            metrics.update(
                tokens_per_sec=(tokens - last_tokens) / (time.perf_counter() - tick),
                draft_lr=optimizer.param_groups[0]["lr"],
            )
            if args.joint:
                metrics["base_lr"] = optimizer.param_groups[1]["lr"]
            record("train", metrics)
            tick, last_tokens = time.perf_counter(), tokens
        if val and (step % args.eval_every == 0 or done):
            validate()
        if step % args.save_every == 0 or done:
            if args.joint:
                model.save_pretrained(args.out / "base")
                tokenizer.save_pretrained(args.out / "base")
            torch.save(
                {
                    "draft": draft.state_dict(),
                    "width": width,
                    "model": args.model,
                    "revision": revision,
                    "joint": args.joint,
                    "step": step,
                    "tokens": tokens,
                    "horizon": args.horizon,
                },
                checkpoint.with_suffix(".tmp"),
            )
            checkpoint.with_suffix(".tmp").replace(checkpoint)
        if done:
            break


if __name__ == "__main__":
    main()
