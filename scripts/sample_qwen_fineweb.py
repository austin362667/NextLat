"""Draw disjoint Qwen prediction windows from FineWeb-Edu sample-10BT."""

import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from transformers import AutoTokenizer

DATASET = "HuggingFaceFW/fineweb-edu"
REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
MODEL = "Qwen/Qwen3.5-0.8B"
TOKENIZER_REV = "2fc06364715b967f1860aea9cf38778875588b17"
LENGTH = 512
TRAIN = 10_000_000
VALID = 32_768


def read_shard(item):
    path, seed = item
    with HfFileSystem().open(path, "rb", block_size=65536) as f:
        p = pq.ParquetFile(f)
        groups = random.Random(seed).sample(range(p.num_row_groups), 4)
        docs = p.read_row_groups(groups, columns=["text"]).column(0).to_pylist()
    return groups, docs


def sample(docs, tokenizer, rng, train=TRAIN, valid=VALID):
    rng.shuffle(docs)
    seen = set()
    splits = {}
    for split, size in [("valid", valid), ("train", train)]:
        windows = []
        while size:
            if not docs:
                raise ValueError(
                    "Insufficient distinct long documents in sampled groups"
                )
            doc = docs.pop().strip()
            digest = hashlib.sha256(doc.encode()).digest()
            if digest in seen:
                continue
            seen.add(digest)
            ids = tokenizer.encode(doc, add_special_tokens=False) + [
                tokenizer.eos_token_id
            ]
            if len(ids) < LENGTH + 1:
                continue
            start = rng.randrange(len(ids) - LENGTH)
            n = min(size, LENGTH)
            windows.extend(ids[start : start + n + 1])
            size -= n
        splits[split] = np.asarray(windows, dtype="<i4")
    return splits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("output/fineweb-10m"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("use an empty output directory")
    rng = random.Random(args.seed)
    root = f"datasets/{DATASET}@{REV}/sample/10BT"
    paths = sorted(HfFileSystem().glob(root + "/*.parquet"))
    if not paths:
        raise ValueError("FineWeb-Edu shards not found")
    docs, groups = [], {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [(path, rng.getrandbits(64)) for path in paths]
        for path, (indices, rows) in zip(paths, pool.map(read_shard, jobs)):
            groups[path] = indices
            docs.extend(rows)
            print(f"Read {len(docs)} candidate documents", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=TOKENIZER_REV)
    splits = sample(docs, tokenizer, rng)
    meta = {
        "dataset": DATASET,
        "revision": REV,
        "seed": args.seed,
        "groups": groups,
        "model": MODEL,
        "tokenizer_revision": TOKENIZER_REV,
        "seq_len": LENGTH,
        "labels": {"train": TRAIN, "valid": VALID},
        "sha256": {},
    }
    for split, ids in splits.items():
        path = args.out / f"{split}.npy"
        np.save(path, ids)
        meta["sha256"][split] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.out / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(meta["labels"], meta["sha256"])


if __name__ == "__main__":
    main()
