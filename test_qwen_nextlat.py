import unittest

import torch
from transformers import Qwen3_5TextConfig

from qwen_nextlat import (
    Dynamics,
    Qwen3_5ForCausalLM,
    backward,
    evaluate,
    speculate,
    updates,
    wsd,
)


class TestNextLat(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        config = Qwen3_5TextConfig(
            vocab_size=48,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            layer_types=["linear_attention", "full_attention"],
            rope_parameters={"rope_type": "default", "mrope_section": [2, 1, 1]},
            tie_word_embeddings=True,
        )
        self.model = Qwen3_5ForCausalLM(config).eval()
        self.draft = Dynamics(32, 64)
        self.ids = torch.tensor([[2, 7, 3, 1, 9, 8, 6, 4]])

    def test_chunk_gradients(self):
        def run(chunk):
            self.model.zero_grad()
            self.draft.zero_grad()
            metrics = backward(self.model, self.draft, self.ids, 3, chunk, True)
            params = list(self.model.parameters()) + list(self.draft.parameters())
            return torch.tensor(metrics), torch.cat([p.grad.flatten() for p in params])

        torch.testing.assert_close(run(2), run(8), atol=1e-6, rtol=1e-4)

    def test_accumulated_batch(self):
        ids = torch.cat([self.ids, self.ids.flip(1)])
        params = list(self.model.parameters()) + list(self.draft.parameters())

        def grads():
            return torch.cat([p.grad.flatten() for p in params])

        backward(self.model, self.draft, ids, 2, 6, True)
        combined = grads()
        self.model.zero_grad()
        self.draft.zero_grad()
        for row in ids:
            backward(self.model, self.draft, row[None], 2, 3, True, loss_weight=0.5)
        torch.testing.assert_close(combined, grads(), atol=1e-6, rtol=1e-4)

    def test_budget(self):
        rows = [[0] * 513] * 19531 + [[0] * 129]
        sizes = [
            sum(len(r) - 1 for batch in group for r in batch)
            for group in updates(rows, 4, 4, 10000000)
        ]
        self.assertEqual(sizes, [8192] * 1220 + [5760])
        self.assertEqual([wsd(x) for x in (0, 0.05, 0.5, 1)], [0, 1, 1, 0.1])

    def test_joint_update(self):
        self.model.train()
        layer = self.model.model.layers[0].mlp.down_proj.weight
        head = self.draft.mlp[0].weight
        original = [p.detach().clone() for p in (layer, head)]
        logits = self.model(self.ids[:, :-1], use_cache=False).logits
        ntp = torch.nn.functional.cross_entropy(logits[0], self.ids[0, 1:])
        (ntp_grad,) = torch.autograd.grad(ntp, layer)
        backward(self.model, self.draft, self.ids, 2, 3, True)
        # Check that auxiliary gradients actually reach the transformer.
        self.assertGreater((layer.grad - ntp_grad).norm().item(), 1e-6)
        torch.optim.SGD([layer, head], lr=0.1).step()
        for before, after in zip(original, (layer, head)):
            self.assertFalse(torch.equal(before, after))

    def test_validation(self):
        self.model.train()
        blocks = [self.ids[0].tolist(), self.ids[0, :5].tolist()]
        a = evaluate(self.model, self.draft, blocks, 2, 2)
        b = evaluate(self.model, self.draft, blocks, 2, 8)
        self.assertTrue(self.model.training and self.draft.training)
        self.assertEqual(a["validation_tokens"], 11)
        self.assertGreater(a["ppl"], 1)
        self.assertTrue(0 <= a["agreement_2"] <= 1)
        for key in a:
            self.assertAlmostEqual(a[key], b[key], places=4)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_frozen(self):
        self.model.requires_grad_(False)
        backward(self.model, self.draft, self.ids, 2, 3, False)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertGreater(self.draft.mlp[0].weight.grad.norm().item(), 0)

    @torch.inference_mode()
    def test_greedy(self):
        ref = self.model.generate(
            self.ids,
            max_new_tokens=8,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )[0, -8:].tolist()
        for scale in (0, 100):
            self.draft.mlp[-1].weight.mul_(0).normal_(std=scale)
            got, accepted, proposed = speculate(
                self.model, self.draft, self.ids, 8, 3, set()
            )
            self.assertEqual(got, ref)
            if scale:
                self.assertLess(accepted, proposed)
            else:
                self.assertGreater(accepted, 0)
        self.assertEqual(
            speculate(self.model, self.draft, self.ids, 8, 3, {ref[0]})[0], ref[:1]
        )


if __name__ == "__main__":
    unittest.main()
