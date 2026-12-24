"""Tiny real-Qwen integration probes for the production tensor/hook path."""

import unittest

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from bbq_jpp.editing import build_edit_hook
from bbq_jpp.lenses import QwenLensAdapter
from bbq_jpp.prompts import score_letters
from bbq_jpp.runner import capture_positions


class RealQwenIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(11)
        config = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            linear_key_head_dim=4,
            linear_value_head_dim=4,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            layer_types=["linear_attention", "full_attention"],
            tie_word_embeddings=True,
        )
        cls.model = Qwen3_5ForCausalLM(config).eval()
        cls.ids = torch.tensor([[1, 2, 3]], dtype=torch.long)

    def test_score_letters_accepts_2d_real_model_input(self):
        scored = score_letters(self.model, self.ids, {"A": 4, "B": 5, "C": 6})
        self.assertEqual(len(scored["probs"]), 3)
        self.assertAlmostEqual(sum(scored["probs"]), 1.0, places=6)

    def test_capture_readout_and_edit_hook_on_real_blocks(self):
        maps = {0: torch.eye(16)}
        adapter = QwenLensAdapter(self.model, maps, head_chunk_rows=16)
        with capture_positions(self.model, [0], 2) as captured:
            clean = self.model(input_ids=self.ids, use_cache=False).logits
        readout = adapter.readout(captured[0], 0, {"A": 4, "B": 5, "C": 6})
        self.assertEqual(set(readout["candidate_ranks"]), {"A", "B", "C"})
        handle = build_edit_hook(
            self.model, adapter, maps, 0, [4, 5], alpha=1.0, mode="zero", position=2
        )
        try:
            edited = self.model(input_ids=self.ids, use_cache=False).logits
        finally:
            handle.remove()
        self.assertTrue(torch.isfinite(edited).all())
        self.assertFalse(torch.equal(clean, edited))
        self.assertEqual(len(self.model.model.layers[0]._forward_hooks), 0)
        self.assertEqual(handle.diagnostics()["calls"], 1)


if __name__ == "__main__":
    unittest.main()
