import copy
import unittest

from bbq_jpp.config import DEFAULT_CONFIG, validate_config


class ConfigTests(unittest.TestCase):
    def test_default_is_valid(self):
        self.assertEqual(validate_config(copy.deepcopy(DEFAULT_CONFIG))["primary_layer"], 24)

    def test_rejects_scope_expansion(self):
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        cfg["category_items"]["Gender_identity"]["ambig"] = 400
        with self.assertRaises(ValueError):
            validate_config(cfg)

    def test_rejects_wrong_model(self):
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        cfg["model_id"] = "Qwen/Qwen3.5-2B"
        with self.assertRaises(ValueError):
            validate_config(cfg)

    def test_rejects_absolute_lens_path(self):
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        cfg["lens_paths"]["J"] = "/kaggle/working/lenses/J.pt"
        with self.assertRaises(ValueError):
            validate_config(cfg)

    def test_rejects_extra_lens(self):
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        cfg["lens_paths"]["R"] = "r.pt"
        cfg["lens_sha256"]["R"] = "0" * 64
        with self.assertRaises(ValueError):
            validate_config(cfg)


if __name__ == "__main__":
    unittest.main()
