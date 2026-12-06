"""Exact parameter accounting and architecture-search invariants."""

import unittest

from src.networks.architecture_search import (
    ArchitectureSearch,
    ArchitectureSearchError,
    ExactParameterModel,
    attention_layout,
    count_parameters,
    validate_attention,
)
from src.networks.estimator import BudgetAssistant, ParameterCalculator
from src.networks.factory import ModelFactory
from src.networks.validator import ArchitectureValidator

BASE = {
    "architecture_type": "hybrid_cnn_transformer",
    "vocab_size": 12288,
    "d_model": 512,
    "n_layers": 16,
    "n_q": 8,
    "n_kv": 2,
    "d_ff": 1280,
    "kernel_size": 4,
    "tied_embeddings": True,
}

QWEN3_8B = {
    "architecture_family": "decoder_only",
    "vocab_size": 151936,
    "d_model": 4096,
    "n_layers": 36,
    "n_q": 32,
    "n_kv": 8,
    "d_h": 128,
    "d_ff": 12288,
    "activation": "swiglu",
    "norm_type": "rmsnorm",
    "pos_encoding": "rope",
    "qk_norm": True,
    "tie_word_embeddings": False,
    "use_local_conv": False,
}


def assert_layout(testcase, config):
    d_model = int(config["d_model"])
    n_q = int(config["n_q"])
    n_kv = int(config["n_kv"])
    d_h = int(config["d_h"])
    testcase.assertGreater(n_q, 1)
    testcase.assertEqual(d_model % n_q, 0)
    testcase.assertEqual(n_q * d_h, d_model)
    testcase.assertGreaterEqual(n_kv, 1)
    testcase.assertLessEqual(n_kv, n_q)
    testcase.assertEqual(n_q % n_kv, 0)
    testcase.assertEqual(validate_attention(d_model, n_q, n_kv, d_h)[0], [])


class ExactParameterTests(unittest.TestCase):
    def test_qwen3_8b_reference(self):
        self.assertEqual(count_parameters(QWEN3_8B), 8_190_735_360)

    def test_exact_matches_instantiated_models(self):
        configs = [
            {
                "architecture_family": "decoder_only",
                "vocab_size": 8192,
                "d_model": 256,
                "n_layers": 2,
                "n_q": 8,
                "n_kv": 8,
                "d_h": 32,
                "d_ff": 768,
                "activation": "gelu",
                "norm_type": "layernorm",
                "pos_encoding": "learned",
                "tie_word_embeddings": False,
                "bias": True,
            },
            {
                "architecture_family": "decoder_only",
                "vocab_size": 8192,
                "d_model": 256,
                "n_layers": 2,
                "n_q": 8,
                "n_kv": 2,
                "d_h": 32,
                "d_ff": 768,
                "activation": "geglu",
                "norm_type": "rmsnorm",
                "use_local_conv": True,
                "conv_kernel_size": 3,
                "qk_norm": True,
                "tie_word_embeddings": True,
                "bias": True,
            },
            {
                "architecture_family": "decoder_only",
                "vocab_size": 8192,
                "d_model": 256,
                "n_layers": 2,
                "n_q": 8,
                "n_kv": 1,
                "d_h": 32,
                "d_ff": 768,
                "activation": "swiglu",
                "norm_type": "rmsnorm",
                "use_local_conv": True,
                "conv_kernel_size": 4,
                "tie_word_embeddings": False,
                "bias": True,
                "output_head": {"type": "classifier", "num_classes": 5},
            },
            {
                "architecture_family": "hybrid",
                "vocab_size": 8192,
                "d_model": 512,
                "n_layers": 2,
                "n_q": 8,
                "n_kv": 2,
                "d_h": 64,
                "d_ff": 1280,
                "use_local_conv": True,
                "conv_kernel_size": 4,
                "tie_word_embeddings": True,
            },
            {
                "architecture_family": "hybrid",
                "vocab_size": 8192,
                "d_model": 512,
                "n_layers": 2,
                "n_q": 8,
                "n_kv": 2,
                "d_h": 64,
                "d_ff": 1280,
                "use_local_conv": True,
                # Legacy CausalLM ignores `kernel_size` and builds with
                # conv_kernel_size=4; the exact model must mirror that.
                "kernel_size": 3,
                "tie_word_embeddings": True,
            },
        ]
        for config in configs:
            with self.subTest(config=config):
                instantiated = ModelFactory.create(dict(config)).get_num_params()
                exact = ExactParameterModel(dict(config)).total_parameters
                estimated = ParameterCalculator.calculate(dict(config))["total_parameters"]
                self.assertEqual(instantiated, exact)
                self.assertEqual(instantiated, estimated)

    def test_stored_hybrid_baseline_implies_local_conv(self):
        baseline = {
            "architecture_type": "hybrid_cnn_transformer",
            "vocab_size": 12288,
            "d_model": 512,
            "n_layers": 16,
            "n_q": 8,
            "n_kv": 2,
            "d_ff": 1280,
            "kernel_size": 4,
            "tied_embeddings": True,
        }
        exact = 48_531_968
        self.assertEqual(count_parameters(baseline), exact)
        self.assertEqual(
            ParameterCalculator.calculate(baseline)["total_parameters"], exact
        )
        self.assertEqual(ModelFactory.create(dict(baseline)).get_num_params(), exact)
        plan = BudgetAssistant.recommend(str(exact), architecture=baseline)
        self.assertEqual(plan["recommended_parameters"], exact)
        self.assertEqual(plan["config"]["n_layers"], 16)
        self.assertTrue(plan["config"]["use_local_conv"])

    def test_tied_and_untied_embeddings(self):
        base = {
            "architecture_family": "decoder_only",
            "vocab_size": 10000,
            "d_model": 128,
            "n_layers": 1,
            "n_q": 4,
            "n_kv": 2,
            "d_h": 32,
            "d_ff": 256,
        }
        tied = ExactParameterModel({**base, "tie_word_embeddings": True}).total_parameters
        untied = ExactParameterModel({**base, "tie_word_embeddings": False}).total_parameters
        self.assertEqual(untied - tied, 10000 * 128)
        alias_cfg = {**base, "tied_embeddings": False}
        alias = ExactParameterModel(alias_cfg).total_parameters
        self.assertEqual(alias, untied)
        self.assertEqual(ParameterCalculator.calculate(alias_cfg)["total_parameters"], untied)
        self.assertEqual(ModelFactory.create(alias_cfg).get_num_params(), untied)

    def test_all_mlp_types_counted(self):
        base = {
            "architecture_family": "decoder_only",
            "vocab_size": 1000,
            "d_model": 64,
            "n_layers": 2,
            "n_q": 2,
            "n_kv": 1,
            "d_h": 32,
            "d_ff": 128,
            "norm_type": "rmsnorm",
            "tie_word_embeddings": True,
        }
        totals = {
            activation: ExactParameterModel({**base, "activation": activation}).total_parameters
            for activation in ("gelu", "swiglu", "geglu")
        }
        self.assertLess(totals["gelu"], totals["swiglu"])
        self.assertEqual(
            ExactParameterModel({**base, "activation": "geglu"}).total_parameters,
            ExactParameterModel({**base, "activation": "swiglu"}).total_parameters,
        )


class AttentionValidationTests(unittest.TestCase):
    def test_layout_detection(self):
        self.assertEqual(attention_layout(8, 8), "mha")
        self.assertEqual(attention_layout(8, 1), "mqa")
        self.assertEqual(attention_layout(8, 2), "gqa")

    def test_invalid_layouts_are_rejected(self):
        cases = [
            (256, 8, 0, 32),
            (256, 0, 8, 32),
            (256, 8, 3, 32),      # non-divisible KV heads
            (255, 8, 2, 32),      # d_model not divisible by query heads
            (256, 8, 9, 32),      # more KV heads than query heads
        ]
        for d_model, n_q, n_kv, d_h in cases:
            with self.subTest(case=(d_model, n_q, n_kv, d_h)):
                self.assertTrue(validate_attention(d_model, n_q, n_kv, d_h)[0])

    def test_validator_rejects_bad_decoder_layout(self):
        errors = ArchitectureValidator.validate_config_schema(
            {
                "architecture_type": "decoder_only",
                "vocab_size": 4096,
                "d_model": 255,
                "n_layers": 8,
                "n_q": 8,
                "n_kv": 3,
                "d_ff": 768,
            }
        )
        joined = " ".join(errors).lower()
        self.assertTrue("divisible" in joined or "n_kv" in joined or "query" in joined)
        zero_heads = ArchitectureValidator.validate_config_schema(
            {
                "architecture_type": "decoder_only",
                "vocab_size": 4096,
                "d_model": 256,
                "n_layers": 4,
                "n_q": 0,
                "n_kv": 1,
                "d_ff": 512,
            }
        )
        self.assertTrue(any("n_q" in error for error in zero_heads))


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result_5b = BudgetAssistant.recommend(
            "5B", architecture=BASE, attention_type="gqa", hardware_total_vram_gb=24
        )
        cls.result_10b = BudgetAssistant.recommend(
            "10B", architecture=BASE, hardware_total_vram_gb=24
        )

    def _assert_candidate(self, candidate, target, tolerance):
        config = candidate["config"]
        assert_layout(self, config)
        self.assertEqual(candidate["attention_type"], attention_layout(config["n_q"], config["n_kv"]))
        self.assertEqual(candidate["estimated_parameters"], count_parameters(config))
        self.assertEqual(
            candidate["estimated_parameters"],
            ParameterCalculator.calculate(config)["total_parameters"],
        )
        self.assertLessEqual(candidate["relative_error"], tolerance + 1e-9)
        self.assertGreaterEqual(candidate["score"], 0)
        self.assertLessEqual(candidate["score"], 100)
        self.assertIn("parameter_accuracy", candidate["score_breakdown"])
        detail_keys = {item["key"] for item in candidate["score_details"]}
        self.assertIn("attention_layout", detail_keys)
        self.assertIn("training_memory", detail_keys)
        self.assertIsInstance(candidate["warnings"], list)

    def test_5b_gqa_is_valid_and_practical(self):
        plan = self.result_5b
        self.assertEqual(plan["target_parameters"], 5_000_000_000)
        self.assertEqual(plan["requested_attention_type"], "gqa")
        self.assertTrue(plan["candidates"])
        for candidate in plan["candidates"]:
            self._assert_candidate(candidate, 5_000_000_000, 0.02)
            self.assertEqual(candidate["attention_type"], "gqa")
            self.assertGreater(candidate["n_kv"], 1)
            self.assertLess(candidate["n_kv"], candidate["n_q"])
            self.assertIn(candidate["d_h"], (64, 128))
            self.assertNotEqual(candidate["n_q"], 59)
            self.assertEqual(candidate["n_q"] % 2, 0)
            self.assertLessEqual(candidate["n_layers"], 80)
            self.assertGreaterEqual(candidate["d_model"], 512)
            self.assertLessEqual(candidate["ffn_ratio"], 4.0)
        best = plan["candidates"][0]
        self.assertIn(best["d_model"], (3072, 3200, 3456, 3584, 4096))
        self.assertGreaterEqual(best["n_layers"], 24)

    def test_auto_shortlist_compares_three_layouts(self):
        layouts = {candidate["attention_type"] for candidate in self.result_10b["candidates"]}
        self.assertEqual(layouts, {"gqa", "mha", "mqa"})
        for candidate in self.result_10b["candidates"]:
            self._assert_candidate(candidate, 10_000_000_000, 0.02)
            self.assertIn(candidate["d_h"], (64, 128))

    def test_explicit_modes_are_never_silently_rewritten(self):
        for mode in ("mha", "mqa", "gqa"):
            with self.subTest(mode=mode):
                plan = BudgetAssistant.recommend(
                    "500M", architecture=BASE, attention_type=mode
                )
                self.assertEqual(plan["requested_attention_type"], mode)
                for candidate in plan["candidates"]:
                    n_q, n_kv = candidate["n_q"], candidate["n_kv"]
                    self.assertEqual(candidate["attention_type"], mode)
                    if mode == "mha":
                        self.assertEqual(n_kv, n_q)
                    elif mode == "mqa":
                        self.assertEqual(n_kv, 1)
                    else:
                        self.assertGreater(n_kv, 1)
                        self.assertLess(n_kv, n_q)

    def test_small_and_mid_size_targets(self):
        for target in ("10M", "20M", "100M"):
            with self.subTest(target=target):
                plan = BudgetAssistant.recommend(target, architecture=BASE)
                self.assertTrue(plan["candidates"])
                for candidate in plan["candidates"]:
                    assert_layout(self, candidate["config"])
                    self.assertEqual(
                        candidate["estimated_parameters"],
                        count_parameters(candidate["config"]),
                    )
                self.assertLess(plan["candidates"][0]["relative_error"], 0.02)

    def test_midrange_keeps_conventional_mlp_and_grouping(self):
        for target in ("500M", "3B"):
            with self.subTest(target=target):
                plan = BudgetAssistant.recommend(
                    target, architecture=BASE, hardware_total_vram_gb=24
                )
                best = plan["candidates"][0]
                self._assert_candidate(best, plan["target_parameters"], 0.02)
                self.assertIn(best["d_h"], (64, 128))
                self.assertGreaterEqual(best["ffn_ratio"], 2.5)
                self.assertLessEqual(best["ffn_ratio"], 4.2)
                if best["attention_type"] == "gqa":
                    self.assertLessEqual(best["n_q"] // best["n_kv"], 8)

    def test_recommended_config_instantiates_to_exact_count(self):
        plan = BudgetAssistant.recommend(
            10_000_000,
            architecture={
                **BASE,
                "architecture_type": "hybrid_cnn_transformer",
                "use_local_conv": True,
                # Legacy CausalLM ignores this field and builds kernel 4.
                "kernel_size": 3,
            },
        )
        config = dict(plan["config"])
        self.assertEqual(config["conv_kernel_size"], 4)
        exact = plan["recommended_parameters"]
        self.assertEqual(ModelFactory.create(config).get_num_params(), exact)
        self.assertEqual(ParameterCalculator.calculate(config)["total_parameters"], exact)
        self.assertEqual(config["n_q"] * config["d_h"], config["d_model"])

    def test_target_parser_rejects_non_finite_values(self):
        for value in (float("inf"), float("nan"), "inf", "nan"):
            with self.subTest(value=value):
                with self.assertRaises(ArchitectureSearchError):
                    ArchitectureSearch.parse_target(value)

    def test_exact_anchor_is_preserved(self):
        baseline = {
            "architecture_type": "decoder_only",
            "vocab_size": 32000,
            "d_model": 512,
            "n_layers": 8,
            "n_q": 8,
            "n_kv": 8,
            "d_ff": 2048,
            "use_local_conv": False,
            "tie_word_embeddings": True,
        }
        exact = count_parameters(baseline)
        plan = BudgetAssistant.recommend(str(exact), architecture=baseline)
        self.assertEqual(plan["recommended_parameters"], exact)
        self.assertEqual(plan["config"]["n_q"], 8)
        self.assertTrue(plan["candidates"][0]["selected"])
        shapes = {
            (
                candidate["d_model"],
                candidate["n_layers"],
                candidate["n_q"],
                candidate["n_kv"],
                candidate["d_ff"],
            )
            for candidate in plan["candidates"]
        }
        self.assertEqual(len(shapes), len(plan["candidates"]))

    def test_exact_anchor_cannot_override_explicit_layout(self):
        exact = count_parameters(BASE)
        plan = BudgetAssistant.recommend(
            str(exact), architecture=BASE, attention_type="mqa"
        )
        self.assertEqual(plan["requested_attention_type"], "mqa")
        self.assertEqual(plan["attention_mode"], "mqa")
        for candidate in plan["candidates"]:
            self.assertEqual(candidate["n_kv"], 1)

    def test_requested_sequence_length_is_honoured(self):
        plan = BudgetAssistant.recommend("100M", architecture=BASE, seq_len=4096)
        self.assertGreaterEqual(plan["config"]["max_seq_len"], 4096)
        self.assertEqual(plan["memory"]["kv_cache_context_tokens"], 4096)
        self.assertAlmostEqual(
            plan["memory"]["kv_cache_mb"],
            plan["candidates"][0]["estimated_kv_cache_mb"],
            places=2,
        )

    def test_low_vram_warning_is_explicit(self):
        plan = BudgetAssistant.recommend(
            "1B", architecture=BASE, hardware_total_vram_gb=6
        )
        text = " ".join(plan["warnings"])
        self.assertIn("Never claim that a model fits in VRAM", text)
        self.assertFalse(plan["feasibility"]["fits_training"])

    def test_without_hardware_memory_is_reported_not_scored(self):
        plan = BudgetAssistant.recommend("100M", architecture=BASE)
        self.assertIsNone(plan["feasibility"]["hardware_total_vram_gb"])
        self.assertIsNone(plan["feasibility"]["fits_training"])
        self.assertGreater(plan["memory"]["total_training_vram_gb"], 0)


if __name__ == "__main__":
    unittest.main()
