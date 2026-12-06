"""
Unit and integration tests for Network Studio (General Causal LM 48.5M Platform v2).
Verifies:
1. Component correctness (Attentions, Normalizations, Embeddings, FFNs, Convs).
2. Parameter calculation precision.
3. RTX 3060 6GB VRAM memory estimation & budget recommendations.
4. Preflight architecture validation (schema, forward, backward pass, gradient flow).
5. Network Registry CRUD operations & versioned JSON persistence.
6. Dynamic custom module loading and execution.
7. ModelFactory instantiation across all architecture families (GPT, BERT, Hybrid, MLP, CNN).
"""

import os
import json
from pathlib import Path
import pytest
import torch
import torch.nn as nn

from src.networks.components import (
    RMSNorm, get_norm_layer, RotaryEmbedding, apply_rotary_pos_emb,
    GroupedQueryAttention, StandardMLP, SwiGLUFFN, GeGLUFFN,
    CausalDepthwiseConv1d, GenericTransformerBlock, get_activation_fn
)
from src.networks.factory import ModelFactory, GenericModularNetwork
from src.networks.templates import ALL_TEMPLATES, get_template_by_id
from src.networks.estimator import ParameterCalculator, MemoryEstimator, BudgetAssistant
from src.networks.validator import ArchitectureValidator
from src.networks.registry import NetworkRegistry
from src.networks.custom_loader import CustomModuleRegistry, CustomModuleBase
from src.networks.architecture_search import (
    ArchitectureSearch,
    ExactParameterModel,
    attention_layout,
    validate_attention,
)


class TestNetworkStudioComponents:
    """Tests for foundational neural network building blocks."""

    def test_activations(self):
        x = torch.randn(2, 4)
        for act in ["relu", "gelu", "silu", "tanh", "sigmoid", "leaky_relu"]:
            fn = get_activation_fn(act)
            out = fn(x)
            assert out.shape == x.shape

    def test_rms_norm(self):
        norm = RMSNorm(dim=64)
        x = torch.randn(2, 10, 64)
        out = norm(x)
        assert out.shape == (2, 10, 64)
        var = out.pow(2).mean(-1)
        assert torch.allclose(var, torch.ones_like(var), atol=0.1)

    def test_get_norm_layer(self):
        for n_type in ["rmsnorm", "layernorm", "batchnorm", "groupnorm", "none"]:
            layer = get_norm_layer(n_type, dim=32)
            assert isinstance(layer, nn.Module)

    def test_rotary_embedding(self):
        rope = RotaryEmbedding(dim=32, max_seq_len=128)
        x = torch.randn(2, 16, 64)
        cos, sin = rope(x, seq_len=16)
        q = torch.randn(2, 4, 16, 32)
        k = torch.randn(2, 4, 16, 32)
        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape

    def test_grouped_query_attention_mha(self):
        # MHA: n_q == n_kv
        mha = GroupedQueryAttention(d_model=64, n_q=8, n_kv=8, d_h=8, causal=True)
        x = torch.randn(2, 16, 64)
        out = mha(x)
        assert out.shape == (2, 16, 64)

    def test_grouped_query_attention_gqa(self):
        # GQA: n_q = 8, n_kv = 2 (4:1 ratio)
        gqa = GroupedQueryAttention(d_model=64, n_q=8, n_kv=2, d_h=8, causal=True)
        x = torch.randn(2, 16, 64)
        out = gqa(x)
        assert out.shape == (2, 16, 64)

    def test_grouped_query_attention_mqa(self):
        # MQA: n_q = 8, n_kv = 1
        mqa = GroupedQueryAttention(d_model=64, n_q=8, n_kv=1, d_h=8, causal=True)
        x = torch.randn(2, 16, 64)
        out = mqa(x)
        assert out.shape == (2, 16, 64)

    def test_ffn_variants(self):
        x = torch.randn(2, 16, 64)
        mlp = StandardMLP(d_model=64, d_ff=256, activation="gelu")
        swiglu = SwiGLUFFN(d_model=64, d_ff=256)
        geglu = GeGLUFFN(d_model=64, d_ff=256)

        assert mlp(x).shape == (2, 16, 64)
        assert swiglu(x).shape == (2, 16, 64)
        assert geglu(x).shape == (2, 16, 64)

    def test_causal_depthwise_conv1d(self):
        conv = CausalDepthwiseConv1d(dim=64, kernel_size=3)
        x = torch.randn(2, 16, 64)
        out = conv(x)
        assert out.shape == (2, 16, 64)

    def test_transformer_block(self):
        block = GenericTransformerBlock(
            d_model=64,
            n_q=4,
            n_kv=2,
            d_ff=128,
            norm_type="rmsnorm",
            activation="swiglu",
            use_local_conv=True,
            conv_kernel_size=3,
        )
        x = torch.randn(2, 16, 64)
        out = block(x)
        assert out.shape == (2, 16, 64)


class TestModelFactoryAndTemplates:
    """Verifies that all pre-packaged templates construct valid models with exact parameter math."""

    @pytest.mark.parametrize("template_dict", ALL_TEMPLATES)
    def test_template_instantiation_and_parameter_count(self, template_dict):
        cfg = template_dict.copy()
        model = ModelFactory.create(cfg)
        assert isinstance(model, nn.Module)

        calc = ParameterCalculator.calculate(cfg)
        actual_total = sum(p.numel() for p in model.parameters())
        actual_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        assert calc["trainable_parameters"] == actual_trainable
        assert calc["total_parameters"] == actual_total
        assert actual_total > 0

    def test_general_causal_48m_exact_math(self):
        """General Causal LM 48.5M architectural baseline invariant: exactly 48,531,968 parameters."""
        cfg = get_template_by_id("general_causal_48m")
        assert cfg is not None
        model = ModelFactory.create(cfg)
        actual_total = sum(p.numel() for p in model.parameters())
        assert actual_total == 48_531_968, f"Expected 48,531,968 parameters, got {actual_total}"


class TestForwardBackwardAndGradients:
    """Verifies complete forward and backward propagation without NaN/Inf."""

    def test_causal_lm_forward_backward(self):
        cfg = get_template_by_id("mini_gpt_15m")
        assert cfg is not None
        cfg["n_layers"] = 2
        model = ModelFactory.create(cfg)
        model.train()

        tokens = torch.randint(0, cfg["vocab_size"], (2, 32), dtype=torch.long)
        targets = torch.randint(0, cfg["vocab_size"], (2, 32), dtype=torch.long)

        logits = model(tokens)
        assert logits.shape == (2, 32, cfg["vocab_size"])

        loss = nn.functional.cross_entropy(logits.view(-1, cfg["vocab_size"]), targets.view(-1))
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)

        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter {name} has no gradient"
                assert not torch.isnan(param.grad).any(), f"Parameter {name} gradient contains NaN"

    def test_masked_lm_forward_backward(self):
        cfg = get_template_by_id("bert_encoder_25m")
        assert cfg is not None
        cfg["n_layers"] = 2
        model = ModelFactory.create(cfg)
        model.train()

        tokens = torch.randint(0, cfg["vocab_size"], (2, 32), dtype=torch.long)
        logits = model(tokens)
        # BERT template has a 2-class sequence classification head
        assert logits.shape == (2, 2)

        loss = logits.sum()
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None

    def test_mlp_and_cnn_forward_backward(self):
        # MLP continuous feature model
        mlp_cfg = get_template_by_id("deep_mlp_5m")
        assert mlp_cfg is not None
        mlp_model = ModelFactory.create(mlp_cfg)
        x_mlp = torch.randn(4, 32, mlp_cfg["input_dim"])
        out_mlp = mlp_model(x_mlp)
        # Sequence classification pooled or token-level head
        out_mlp.sum().backward()

        # Conv1D continuous sequence model
        cnn_cfg = get_template_by_id("conv1d_network_4m")
        assert cnn_cfg is not None
        cnn_model = ModelFactory.create(cnn_cfg)
        x_cnn = torch.randn(4, 32, cnn_cfg["input_dim"])
        out_cnn = cnn_model(x_cnn)
        out_cnn.sum().backward()


class TestArchitectureValidator:
    """Verifies schema validation and preflight safety checks."""

    def test_valid_config_passes(self):
        cfg = get_template_by_id("mini_gpt_15m")
        assert cfg is not None
        res = ArchitectureValidator.run_preflight_check(cfg, device="cpu", batch_size=2, seq_len=16)
        assert res["valid"] is True
        assert "output_shape" in res

    def test_missing_required_fields_fails(self):
        bad_cfg = {"name": "Broken"}
        errors = ArchitectureValidator.validate_config_schema(bad_cfg)
        assert len(errors) > 0
        assert any("d_model" in err for err in errors)

    def test_dimension_mismatch_fails(self):
        cfg = get_template_by_id("mini_gpt_15m")
        assert cfg is not None
        cfg["n_q"] = 7
        cfg["n_kv"] = 2  # 7 not divisible by 2
        errors = ArchitectureValidator.validate_config_schema(cfg)
        assert len(errors) > 0
        assert any("divisible" in err for err in errors)

    def test_negative_layer_count_fails(self):
        cfg = get_template_by_id("mini_gpt_15m")
        assert cfg is not None
        cfg["n_layers"] = 0
        errors = ArchitectureValidator.validate_config_schema(cfg)
        assert len(errors) > 0


class TestMemoryEstimatorAndBudgetAssistant:
    """Tests RTX 3060 6GB VRAM allocation calculations."""

    def test_rtx3060_memory_estimation(self):
        cfg = get_template_by_id("general_causal_48m")
        assert cfg is not None
        est = MemoryEstimator.estimate(
            cfg,
            micro_batch_size=16,
            seq_len=512,
            dtype="bfloat16",
            optimizer="adamw",
        )

        assert est["hardware_target"] is not None
        assert "RTX" in est["hardware_target"] or "GPU" in est["hardware_target"] or "Accelerator" in est["hardware_target"] or "RAM" in est["hardware_target"]
        assert est["model_weights_mb"] > 0
        assert est["gradients_mb"] > 0
        assert est["optimizer_states_mb"] > 0
        assert est["total_training_vram_mb"] > 0
        assert est["safety_status"] in ["SAFE", "TIGHT", "UNLIKELY_TO_FIT"]
        assert est["total_training_vram_gb"] < 5.0

    def test_budget_assistant_presets(self):
        for budget in ["1M", "5M", "15M", "25M", "48.5M", "100M"]:
            rec = BudgetAssistant.get_preset(budget)
            assert rec is not None
            assert "d_model" in rec
            assert "n_layers" in rec
            assert "n_q" in rec

    def test_budget_assistant_recommend(self):
        rec = BudgetAssistant.recommend(target_params=20_000_000)
        assert rec is not None
        assert rec["config"]["d_model"] == 384

    def test_budget_solver_exact_baseline(self):
        cfg = get_template_by_id("general_causal_48m")
        assert cfg is not None
        rec = BudgetAssistant.recommend(target_params=48_531_968, architecture=cfg)
        assert rec["config"]["d_model"] == 512
        assert rec["config"]["n_layers"] == 16
        assert rec["config"]["n_q"] == 8
        assert rec["config"]["n_kv"] == 2
        assert rec["config"]["d_ff"] == 1280
        assert rec["recommended_parameters"] == 48_531_968

    def test_budget_solver_preserves_mqa(self):
        cfg = get_template_by_id("general_causal_48m")
        assert cfg is not None
        rec = BudgetAssistant.recommend(
            target_params=100_000_000,
            architecture=cfg,
            attention_type="mqa",
        )
        assert rec["attention_mode"] == "mqa"
        assert rec["config"]["n_kv"] == 1
        assert rec["relative_error"] < 0.01

    def test_budget_solver_string_targets(self):
        cfg = get_template_by_id("general_causal_48m")
        assert cfg is not None
        import subprocess
        import sys
        payload = json.dumps({"target_params": "100M", "architecture": cfg})
        proc = subprocess.run(
            [sys.executable, "-m", "src.networks.budget_cli"],
            input=payload,
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[1],
        )
        assert proc.returncode == 0, proc.stderr
        rec = json.loads(proc.stdout)
        assert rec["target_parameters"] == 100_000_000
        assert rec["relative_error"] < 0.01

    def test_budget_cli_forwards_search_options(self):
        import subprocess
        import sys
        payload = json.dumps(
            {
                "target_params": "500M",
                "architecture": {"vocab_size": 12288},
                "attention_type": "mqa",
                "tolerance": 0,
                "hardware_total_vram_gb": 24,
            }
        )
        proc = subprocess.run(
            [sys.executable, "-m", "src.networks.budget_cli"],
            input=payload,
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[1],
        )
        assert proc.returncode == 0, proc.stderr
        rec = json.loads(proc.stdout)
        assert rec["attention_mode"] == "mqa"
        assert rec["tolerance"] == 0
        assert rec["feasibility"]["hardware_total_vram_gb"] == 24


class TestArchitectureSearchEngine:
    """Find Best must enumerate legal attention layouts and count exactly."""

    def test_attention_layout_labels(self):
        assert attention_layout(8, 8) == "mha"
        assert attention_layout(8, 1) == "mqa"
        assert attention_layout(8, 2) == "gqa"

    def test_attention_validation_rejects_divisibility_and_width_errors(self):
        errors, _ = validate_attention(512, 8, 3, 64)
        assert errors and any("divisible" in err for err in errors)

        errors, _ = validate_attention(512, 8, 2, 32)
        assert errors and any("must equal d_model" in err for err in errors)

        errors, _ = validate_attention(512, 8, 16, 64)
        assert errors and any("cannot exceed" in err for err in errors)

        errors, _ = validate_attention(512, 8, 2, 64)
        assert errors == []

    def test_head_layouts_are_legal_for_each_requested_mode(self):
        for mode in ("mha", "mqa", "gqa"):
            layouts = ArchitectureSearch._head_layouts(512, mode, 64, {"n_kv": 2})
            assert layouts
            for n_q, n_kv, d_h in layouts:
                errors, _ = validate_attention(512, n_q, n_kv, d_h)
                assert errors == [], (mode, n_q, n_kv, d_h, errors)
                if mode == "mha":
                    assert n_kv == n_q
                elif mode == "mqa":
                    assert n_kv == 1
                else:
                    assert 1 < n_kv < n_q
                    assert n_q % n_kv == 0

    def test_exact_parameter_model_matches_factory(self):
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
                "tie_word_embeddings": True,
            },
            {
                "architecture_family": "hybrid",
                "vocab_size": 8192,
                "d_model": 256,
                "n_layers": 2,
                "n_q": 8,
                "n_kv": 2,
                "d_h": 32,
                "d_ff": 768,
                "activation": "swiglu",
                "norm_type": "rmsnorm",
                "use_local_conv": True,
                "conv_kernel_size": 4,
                "tie_word_embeddings": False,
            },
            {
                "architecture_family": "encoder_only",
                "vocab_size": 8192,
                "d_model": 256,
                "n_layers": 2,
                "n_q": 4,
                "n_kv": 2,
                "d_h": 64,
                "d_ff": 768,
                "activation": "gelu",
                "norm_type": "layernorm",
                "pos_encoding": "learned",
                "tie_word_embeddings": False,
            },
            {
                "architecture_family": "decoder_only",
                "vocab_size": 8192,
                "d_model": 256,
                "n_layers": 2,
                "n_q": 4,
                "n_kv": 2,
                "d_h": 64,
                "d_ff": 768,
                "activation": "swiglu",
                "norm_type": "rmsnorm",
                "bias": True,
                "tie_word_embeddings": False,
            },
        ]
        for cfg in configs:
            model = ModelFactory.create(dict(cfg))
            expected = model.get_num_params()
            assert ExactParameterModel(cfg).total_parameters == expected
            assert ParameterCalculator.calculate(cfg)["total_parameters"] == expected

    def test_legacy_local_conv_stack_ignores_modular_activation_and_norm(self):
        # ModelFactory sends decoder/hybrid LocalConv configs to CausalLM, which
        # always uses SwiGLU, RMSNorm, RoPE and QK-norm scale parameters.
        cfg = {
            "architecture_family": "decoder_only",
            "vocab_size": 12288,
            "d_model": 512,
            "n_layers": 2,
            "n_q": 8,
            "n_kv": 2,
            "d_h": 64,
            "d_ff": 1280,
            "use_local_conv": True,
            "conv_kernel_size": 4,
            "activation": "gelu",
            "norm_type": "layernorm",
            "pos_encoding": "learned",
        }
        expected = ModelFactory.create(dict(cfg)).get_num_params()
        assert ExactParameterModel(cfg).total_parameters == expected
        assert ParameterCalculator.calculate(cfg)["total_parameters"] == expected

    def test_tied_and_untied_heads_differ_by_exactly_one_embedding(self):
        cfg = {
            "architecture_family": "decoder_only",
            "vocab_size": 8192,
            "d_model": 256,
            "n_layers": 3,
            "n_q": 4,
            "n_kv": 2,
            "d_h": 64,
            "d_ff": 768,
            "activation": "swiglu",
            "norm_type": "rmsnorm",
            "tie_word_embeddings": True,
        }
        tied = ExactParameterModel(cfg).total_parameters
        untied_cfg = dict(cfg, tie_word_embeddings=False)
        untied = ExactParameterModel(untied_cfg).total_parameters
        assert untied - tied == cfg["vocab_size"] * cfg["d_model"]
        assert ModelFactory.create(dict(untied_cfg)).get_num_params() == untied

    def test_mlp_variants_change_count_by_exactly_one_matrix(self):
        cfg = {
            "architecture_family": "decoder_only",
            "vocab_size": 8192,
            "d_model": 256,
            "n_layers": 3,
            "n_q": 4,
            "n_kv": 2,
            "d_h": 64,
            "d_ff": 768,
            "activation": "gelu",
            "norm_type": "rmsnorm",
            "tie_word_embeddings": True,
        }
        standard = ExactParameterModel(cfg).total_parameters
        gated_cfg = dict(cfg, activation="swiglu")
        gated = ExactParameterModel(gated_cfg).total_parameters
        assert gated - standard == cfg["n_layers"] * cfg["d_model"] * cfg["d_ff"]

    @pytest.mark.parametrize(
        "target",
        ["10M", "100M", "500M", "3B", "5B", "10B"],
    )
    def test_search_targets_are_legal_and_inside_tolerance(self, target):
        base = {
            "architecture_type": "hybrid_cnn_transformer",
            "vocab_size": 12288,
            "use_local_conv": True,
            "conv_kernel_size": 4,
            "tie_word_embeddings": True,
            "max_seq_len": 2048,
        }
        rec = ArchitectureSearch.recommend(target, architecture=base, tolerance=0.02)
        cfg = rec["config"]

        assert rec["within_tolerance"] is True
        assert rec["relative_error"] <= 0.02
        errors, _ = validate_attention(
            cfg["d_model"], cfg["n_q"], cfg["n_kv"], cfg["d_h"]
        )
        assert errors == []
        assert cfg["n_q"] * cfg["d_h"] == cfg["d_model"]
        assert ExactParameterModel(cfg).total_parameters == rec["recommended_parameters"]
        assert rec["candidates"]
        assert rec["candidates"][0]["rank"] == 1
        assert rec["candidates"][0]["selected"] is True
        assert len(rec["candidates"]) >= 2

    def test_exact_anchor_preserves_current_architecture_without_explicit_d_h(self):
        base = {
            "architecture_type": "hybrid_cnn_transformer",
            "vocab_size": 12288,
            "d_model": 512,
            "n_layers": 16,
            "n_q": 8,
            "n_kv": 2,
            "d_ff": 1280,
            "kernel_size": 4,
            "use_local_conv": True,
            "tie_word_embeddings": True,
        }
        rec = ArchitectureSearch.recommend(48_531_968, architecture=base)
        cfg = rec["config"]
        assert (cfg["d_model"], cfg["n_layers"], cfg["n_q"], cfg["n_kv"]) == (
            512,
            16,
            8,
            2,
        )
        assert cfg["d_h"] == 64
        assert cfg["d_ff"] == 1280
        assert rec["recommended_parameters"] == 48_531_968

    def test_hardware_memory_fields_are_explicit(self):
        rec = ArchitectureSearch.recommend(
            "10M",
            architecture={"vocab_size": 12288, "tie_word_embeddings": True},
            hardware_total_vram_gb=6.0,
            micro_batch_size=2,
            seq_len=1024,
        )
        memory = rec["candidates"][0]["memory"]
        assert memory["kv_cache_mb"] > 0
        assert memory["full_finetune_vram_gb"] > 0
        assert memory["quantized_inference_vram_gb"] <= memory["full_finetune_vram_gb"]
        assert memory["quantized_4bit_inference_vram_gb"] <= memory[
            "quantized_inference_vram_gb"
        ]
        assert isinstance(memory["fits_training_vram"], bool)
        assert isinstance(memory["fits_quantized_inference_vram"], bool)
        assert rec["candidates"][0]["estimated_finetune_vram_gb"] > 0

    def test_qwen3_8b_reference_parameter_count(self):
        # Qwen3-8B: 36 layers, hidden 4096, 32 Q / 8 KV heads, head_dim 128,
        # SwiGLU intermediate 12288, vocab 151936, untied embeddings.
        cfg = {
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
            "use_local_conv": False,
            "qk_norm": True,
            "tie_word_embeddings": False,
            "max_seq_len": 32768,
        }
        expected = 8_190_735_360
        assert ExactParameterModel(cfg).total_parameters == expected
        assert ParameterCalculator.calculate(cfg)["total_parameters"] == expected

        rec = ArchitectureSearch.recommend(expected, architecture=cfg, tolerance=0.005)
        assert rec["within_tolerance"] is True
        assert rec["recommended_parameters"] == expected
        assert rec["config"]["d_model"] == 4096
        assert rec["config"]["n_layers"] == 36
        assert rec["config"]["n_q"] == 32
        assert rec["config"]["n_kv"] == 8
        assert rec["attention_mode"] == "gqa"


class TestNetworkRegistry:
    """Tests saving, querying, cloning, and deleting versioned network configurations."""

    def test_registry_lifecycle(self, tmp_path):
        registry = NetworkRegistry(registry_dir=tmp_path)

        # Check default template population
        networks = registry.list_networks()
        assert len(networks) >= 6

        # Create custom
        custom_cfg = get_template_by_id("mini_gpt_15m")
        assert custom_cfg is not None
        custom_cfg["id"] = "my_experiment_v1"
        custom_cfg["name"] = "My Experiment Model"
        saved = registry.save_network("my_experiment_v1", custom_cfg)
        assert saved["id"] == "my_experiment_v1"

        # Read back
        loaded = registry.get_network("my_experiment_v1")
        assert loaded is not None
        assert loaded["name"] == "My Experiment Model"

        # Clone
        cloned = registry.clone_network("my_experiment_v1", new_id="my_experiment_v2", new_name="Cloned Model")
        assert cloned is not None
        assert cloned["id"] == "my_experiment_v2"
        assert cloned["name"] == "Cloned Model"

        # Delete
        success = registry.delete_network("my_experiment_v2")
        assert success is True
        assert registry.get_network("my_experiment_v2") is None

        # Check General Causal LM cannot be deleted
        assert registry.delete_network("general_causal_48m") is False

    def test_registry_canonicalizes_tie_alias(self, tmp_path):
        registry = NetworkRegistry(registry_dir=tmp_path)
        cfg = dict(get_template_by_id("mini_gpt_15m"))
        cfg["id"] = "alias_untied"
        cfg.pop("tie_word_embeddings", None)
        cfg.pop("d_h", None)
        cfg["tied_embeddings"] = False
        saved = registry.save_network("alias_untied", cfg)
        assert saved["tie_word_embeddings"] is False
        assert saved["tied_embeddings"] is False
        assert saved["d_h"] == saved["d_model"] // saved["n_q"]
        loaded = registry.get_network("alias_untied")
        assert loaded["tie_word_embeddings"] is False
        assert loaded["total_parameters"] == ParameterCalculator.calculate(loaded)[
            "total_parameters"
        ]


class TestCustomModuleRegistry:
    """Tests dynamic discovery and loading of user modules from networks/custom/."""

    def test_load_custom_modules(self):
        registry = CustomModuleRegistry()
        modules = registry.list_modules()
        assert len(modules) >= 1
        assert any(m["module_name"] == "gated_conv_unit" for m in modules)

        mod_class = registry.get_module("gated_conv_unit")
        assert mod_class is not None
        assert issubclass(mod_class, CustomModuleBase)

        instance = mod_class(dim=64, kernel_size=3)
        x = torch.randn(2, 16, 64)
        out = instance(x)
        assert out.shape == (2, 16, 64)
