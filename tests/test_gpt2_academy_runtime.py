"""Automated tests for the dedicated Academy GPT-2 Small runtime, memory manager, and training unload integration."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from src.academy.gpt2 import (
    AcademySuspendedError,
    Gpt2Config,
    Gpt2Runtime,
    get_gpt2_runtime,
)
from src.worker.protocol import EventType, RunState, WorkerEvent
from src.worker.worker_manager import WorkerManager


def test_gpt2_config_rejects_mismatched_architecture():
    cfg = Gpt2Config(
        n_layers=16,
        hidden_size=512,
        n_heads=8,
        n_kv_heads=2,
        head_dim=64,
        vocab_size=12288,
    )
    with pytest.raises(ValueError, match="GPT-2 Small"):
        cfg.validate()


def test_gpt2_config_matches_openai_gpt2_small():
    cfg = Gpt2Config()
    cfg.validate()
    desc = cfg.to_explainer_description()
    assert desc["n_layers"] == 12
    assert desc["d_model"] == 768
    assert desc["n_heads"] == 12
    assert desc["n_kv_heads"] == 12
    assert desc["d_h"] == 64
    assert desc["d_ff"] == 3072
    assert desc["attention_kind"] == "mha"
    assert desc["ffn_kind"] == "gelu_new"
    assert desc["vocab_size"] == 50257
    assert desc["max_seq_len"] == 1024
    assert desc["position_is_additive"] is True
    assert desc["tied_embeddings"] is True
    assert desc["eos_token_id"] == 50256
    assert desc["bos_token_id"] == 50256


@pytest.fixture(scope="module")
def gpt2_runtime():
    runtime = Gpt2Runtime()
    runtime.load_model()
    yield runtime
    runtime.unload_model()


def test_pretrained_gpt2_architecture_and_weights(gpt2_runtime: Gpt2Runtime):
    bundle = gpt2_runtime._bundle
    assert bundle is not None
    model = bundle.model
    assert len(model.transformer.h) == 12
    assert model.config.n_embd == 768
    assert model.config.n_head == 12
    assert model.config.vocab_size == 50257
    assert model.config.n_positions == 1024
    assert model.config.activation_function == "gelu_new"
    assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()
    assert tuple(model.transformer.h[0].attn.c_attn.weight.shape) == (768, 2304)
    assert tuple(model.transformer.h[0].mlp.c_fc.weight.shape) == (768, 3072)
    if torch.cuda.is_available():
        assert bundle.device.type == "cuda"
        assert bundle.dtype == torch.float16


def test_gpt2_visualization_forward_and_eos_correctness(gpt2_runtime: Gpt2Runtime):
    p1 = gpt2_runtime.forward_pass("The capital of France is", mode="visualization", layer_index=0, head_index=0)
    p2 = gpt2_runtime.forward_pass("Data visualization empowers users to", mode="visualization", layer_index=5, head_index=3)

    assert p1["model"]["n_layers"] == 12
    assert p1["model"]["d_model"] == 768
    assert p1["model"]["attention_kind"] == "mha"
    assert p1["tokenizer"]["vocab_size"] == 50257
    assert p1["tokenizer"]["eos_token_id"] == 50256
    assert p1["tokens"]["ids"][-1] != 50256  # Prompt must NOT auto-append EOS

    assert len(p1["logits"]) == 50257
    assert len(p2["logits"]) == 50257
    assert p1["logits"] != p2["logits"]

    # Check finite logits (valid FP16/FP32 math) and non-degenerate EOS probability
    logits_t = torch.tensor(p1["logits"], dtype=torch.float32)
    assert torch.isfinite(logits_t).all()
    probs = torch.softmax(logits_t, dim=-1)
    eos_prob = float(probs[50256].item())
    assert eos_prob < 0.5  # Real prompt "The capital of France is" should not predict 99.7% EOS!
    assert float(probs.sum().item()) == pytest.approx(1.0, abs=1e-4)

    # Check educational instrumentation structure
    assert len(p1["layers"]) == 12
    assert p1["embeddings"]["position_is_additive"] is True
    assert p1["layer"]["attention"]["kind"] == "mha"
    assert p1["layer"]["mlp"]["kind"] == "gelu_new"
    assert p1["layer"]["verification"]["ok"] is True


def test_gpt2_fast_inference_and_kv_cache_generation(gpt2_runtime: Gpt2Runtime):
    fast = gpt2_runtime.forward_pass("Hello world", mode="fast")
    assert len(fast["logits"]) == 50257
    assert fast["latency_ms"] >= 0

    gen = gpt2_runtime.generate("The quick brown fox", max_new_tokens=8, temperature=0.8, top_k=20)
    assert gen["generated_tokens"] >= 1
    assert gen["kv_cache_mb"] > 0
    assert gen["first_token_latency_ms"] >= 0
    assert gen["tokens_per_sec"] > 0
    # KV cache must be released after generation finishes
    assert gpt2_runtime.get_memory_stats()["kv_cache_mb"] == 0.0


def test_gpt2_memory_stability_and_unload(gpt2_runtime: Gpt2Runtime):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU memory measurement")

    gpt2_runtime.load_model()
    before_alloc = gpt2_runtime.get_memory_stats()["allocated_mb"]
    assert before_alloc > 100.0  # FP16 GPT-2 Small (~240 MB)

    for prompt in ("First prompt", "Second prompt", "Third prompt"):
        gpt2_runtime.forward_pass(prompt, mode="fast")
    after_alloc = gpt2_runtime.get_memory_stats()["allocated_mb"]
    # Repeated inference must not leak memory
    assert abs(after_alloc - before_alloc) < 16.0

    res = gpt2_runtime.unload_model()
    assert res["status"]["model_loaded"] is False
    assert res["status"]["state"] == "unloaded"
    assert res["status"]["reload_available"] is True
    assert res["memory"]["allocated_mb"] < 32.0

    # Reload afterwards works
    gpt2_runtime.load_model()
    assert gpt2_runtime.get_runtime_status()["model_loaded"] is True


def test_training_start_unloads_academy_and_keeps_unloaded_after_completion():
    runtime = get_gpt2_runtime()
    runtime.load_model()
    assert runtime.get_runtime_status()["model_loaded"] is True

    mgr = WorkerManager.__new__(WorkerManager)
    mgr._lock = threading.RLock()
    mgr._reap_token = 0
    mgr.current_state = RunState.IDLE
    mgr.state_machine = SimpleNamespace(force_state=lambda _s: None)
    mgr.current_run_id = None
    mgr.latest_metrics = {}
    mgr.latest_alerts = []
    mgr._subscribers = set()
    mgr._process = None
    mgr._cmd_queue = None
    mgr.db = SimpleNamespace(update_run_status=lambda *a, **kw: None, get_latest_metric=lambda *a: None)

    with patch.object(mgr, "send_command", return_value=True):
        started = mgr.start_run({"run_id": "test_run_1"})
    assert started is True

    # Academy must now be unloaded & suspended for training
    status = runtime.get_runtime_status()
    assert status["model_loaded"] is False
    assert status["state"] == "suspended_for_training"
    assert status["training_active"] is True
    with pytest.raises(AcademySuspendedError):
        runtime.forward_pass("Should be blocked while training")

    # Simulate training completion -> Academy stays unloaded with reload available
    mgr._process_event(
        WorkerEvent(event_type=EventType.RUN_COMPLETED, run_id="test_run_1", payload={}, timestamp=time.time())
    )
    after = runtime.get_runtime_status()
    assert after["model_loaded"] is False
    assert after["state"] == "unloaded"
    assert after["training_active"] is False
    assert after["reload_available"] is True

    # Explicit reload succeeds
    runtime.load_model()
    assert runtime.get_runtime_status()["model_loaded"] is True
    runtime.unload_model()


def test_race_condition_inference_vs_training_suspend():
    runtime = get_gpt2_runtime()
    runtime.load_model()

    entered = threading.Event()
    release = threading.Event()

    def slow_inference():
        runtime.memory.acquire_for_inference()
        try:
            entered.set()
            release.wait(timeout=2.0)
        finally:
            runtime.memory.release_from_inference(model_loaded=runtime._bundle is not None)

    t_inf = threading.Thread(target=slow_inference)
    t_inf.start()
    assert entered.wait(timeout=2.0)

    suspend_done = threading.Event()

    def do_suspend():
        runtime.suspend_for_training()
        suspend_done.set()

    t_sus = threading.Thread(target=do_suspend)
    t_sus.start()
    # Suspend must wait while slow_inference holds the inference slot
    time.sleep(0.05)
    assert not suspend_done.is_set()

    release.set()
    t_inf.join(timeout=2.0)
    t_sus.join(timeout=2.0)
    assert suspend_done.is_set()
    assert runtime.get_runtime_status()["state"] == "suspended_for_training"
    runtime.resume_from_training()
