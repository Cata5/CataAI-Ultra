"""Unit tests verifying Wave 3 CausalLM KV-cache numerical equivalence."""

from __future__ import annotations

import torch

from src.model.architecture import CausalLM, ModelConfig


@torch.no_grad()
def test_causal_lm_kv_cache_matches_full_forward() -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_q=4,
        n_kv=2,
        d_h=8,
        d_ff=64,
        max_seq_len=32,
        use_local_conv=False,
    )
    model = CausalLM(cfg)
    model.eval()

    prompt = torch.randint(0, 64, (1, 5))
    next_tok = torch.randint(0, 64, (1, 1))
    full_seq = torch.cat([prompt, next_tok], dim=1)

    full_logits = model(full_seq)
    prefill_logits, past_kv = model(prompt, use_cache=True)
    step_logits, past_kv2 = model(next_tok, past_key_values=past_kv, use_cache=True)

    assert len(past_kv2) == cfg.n_layers
    assert past_kv2[0][0].shape == (1, cfg.n_kv, 6, cfg.d_h)
    torch.testing.assert_close(prefill_logits, full_logits[:, :5, :], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(step_logits, full_logits[:, 5:, :], atol=1e-5, rtol=1e-5)
