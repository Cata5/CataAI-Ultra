"""Regression tests for the causal linear-attention normalisation fix."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.networks.component_catalog import build_component, normalize_config


def _block(causal: bool = True) -> torch.nn.Module:
    return build_component(
        "linear_attention",
        normalize_config("linear_attention", {"d_model": 8, "n_heads": 2, "causal": causal}),
    ).eval()


def _reference(module: torch.nn.Module, x: torch.Tensor, causal: bool) -> torch.Tensor:
    """Sequential definition, written independently of the fused implementation.

    y_t = sum_{s<=t} (<phi(q_t), phi(k_s)> v_s) / sum_{s<=t} <phi(q_t), phi(k_s)>
    """
    batch, seq, _ = x.shape
    heads, dim = module.n_heads, module.d_h
    phi = lambda t: F.elu(t) + 1.0
    q = phi(module.q_proj(x).view(batch, seq, heads, dim).transpose(1, 2))
    k = phi(module.k_proj(x).view(batch, seq, heads, dim).transpose(1, 2))
    v = module.v_proj(x).view(batch, seq, heads, dim).transpose(1, 2)
    scores = torch.einsum("bhsd,bhtd->bhst", q, k)
    if causal:
        mask = torch.tril(torch.ones(seq, seq, dtype=torch.bool, device=x.device))
        scores = scores.masked_fill(~mask, 0.0)
    numerator = torch.einsum("bhst,bhtd->bhsd", scores, v)
    denominator = scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    merged = (numerator / denominator).transpose(1, 2).reshape(batch, seq, heads * dim)
    return module.out_proj(merged)


def test_causal_output_matches_reference():
    torch.manual_seed(0)
    module = _block()
    x = torch.randn(2, 6, 8)
    with torch.no_grad():
        out = module(x)
    assert torch.allclose(out, _reference(module, x, causal=True), atol=1e-5)


def test_causal_prefix_is_unchanged_by_future_tokens():
    torch.manual_seed(1)
    module = _block()
    x = torch.randn(1, 7, 8)
    with torch.no_grad():
        full = module(x)
        prefix = module(x[:, :4])
    assert torch.allclose(full[:, :4], prefix, atol=1e-6)


def test_non_causal_matches_bidirectional_reference():
    torch.manual_seed(2)
    module = _block(causal=False)
    x = torch.randn(2, 5, 8)
    with torch.no_grad():
        out = module(x)
    assert torch.allclose(out, _reference(module, x, causal=False), atol=1e-5)


def test_first_position_is_a_copy_of_the_value_projection():
    torch.manual_seed(3)
    module = _block()
    x = torch.randn(1, 4, 8)
    with torch.no_grad():
        out = module(x)
        expected = module.out_proj(module.v_proj(x[:, :1]))
    assert torch.allclose(out[:, :1], expected, atol=1e-6)


def test_all_parameters_receive_gradients():
    torch.manual_seed(4)
    module = _block()
    module(torch.randn(2, 5, 8)).sum().backward()
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name