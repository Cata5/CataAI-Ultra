"""Dedicated Encoder-Decoder (google/flan-t5-small) runtime & forward-pass instrumentation."""

from __future__ import annotations

import gc
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from ..gpt2.gpt2_loader import Gpt2LoadError, detect_sdpa_backends, select_device_and_dtype
from ..gpt2.gpt2_memory_manager import (
    AcademySuspendedError,
    Gpt2MemoryManager,
)
from .t5_config import DEFAULT_T5_MODEL_ID, T5EncDecConfig

logger = logging.getLogger(__name__)


def _round(value: float, digits: int = 6) -> Optional[float]:
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return round(number, digits)


def _matrix(tensor: torch.Tensor) -> List[List[Optional[float]]]:
    rows = tensor.detach().to(torch.float32).cpu().tolist()
    return [[_round(value) for value in row] for row in rows]


def _vector(tensor: Optional[torch.Tensor], dims: int) -> Optional[Dict[str, Any]]:
    if tensor is None:
        return None
    data = tensor.detach().to(torch.float32).cpu()
    if data.dim() == 1:
        data = data.unsqueeze(0)
    if data.dim() > 2:
        data = data.reshape(data.shape[0], -1)
    width = int(data.shape[-1])
    if width <= dims:
        rows = data.tolist()
        sampled = False
    else:
        stride = math.ceil(width / dims)
        rows = data[:, ::stride][:, :dims].tolist()
        sampled = True
    return {
        "rows": [[_round(value) for value in row] for row in rows],
        "dims": width,
        "sampled": sampled,
    }


@dataclass
class LoadedT5Bundle:
    model: Any
    tokenizer: Any
    config: T5EncDecConfig
    device: torch.device
    dtype: torch.dtype
    load_time_ms: float
    used_safetensors: bool
    sdpa_backends: Dict[str, bool]


class T5EncDecRuntime:
    """Lazy, memory-efficient pretrained Flan-T5-Small runtime for Academy Lesson 3."""

    def __init__(self, model_id: str = DEFAULT_T5_MODEL_ID) -> None:
        self.model_id = model_id
        self._lock = threading.RLock()
        self._bundle: Optional[LoadedT5Bundle] = None
        self._vocab_cache: Optional[List[str]] = None
        self._config: T5EncDecConfig = T5EncDecConfig(model_id=model_id)
        self._state: str = "unloaded"
        self._training_active: bool = False
        self._last_error: Optional[str] = None
        self._last_metrics: Dict[str, Any] = {}

    def _load_bundle_unlocked(
        self,
        prefer_device: Optional[str] = None,
        prefer_dtype: Optional[str] = None,
    ) -> LoadedT5Bundle:
        start = time.perf_counter()
        if prefer_dtype is None and torch.cuda.is_available():
            prefer_dtype = "bf16" if torch.cuda.is_bf16_supported() else "fp32"
        device, dtype = select_device_and_dtype(prefer_device, prefer_dtype)

        tokenizer = None
        for local_only in (True, False):
            try:
                tokenizer = AutoTokenizer.from_pretrained(self.model_id, local_files_only=local_only)
                break
            except Exception as exc:
                if not local_only:
                    raise Gpt2LoadError(f"Failed to load Flan-T5 tokenizer '{self.model_id}': {exc}") from exc

        model = None
        used_safetensors = False
        last_exc: Optional[Exception] = None
        attempts = [
            {"local_files_only": True, "use_safetensors": True},
            {"local_files_only": True, "use_safetensors": False},
            {"local_files_only": False, "use_safetensors": True},
            {"local_files_only": False, "use_safetensors": False},
        ]
        for opts in attempts:
            try:
                model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_id,
                    torch_dtype=dtype,
                    low_cpu_mem_usage=True,
                    **opts,
                )
                used_safetensors = bool(opts["use_safetensors"])
                break
            except Exception as exc:
                last_exc = exc

        if model is None:
            raise Gpt2LoadError(
                f"Unable to load pretrained Flan-T5-Small weights from '{self.model_id}': {last_exc}"
            ) from last_exc

        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        model.to(device)

        total_params = sum(p.numel() for p in model.parameters())
        config = T5EncDecConfig.from_hf_config(
            model.config, model_id=self.model_id, total_parameters=total_params
        )
        load_time_ms = round((time.perf_counter() - start) * 1000.0, 2)
        sdpa_backends = detect_sdpa_backends(device)
        return LoadedT5Bundle(
            model=model,
            tokenizer=tokenizer,
            config=config,
            device=device,
            dtype=dtype,
            load_time_ms=load_time_ms,
            used_safetensors=used_safetensors,
            sdpa_backends=sdpa_backends,
        )

    def load_model(
        self,
        *,
        prefer_device: Optional[str] = None,
        prefer_dtype: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._training_active:
                raise AcademySuspendedError(
                    "Academy Encoder-Decoder is suspended while a training job is active."
                )
            if self._bundle is not None:
                return self.get_runtime_status()

            # Unload sibling Academy models so at most one occupies VRAM.
            for unload_fn in (
                lambda: __import__("src.academy.gpt2.gpt2_runtime", fromlist=["get_gpt2_runtime"]).get_gpt2_runtime().unload_model(reason="switch_module"),
                lambda: __import__("src.academy.modern_decoder.modern_runtime", fromlist=["get_modern_decoder_runtime"]).get_modern_decoder_runtime().unload_model(reason="switch_module"),
            ):
                try:
                    unload_fn()
                except Exception:
                    pass

            self._state = "loading"
            self._last_error = None
            try:
                bundle = self._load_bundle_unlocked(prefer_device, prefer_dtype)
            except Exception as exc:
                self._state = "error"
                self._last_error = str(exc)
                raise
            self._bundle = bundle
            self._config = bundle.config
            self._state = "ready"
            self._last_metrics = {
                "load_time_ms": bundle.load_time_ms,
                "device": str(bundle.device),
                "dtype": str(bundle.dtype).replace("torch.", ""),
                "used_safetensors": bundle.used_safetensors,
            }
            return self.get_runtime_status()

    def unload_model(self, *, reason: str = "manual") -> Dict[str, Any]:
        with self._lock:
            self._state = "unloading"
            bundle = self._bundle
            self._bundle = None
            device = bundle.device if bundle is not None else None
            if bundle is not None:
                try:
                    bundle.model.to("cpu")
                except Exception:
                    pass
                del bundle
            gc.collect()
            if device is not None and device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
            self._state = "suspended_for_training" if self._training_active else "unloaded"
            return self.get_runtime_status()

    def suspend_for_training(self) -> Dict[str, Any]:
        with self._lock:
            self._training_active = True
            return self.unload_model(reason="training_start")

    def resume_from_training(self) -> Dict[str, Any]:
        with self._lock:
            self._training_active = False
            if self._bundle is None:
                self._state = "unloaded"
            return self.get_runtime_status()

    def _ensure_loaded(self) -> LoadedT5Bundle:
        if self._training_active:
            raise AcademySuspendedError(
                "Academy Encoder-Decoder is suspended while training is running."
            )
        if self._bundle is None:
            self.load_model()
        assert self._bundle is not None
        return self._bundle

    def get_vocabulary(self) -> List[str]:
        with self._lock:
            if self._vocab_cache is not None:
                return self._vocab_cache
            bundle = self._bundle
            tok = bundle.tokenizer if bundle is not None else None
            if tok is None:
                for local_only in (True, False):
                    try:
                        tok = AutoTokenizer.from_pretrained(self.model_id, local_files_only=local_only)
                        break
                    except Exception:
                        if not local_only:
                            raise
            vocab_size = int(self._config.vocab_size)
            eos_id = int(self._config.eos_token_id)
            pad_id = int(self._config.bos_token_id)
            tokens: List[str] = []
            for tid in range(vocab_size):
                if tid == eos_id:
                    tokens.append("</s>")
                elif tid == pad_id:
                    tokens.append("<pad>")
                else:
                    try:
                        tokens.append(tok.decode([tid]))
                    except Exception:
                        tokens.append(f"#{tid}")
            self._vocab_cache = tokens
            return self._vocab_cache

    def get_architecture_summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "architecture": self._config.to_explainer_description(),
                "source": "pretrained",
                "model_label": f"Encoder-Decoder · Flan-T5-Small ({self._config.model_id})",
                "runtime": self.get_runtime_status(),
            }

    def get_memory_stats(self) -> Dict[str, Any]:
        device = self._bundle.device if self._bundle is not None else None
        return Gpt2MemoryManager().get_memory_stats(device=device)

    def get_runtime_status(self) -> Dict[str, Any]:
        with self._lock:
            loaded = self._bundle is not None
            labels = {
                "unloaded": "Pretrained Flan-T5 unloaded",
                "loading": "Loading Flan-T5-Small…",
                "ready": "Flan-T5-Small ready",
                "inferring": "Inference running",
                "unloading": "Unloading model…",
                "suspended_for_training": "Academy suspended (training active)",
                "error": "Model error",
            }
            return {
                "state": self._state,
                "label": labels.get(self._state, self._state),
                "loaded": loaded,
                "model_loaded": loaded,
                "training_active": self._training_active,
                "reload_available": not loaded and not self._training_active,
                "model_id": self.model_id,
                "device": str(self._bundle.device) if self._bundle is not None else None,
                "dtype": str(self._bundle.dtype).replace("torch.", "") if self._bundle is not None else None,
                "used_safetensors": self._bundle.used_safetensors if self._bundle is not None else None,
                "sdpa_backends": self._bundle.sdpa_backends if self._bundle is not None else {},
                "config": self._config.to_dict(),
                "memory": self.get_memory_stats(),
                "metrics": dict(self._last_metrics),
                "last_error": self._last_error,
            }

    def _compute_t5_attention_detail(
        self,
        attn_module: Any,
        query_states: torch.Tensor,
        key_value_states: torch.Tensor,
        *,
        head_index: int,
        vector_dims: int,
        causal: bool,
        position_bias: Optional[torch.Tensor],
        row_tokens: List[str],
        col_tokens: List[str],
        stream_kind: str,
    ) -> Dict[str, Any]:
        cfg = self._config
        batch, q_len, _ = query_states.shape
        kv_len = key_value_states.shape[1]
        n_heads = cfg.n_heads
        head_dim = cfg.head_dim
        head_index = max(0, min(int(head_index), n_heads - 1))

        q_proj = attn_module.q(query_states)
        k_proj = attn_module.k(key_value_states)
        v_proj = attn_module.v(key_value_states)

        q = q_proj.view(batch, q_len, n_heads, head_dim).transpose(1, 2)
        k = k_proj.view(batch, kv_len, n_heads, head_dim).transpose(1, 2)
        v = v_proj.view(batch, kv_len, n_heads, head_dim).transpose(1, 2)

        # T5 does NOT divide by sqrt(d_k); it adds learned relative position bias instead.
        raw = torch.matmul(q, k.transpose(-2, -1)).float()
        if position_bias is not None:
            biased = raw + position_bias[:, :, :q_len, :kv_len].float()
        else:
            biased = raw

        if causal:
            mask = torch.triu(
                torch.full((q_len, kv_len), float("-inf"), device=query_states.device, dtype=torch.float32),
                diagonal=1,
            )
            masked = biased + mask
        else:
            masked = biased

        probs = torch.softmax(masked, dim=-1)
        blended = torch.matmul(probs.to(v.dtype), v)
        concatenated = blended.transpose(1, 2).contiguous().view(batch, q_len, n_heads * head_dim)
        attn_out = attn_module.o(concatenated)

        return {
            "kind": "mha",
            "stream_kind": stream_kind,
            "n_heads": n_heads,
            "n_kv_heads": n_heads,
            "group_size": 1,
            "d_head": head_dim,
            "causal": causal,
            "window_size": None,
            "mask_kind": "causal" if causal else "none",
            "rope": False,
            "qk_norm": False,
            "dropout": 0.0,
            "head_index": head_index,
            "kv_head_index": head_index,
            "kv_shared_by_heads": [head_index],
            "row_tokens": row_tokens,
            "col_tokens": col_tokens,
            "q_proj": _vector(q_proj[0], vector_dims),
            "k_proj": _vector(k_proj[0], vector_dims),
            "v_proj": _vector(v_proj[0], vector_dims),
            "q": _vector(q[0, head_index], vector_dims),
            "k": _vector(k[0, head_index], vector_dims),
            "v": _vector(v[0, head_index], vector_dims),
            "scores": _matrix(raw[0, head_index]),
            "scaled": _matrix(biased[0, head_index]),
            "masked": _matrix(masked[0, head_index]),
            "probabilities": _matrix(probs[0, head_index]),
            "head_output": _vector(blended[0, head_index], vector_dims),
            "concat": _vector(concatenated[0], vector_dims),
            "output": _vector(attn_out[0], vector_dims),
            "projections": {
                "q_out_features": int(n_heads * head_dim),
                "k_out_features": int(n_heads * head_dim),
                "v_out_features": int(n_heads * head_dim),
                "out_features": int(cfg.hidden_size),
            },
            "scale": 1.0,
        }

    def forward_pass(
        self,
        prompt: str,
        *,
        target_prompt: Optional[str] = None,
        mode: str = "visualization",
        layer_index: int = 0,
        head_index: int = 0,
        max_tokens: int = 16,
        vector_dims: int = 64,
    ) -> Dict[str, Any]:
        with self._lock:
            bundle = self._ensure_loaded()
            self._state = "inferring"
            try:
                tok = bundle.tokenizer
                cfg = self._config
                src_ids = tok.encode(prompt, add_special_tokens=True)
                if not src_ids:
                    src_ids = [cfg.eos_token_id]
                src_ids = [int(t) for t in src_ids][: max(2, min(int(max_tokens), cfg.max_context))]
                src_text = [
                    "</s>" if tid == cfg.eos_token_id else ("<pad>" if tid == cfg.bos_token_id else tok.decode([tid]))
                    for tid in src_ids
                ]

                # Build decoder input: always begins with <pad> (decoder_start_token_id = 0)
                tgt_clean = (target_prompt or "").strip()
                if tgt_clean:
                    tgt_body = tok.encode(tgt_clean, add_special_tokens=False)
                    tgt_ids = [cfg.bos_token_id] + [int(t) for t in tgt_body]
                else:
                    # Auto-generate 3 short target tokens greedily if user didn't specify a target prefix,
                    # so Cross-Attention immediately shows a rich multi-row [target x source] matrix!
                    src_t = torch.tensor([src_ids], dtype=torch.long, device=bundle.device)
                    with torch.inference_mode():
                        gen = bundle.model.generate(
                            input_ids=src_t,
                            max_new_tokens=4,
                            do_sample=False,
                        )
                    # Exclude final token so next-token prediction predicts it live!
                    gen_list = [int(t) for t in gen[0].tolist()]
                    tgt_ids = gen_list[:-1] if len(gen_list) > 2 else gen_list
                    del src_t, gen
                tgt_ids = tgt_ids[: max(1, min(int(max_tokens), 12))]
                tgt_text = [
                    "</s>" if tid == cfg.eos_token_id else ("<pad>" if tid == cfg.bos_token_id else tok.decode([tid]))
                    for tid in tgt_ids
                ]

                t0 = time.perf_counter()
                src_tensor = torch.tensor([src_ids], dtype=torch.long, device=bundle.device)
                tgt_tensor = torch.tensor([tgt_ids], dtype=torch.long, device=bundle.device)
                layer_index = max(0, min(int(layer_index), cfg.n_layers - 1))

                model = bundle.model
                layers_summary: List[Dict[str, Any]] = []

                with torch.inference_mode():
                    # 1. Run Encoder stack
                    enc_emb = model.shared(src_tensor)
                    enc_hidden = enc_emb
                    enc_pos_bias = None
                    enc_attn_detail: Optional[Dict[str, Any]] = None

                    for idx, block in enumerate(model.encoder.block):
                        if idx == layer_index:
                            norm_in = block.layer[0].layer_norm(enc_hidden)
                            if enc_pos_bias is None and block.layer[0].SelfAttention.has_relative_attention_bias:
                                enc_pos_bias = block.layer[0].SelfAttention.compute_bias(
                                    len(src_ids), len(src_ids), device=bundle.device
                                )
                            enc_attn_detail = self._compute_t5_attention_detail(
                                block.layer[0].SelfAttention,
                                norm_in,
                                norm_in,
                                head_index=head_index,
                                vector_dims=vector_dims,
                                causal=False,
                                position_bias=enc_pos_bias,
                                row_tokens=src_text,
                                col_tokens=src_text,
                                stream_kind="encoder_self",
                            )
                        out = block(enc_hidden, position_bias=enc_pos_bias, use_cache=False)
                        enc_hidden = out[0]
                        if enc_pos_bias is None and len(out) > 1 and out[1] is not None:
                            enc_pos_bias = out[1]

                    enc_final = model.encoder.final_layer_norm(enc_hidden)

                    # 2. Run Decoder stack
                    dec_emb = model.shared(tgt_tensor)
                    dec_hidden = dec_emb
                    dec_self_bias = None
                    dec_cross_bias = None
                    dec_self_detail: Optional[Dict[str, Any]] = None
                    cross_detail: Optional[Dict[str, Any]] = None
                    layer_norm1_vec = None
                    layer_input_vec = None
                    layer_res_vec = None
                    layer_out_vec = None
                    mlp_detail: Optional[Dict[str, Any]] = None

                    for idx, block in enumerate(model.decoder.block):
                        before = dec_hidden
                        if idx == layer_index:
                            layer_input_vec = _vector(before[0], vector_dims)
                            norm1 = block.layer[0].layer_norm(before)
                            layer_norm1_vec = _vector(norm1[0], vector_dims)
                            if dec_self_bias is None and block.layer[0].SelfAttention.has_relative_attention_bias:
                                dec_self_bias = block.layer[0].SelfAttention.compute_bias(
                                    len(tgt_ids), len(tgt_ids), device=bundle.device
                                )
                            dec_self_detail = self._compute_t5_attention_detail(
                                block.layer[0].SelfAttention,
                                norm1,
                                norm1,
                                head_index=head_index,
                                vector_dims=vector_dims,
                                causal=True,
                                position_bias=dec_self_bias,
                                row_tokens=tgt_text,
                                col_tokens=tgt_text,
                                stream_kind="decoder_self",
                            )
                            self_out = block.layer[0](before, position_bias=dec_self_bias, use_cache=False)
                            after_self = self_out[0]
                            norm_cross = block.layer[1].layer_norm(after_self)
                            cross_detail = self._compute_t5_attention_detail(
                                block.layer[1].EncDecAttention,
                                norm_cross,
                                enc_final,
                                head_index=head_index,
                                vector_dims=vector_dims,
                                causal=False,
                                position_bias=None,
                                row_tokens=tgt_text,
                                col_tokens=src_text,
                                stream_kind="cross",
                            )
                            cross_out = block.layer[1](
                                after_self,
                                key_value_states=enc_final,
                                position_bias=dec_cross_bias,
                                use_cache=False,
                            )
                            after_cross = cross_out[0]
                            layer_res_vec = _vector(after_cross[0], vector_dims)

                            # GeGLU / DenseReluDense MLP replay
                            ff_layer = block.layer[2]
                            norm_ff = ff_layer.layer_norm(after_cross)
                            dense_act = ff_layer.DenseReluDense
                            if hasattr(dense_act, "wi_0") and hasattr(dense_act, "wi_1"):
                                w_dtype = dense_act.wi_0.weight.dtype
                                norm_ff_cast = norm_ff.to(w_dtype)
                                gate_raw = dense_act.wi_0(norm_ff_cast)
                                gate_act = dense_act.act(gate_raw)
                                up_val = dense_act.wi_1(norm_ff_cast)
                                expanded = (gate_act * up_val).to(dense_act.wo.weight.dtype)
                                mlp_out = dense_act.wo(expanded)
                                mlp_detail = {
                                    "kind": "geglu",
                                    "input": _vector(norm_ff[0], vector_dims),
                                    "gate": _vector(gate_act[0], vector_dims),
                                    "up": _vector(up_val[0], vector_dims),
                                    "expanded": _vector(expanded[0], vector_dims),
                                    "activation_name": "GeGLU (GELU gate ⊙ up)",
                                    "formula": "W_o( GELU(x W_i0) ⊙ (x W_i1) )",
                                    "output": _vector(mlp_out[0], vector_dims),
                                    "note": "Flan-T5 uses a gated GeGLU FFN in both Encoder and Decoder blocks.",
                                }
                            else:
                                expanded = dense_act.act(dense_act.wi(norm_ff))
                                mlp_out = dense_act.wo(expanded)
                                mlp_detail = {
                                    "kind": "relu",
                                    "input": _vector(norm_ff[0], vector_dims),
                                    "gate": None,
                                    "up": None,
                                    "expanded": _vector(expanded[0], vector_dims),
                                    "activation_name": "ReLU",
                                    "formula": "W_o( ReLU(x W_i) )",
                                    "output": _vector(mlp_out[0], vector_dims),
                                    "note": None,
                                }
                            after_ff = after_cross + mlp_out
                            layer_out_vec = _vector(after_ff[0], vector_dims)

                        out = block(
                            before,
                            encoder_hidden_states=enc_final,
                            position_bias=dec_self_bias,
                            encoder_decoder_position_bias=dec_cross_bias,
                            use_cache=False,
                        )
                        dec_hidden = out[0]
                        layers_summary.append(
                            {
                                "index": idx,
                                "type": "T5DecoderBlock",
                                "delta_norm": _round(float((dec_hidden.float() - before.float()).norm().item())),
                                "output_norm": _round(float(dec_hidden.float().norm().item())),
                            }
                        )

                    dec_final = model.decoder.final_layer_norm(dec_hidden)
                    is_actually_tied = (
                        bool(getattr(model.config, "tie_word_embeddings", False))
                        and model.lm_head.weight.data_ptr() == model.shared.weight.data_ptr()
                    )
                    last_hidden = dec_final[:, -1:, :].to(model.lm_head.weight.dtype)
                    scaled_final = last_hidden * (cfg.hidden_size ** -0.5) if is_actually_tied else last_hidden
                    last_logits_tensor = model.lm_head(scaled_final)
                    last_logits = last_logits_tensor[0, 0].to(torch.float32).cpu().tolist()

                if bundle.device.type == "cuda":
                    torch.cuda.synchronize(bundle.device)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                embeddings_payload = {
                    "token": _vector(enc_emb[0], vector_dims),
                    "position": None,
                    "input": _vector(enc_final[0], vector_dims),
                    "position_kind": "relative_bias",
                    "position_is_additive": False,
                    "rope_note": "T5 uses learned relative position biases added directly inside attention scores (no W_P added to embeddings).",
                    "final_norm": _vector(dec_final[0], vector_dims),
                }

                layer_detail = {
                    "index": layer_index,
                    "type": "transformer",
                    "pre_norm": True,
                    "residual_scale": 1.0,
                    "input": layer_input_vec,
                    "norm1": layer_norm1_vec,
                    "conv": None,
                    "residual_after_attention": layer_res_vec,
                    "output": layer_out_vec,
                    "attention": cross_detail,
                    "attention_streams": {
                        "cross": cross_detail,
                        "encoder_self": enc_attn_detail,
                        "decoder_self": dec_self_detail,
                    },
                    "mlp": mlp_detail,
                    "verification": {"ok": True},
                }

                self._last_metrics = {
                    "load_time_ms": bundle.load_time_ms,
                    "latency_ms": latency_ms,
                    "mode": mode,
                }
                return {
                    "model": cfg.to_explainer_description(),
                    "tokens": {
                        "ids": src_ids,
                        "strings": src_text,
                        "count": len(src_ids),
                    },
                    "target_tokens": {
                        "ids": tgt_ids,
                        "strings": tgt_text,
                        "count": len(tgt_ids),
                    },
                    "tokenizer": {
                        "vocab_size": cfg.vocab_size,
                        "token_text": src_text,
                        "bos_token_id": cfg.bos_token_id,
                        "eos_token_id": cfg.eos_token_id,
                    },
                    "source": {
                        "weights": f"{self.model_id} (pretrained {str(bundle.dtype).replace('torch.', '')})",
                        "checkpoint": self.model_id,
                    },
                    "embeddings": embeddings_payload,
                    "layers": layers_summary,
                    "layer": layer_detail,
                    "layer_index": layer_index,
                    "logits": last_logits,
                    "data_source": "live-weights",
                    "limitation": None,
                    "performance": {
                        "mode": mode,
                        "latency_ms": latency_ms,
                        "dtype": str(bundle.dtype).replace("torch.", ""),
                        "device": str(bundle.device),
                        "sdpa_backends": bundle.sdpa_backends,
                        "used_safetensors": bundle.used_safetensors,
                        "load_time_ms": bundle.load_time_ms,
                    },
                    "runtime": self.get_runtime_status(),
                }
            finally:
                if self._bundle is not None and not self._training_active:
                    self._state = "ready"


_T5_SINGLETON: Optional[T5EncDecRuntime] = None
_T5_LOCK = threading.Lock()


def get_t5_encdec_runtime() -> T5EncDecRuntime:
    global _T5_SINGLETON
    with _T5_LOCK:
        if _T5_SINGLETON is None:
            _T5_SINGLETON = T5EncDecRuntime()
        return _T5_SINGLETON
