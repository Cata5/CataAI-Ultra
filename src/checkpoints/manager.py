"""
src/checkpoints/manager.py
Robust, atomic checkpoint management for General Causal LM 48.5M.
Preserves model, dual optimizers, scheduler, RNG state, phase, and validation metrics.
Ensures backward compatibility with existing legacy checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from ..db.database import StudioDatabase
from ..utils.paths import checkpoints_dir, data_dir, models_dir, workspaces_dir

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_DIR = checkpoints_dir()


def is_main_process() -> bool:
    """True for rank 0 or when no torch.distributed group is active."""
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank() == 0
    except Exception:
        pass
    return True


def unwrap_model(model: nn.Module) -> nn.Module:
    """Returns the underlying module for DDP/DataParallel/compile wrappers."""
    inner = getattr(model, "module", model)
    return getattr(inner, "_orig_mod", inner)


def file_sha256(path: Union[str, Path]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checksum_path(path: Union[str, Path]) -> Path:
    return Path(path).with_suffix(Path(path).suffix + ".sha256")


def verify_checksum(path: Union[str, Path]) -> Optional[str]:
    """Verifies a sidecar checksum when present; returns the digest or None."""
    sidecar = checksum_path(path)
    if not sidecar.is_file():
        logger.warning("No SHA-256 sidecar for checkpoint %s; integrity not verified", path)
        return None
    expected = sidecar.read_text(encoding="ascii").strip().split()[0]
    actual = file_sha256(path)
    if actual.lower() != expected.lower():
        raise RuntimeError(
            f"Checkpoint '{Path(path).name}' failed SHA-256 verification "
            f"(expected {expected[:12]}..., got {actual[:12]}...). Restore a backup."
        )
    return actual


def write_checksum(path: Union[str, Path]) -> str:
    digest = file_sha256(path)
    sidecar = checksum_path(path)
    temporary = sidecar.with_suffix(sidecar.suffix + ".tmp")
    temporary.write_text(digest + "\n", encoding="ascii")
    os.replace(temporary, sidecar)
    return digest


def safe_torch_load(path: Union[str, Path], map_location: str = "cpu") -> Any:
    """Loads a checkpoint with restricted unpickling (tensors and primitives only).

    Checkpoints are user-supplied artefacts (imports, plugins, shared runs), so the
    unrestricted "weights_only=False" pickle loader must never be used as a fallback:
    doing so executes arbitrary code embedded in the file. Callers get a clear error
    instead when a checkpoint cannot be deserialized safely.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Refusing to deserialize checkpoint '{Path(path).name}' with unrestricted "
            f"unpickling (weights_only load failed: {exc}). Re-export the checkpoint "
            f"with a current version of the trainer."
        ) from exc


# Architecture fields that can be round-tripped through checkpoint metadata.
_MODEL_CONFIG_FIELDS = (
    "architecture_family",
    "architecture_type",
    "architecture",
    "default_task",
    "vocab_size",
    "d_model",
    "n_layers",
    "n_q",
    "n_kv",
    "d_h",
    "d_ff",
    "kernel_size",
    "rms_norm_eps",
    "rope_theta",
    "max_seq_len",
    "initializer_range",
    "tie_word_embeddings",
    "use_local_conv",
    "qk_norm",
    "residual_scale",
    "activation",
    "norm_type",
    "pos_encoding",
    "layers_config",
)

_INT_CONFIG_FIELDS = (
    "vocab_size",
    "d_model",
    "n_layers",
    "n_q",
    "n_kv",
    "d_h",
    "d_ff",
    "kernel_size",
)


def _coerce_architecture_config(raw: Any) -> Dict[str, Any]:
    """Extracts model-shape fields from a flat or nested checkpoint config."""
    if not isinstance(raw, dict):
        return {}
    cfg: Dict[str, Any] = {}
    for nested_key in ("arch", "config_arch", "model_config", "architecture_config"):
        nested = raw.get(nested_key)
        if isinstance(nested, dict):
            cfg.update(_coerce_architecture_config(nested))
    for field in _MODEL_CONFIG_FIELDS:
        if field in raw and raw[field] is not None:
            cfg[field] = raw[field]
    return cfg


def _checkpoint_architecture_metadata(payload: Any) -> Dict[str, Any]:
    """Returns the architecture stored alongside a checkpoint, if any."""
    if not isinstance(payload, dict):
        return {}
    cfg: Dict[str, Any] = {}
    for key in ("config_arch", "model_config", "architecture_config"):
        cfg.update(_coerce_architecture_config(payload.get(key)))
    cfg.update(_coerce_architecture_config(payload.get("training_config")))
    # Some exports store architecture fields at the top level.
    cfg.update(_coerce_architecture_config(payload))
    return cfg


def _find_state_tensor(state_dict: Dict[str, Any], suffix: str) -> Optional[torch.Tensor]:
    """Finds a tensor by suffix, tolerating torch.compile/DDP/HF prefixes."""
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            continue
        if key == suffix or key.endswith("." + suffix):
            return value
    return None


def _infer_architecture_from_weights(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Infers the model shape from tensor shapes when no config was saved.

    This supports bare state_dict checkpoints and older exports. Parameter-free
    choices such as residual scaling, RoPE theta, and max sequence length cannot
    be recovered from weights; checkpoint metadata is preferred for those.
    """
    embed = _find_state_tensor(state_dict, "embed_tokens.weight")
    q_proj = _find_state_tensor(state_dict, "q_proj.weight")
    k_proj = _find_state_tensor(state_dict, "k_proj.weight")
    v_proj = _find_state_tensor(state_dict, "v_proj.weight")
    gate_proj = _find_state_tensor(state_dict, "gate_proj.weight")
    up_proj = _find_state_tensor(state_dict, "up_proj.weight")
    down_proj = _find_state_tensor(state_dict, "down_proj.weight")
    if embed is None or embed.dim() != 2 or q_proj is None:
        return {}

    cfg: Dict[str, Any] = {
        "vocab_size": int(embed.shape[0]),
        "d_model": int(embed.shape[1]),
        "architecture_family": "decoder_only",
        "architecture_type": "decoder_only",
        "architecture": "transformer",
        "default_task": "causal_lm",
    }

    layer_ids = sorted({
        int(match.group(1))
        for key in state_dict
        for match in [re.search(r"(?:^|\.)layers\.(\d+)\.", key)]
        if match
    })
    if layer_ids:
        cfg["n_layers"] = layer_ids[-1] + 1

    q_dim = int(q_proj.shape[0])
    kv_dim = int((k_proj if k_proj is not None else v_proj).shape[0]) if (k_proj is not None or v_proj is not None) else None
    d_h: Optional[int] = None
    for probe in ("q_norm.weight", "k_norm.weight"):
        tensor = _find_state_tensor(state_dict, probe)
        if tensor is not None and tensor.dim() == 1 and tensor.shape[0] > 0:
            d_h = int(tensor.shape[0])
            break
    if d_h is None:
        # Prefer conventional head widths that divide both projections. Without
        # QK-norm this is the only safe reconstruction for a bare state dict.
        for candidate in (64, 128, 96, 80, 48, 32):
            if q_dim % candidate == 0 and (kv_dim is None or kv_dim % candidate == 0):
                d_h = candidate
                break
    if d_h is None or q_dim % d_h != 0:
        return cfg
    n_q = q_dim // d_h
    cfg["n_q"] = n_q
    cfg["d_h"] = d_h
    if kv_dim is not None and kv_dim % d_h == 0:
        cfg["n_kv"] = kv_dim // d_h

    if gate_proj is not None and gate_proj.dim() == 2:
        cfg["d_ff"] = int(gate_proj.shape[0])
    elif up_proj is not None and up_proj.dim() == 2:
        cfg["d_ff"] = int(up_proj.shape[0])
    elif down_proj is not None and down_proj.dim() == 2:
        cfg["d_ff"] = int(down_proj.shape[1])

    cfg["use_local_conv"] = any(".attn_conv.conv.weight" in key for key in state_dict)
    cfg["qk_norm"] = any(key.endswith(".q_norm.weight") or key.endswith(".k_norm.weight") for key in state_dict)
    if any(key.endswith("attn_norm.bias") or key.endswith("norm.bias") for key in state_dict):
        cfg["norm_type"] = "layernorm"
    else:
        cfg["norm_type"] = "rmsnorm"
    cfg["activation"] = "swiglu" if (gate_proj is not None and up_proj is not None) else "gelu"
    cfg["pos_encoding"] = "rope"
    # Residual scaling has no weights. App checkpoints are recognisable by
    # their LocalConv/QK-norm modules and use scaled residuals by default;
    # plain Llama-style imports do not.
    cfg["residual_scale"] = bool(cfg["use_local_conv"] or cfg["qk_norm"])
    conv = _find_state_tensor(state_dict, "attn_conv.conv.weight")
    if conv is not None and conv.dim() == 3:
        cfg["kernel_size"] = int(conv.shape[-1])
    lm_head = _find_state_tensor(state_dict, "lm_head.weight")
    tied = lm_head is None or (
        lm_head.shape == embed.shape and lm_head.data_ptr() == embed.data_ptr()
    )
    if not tied and lm_head is not None and lm_head.shape == embed.shape:
        # safetensors and some exporters clone tied tensors, so storage
        # identity is not enough. Only compare reasonably sized matrices.
        if embed.numel() <= 50_000_000:
            try:
                tied = bool(torch.equal(embed, lm_head))
            except Exception:
                tied = False
    cfg["tie_word_embeddings"] = tied
    return cfg


def architecture_from_checkpoint(path: Union[str, Path]) -> Dict[str, Any]:
    """Loads a checkpoint and returns its architecture plus the detection source."""
    checkpoint_path = Path(path)

    metadata_cfg: Dict[str, Any] = {}
    sidecar = checkpoint_path.with_suffix(".json")
    if not sidecar.is_file() and (checkpoint_path.parent / "metadata.json").is_file():
        sidecar = checkpoint_path.parent / "metadata.json"
    if sidecar.is_file():
        try:
            with open(sidecar, "r", encoding="utf-8") as handle:
                metadata_cfg.update(_checkpoint_architecture_metadata(json.load(handle)))
        except Exception as exc:
            logger.warning("Could not read checkpoint metadata %s: %s", sidecar, exc)

    required_shape_fields = (
        "vocab_size",
        "d_model",
        "n_layers",
        "n_q",
        "n_kv",
        "d_h",
        "d_ff",
        "kernel_size",
        "use_local_conv",
        "qk_norm",
        "tie_word_embeddings",
    )
    if all(field in metadata_cfg for field in required_shape_fields):
        # Complete companion metadata avoids a second full checkpoint read
        # (and the associated peak memory) on resume.
        source = "metadata"
        config = dict(metadata_cfg)
        inferred_cfg: Dict[str, Any] = {}
    else:
        if checkpoint_path.suffix == ".safetensors":
            from safetensors.torch import load_file

            state_dict = load_file(str(checkpoint_path), device="cpu")
            payload: Dict[str, Any] = {"model_state_dict": state_dict}
        else:
            payload = safe_torch_load(checkpoint_path, map_location="cpu")
            state_dict = payload.get("model_state_dict", payload) if isinstance(payload, dict) else {}
        if not isinstance(state_dict, dict):
            state_dict = {}

        metadata_cfg.update(_checkpoint_architecture_metadata(payload))
        inferred_cfg = _infer_architecture_from_weights(state_dict)
        config = dict(inferred_cfg)
        config.update(metadata_cfg)
        if metadata_cfg and inferred_cfg:
            source = "metadata+weights"
        elif metadata_cfg:
            source = "metadata"
        elif inferred_cfg:
            source = "weights"
        else:
            source = "unknown"

    for field in _INT_CONFIG_FIELDS:
        if field in config:
            try:
                config[field] = int(config[field])
            except (TypeError, ValueError):
                config.pop(field, None)
    if "rms_norm_eps" in config:
        try:
            config["rms_norm_eps"] = float(config["rms_norm_eps"])
        except (TypeError, ValueError):
            config.pop("rms_norm_eps", None)
    if "rope_theta" in config:
        try:
            config["rope_theta"] = float(config["rope_theta"])
        except (TypeError, ValueError):
            config.pop("rope_theta", None)

    return {
        "config": config,
        "source": source,
        "metadata_fields": sorted(metadata_cfg),
        "inferred_fields": sorted(inferred_cfg),
    }


class CheckpointManager:
    """Manages atomic saving, loading, validation, comparison, and deletion of checkpoints."""

    def __init__(
        self,
        checkpoint_dir: Union[str, Path] = DEFAULT_CHECKPOINT_DIR,
        db: Optional[StudioDatabase] = None,
        max_checkpoints: int = 4,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.db = db
        self.max_checkpoints = max(1, max_checkpoints)

    def save_checkpoint(
        self,
        model: nn.Module,
        step: int,
        tokens_seen: int,
        optimizers: Optional[Tuple[torch.optim.Optimizer, torch.optim.Optimizer]] = None,
        scheduler: Optional[Any] = None,
        phase: str = "pretrain",
        dataset_rev: str = "v1",
        tokenizer_ver: str = "general_causal-12k-v1",
        training_config: Optional[Dict[str, Any]] = None,
        val_loss: Optional[float] = None,
        train_loss: Optional[float] = None,
        run_id: Optional[str] = None,
        filename_prefix: str = "checkpoint",
        is_best: bool = False,
        is_final: bool = False,
        workspace_id: str = "default",
        phase_start_tokens: Optional[int] = None,
        phase_start_step: Optional[int] = None,
        dataset_tokens: Optional[int] = None,
        dataset_name: Optional[str] = None,
    ) -> Path:
        """
        Atomically saves training state to disk.
        Writes to a temporary file first, flushes, and renames atomically to prevent corrupted files.
        """
        if training_config is None:
            model_cfg = getattr(unwrap_model(model), "config", None)
            if isinstance(model_cfg, dict):
                training_config = dict(model_cfg)
            elif model_cfg is not None:
                try:
                    training_config = dict(vars(model_cfg))
                except TypeError:
                    training_config = None
        timestamp = time.time()
        phase_slug = re.sub(r"[^a-z0-9]+", "_", str(phase or "phase").lower()).strip("_") or "phase"
        if is_best:
            chk_id = f"best_{phase_slug}"
        elif is_final:
            chk_id = f"final_{phase_slug}"
        else:
            chk_id = f"{filename_prefix}_step_{step}"
        target_name = f"{chk_id}.pt"
        target_path = self.checkpoint_dir / target_name
        temp_path = self.checkpoint_dir / f".tmp_{uuid.uuid4().hex}_{target_name}"
        if not is_main_process():
            # DDP replicas all call save_checkpoint at the same step; only rank 0
            # owns the artefact and the database row.
            return target_path

        # Collect RNG states for exact reproducibility using safe primitives/tensors
        safe_rng_states: Dict[str, Any] = {
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "python": random.getstate(),
        }
        try:
            import numpy as np
            np_st = np.random.get_state()
            safe_rng_states["numpy"] = (np_st[0], torch.from_numpy(np_st[1].copy()), int(np_st[2]), int(np_st[3]), float(np_st[4]))
        except Exception:
            pass

        # Optimizer states
        muon_sd = None
        adamw_sd = None
        if optimizers is not None:
            muon_opt, adamw_opt = optimizers
            if muon_opt is not None:
                muon_sd = muon_opt.state_dict()
            if adamw_opt is not None:
                adamw_sd = adamw_opt.state_dict()

        # Scheduler state
        scheduler_sd = scheduler.state_dict() if scheduler is not None and hasattr(scheduler, "state_dict") else None

        checkpoint_payload = {
            "version": "2.0",
            "step": step,
            "global_step": step,
            "tokens_seen": tokens_seen,
            "phase": phase,
            "phase_start_tokens": phase_start_tokens,
            "phase_start_step": phase_start_step,
            "dataset_tokens": dataset_tokens,
            "dataset_name": dataset_name,
            "dataset_revision": dataset_rev,
            "tokenizer_version": tokenizer_ver,
            "val_loss": val_loss,
            "train_loss": train_loss,
            "model_state_dict": unwrap_model(model).state_dict(),
            "muon_state_dict": muon_sd,
            "adamw_state_dict": adamw_sd,
            "scheduler_state_dict": scheduler_sd,
            "rng_states": safe_rng_states,
            "training_config": training_config or {},
            "workspace_id": workspace_id,
            "timestamp": timestamp,
        }

        # Atomic write with Windows retry loop & fallback
        try:
            torch.save(checkpoint_payload, temp_path)
            replaced = False
            last_err = None
            for attempt in range(10):
                try:
                    os.replace(temp_path, target_path)
                    replaced = True
                    break
                except (PermissionError, OSError) as e:
                    last_err = e
                    time.sleep(0.2 * (attempt + 1))
            if not replaced:
                # Never delete the previous good checkpoint or copy non-atomically here:
                # a half-written checkpoint silently destroys a resumable run.
                logger.error("Failed to atomically replace checkpoint %s: %s", target_path, last_err)
                raise RuntimeError(
                    f"Could not atomically write checkpoint '{target_path.name}': {last_err}"
                ) from last_err

            file_size = target_path.stat().st_size
            digest = write_checksum(target_path)
            logger.info("Saved atomic checkpoint to %s (%d bytes, sha256 %s)", target_path, file_size, digest[:12])

            # Save companion metadata JSON for instant zero-deserialization inspection
            meta_json = {
                "checkpoint_id": chk_id,
                "run_id": run_id,
                "workspace_id": workspace_id,
                "version": "2.0",
                "step": step,
                "global_step": step,
                "tokens_seen": tokens_seen,
                "phase": phase,
                "phase_start_tokens": phase_start_tokens,
                "phase_start_step": phase_start_step,
                "dataset_tokens": dataset_tokens,
                "dataset_name": dataset_name,
                "dataset_revision": dataset_rev,
                "tokenizer_version": tokenizer_ver,
                "val_loss": val_loss,
                "train_loss": train_loss,
                "timestamp": timestamp,
                "is_best": is_best,
                "is_final": is_final,
                "phase_slug": phase_slug,
                "file_size_bytes": file_size,
                "sha256": digest,
                "total_params": sum(p.numel() for p in model.parameters()),
                "training_config": training_config or {},
                "network_id": (training_config or {}).get("network_id")
                or (training_config or {}).get("id"),
                "config_arch": (
                    (training_config or {}).get("arch")
                    or (training_config or {}).get("config_arch")
                    or (
                        training_config
                        if isinstance(training_config, dict)
                        and any(
                            key in training_config
                            for key in ("layers_config", "d_model", "vocab_size")
                        )
                        else None
                    )
                ),
            }
            meta_path = target_path.with_suffix(".json")
            try:
                with open(meta_path, "w", encoding="utf-8") as mf:
                    json.dump(meta_json, mf, indent=2)
            except Exception as me:
                logger.warning("Could not write companion checkpoint metadata JSON: %s", me)

            # Record in database if available
            if self.db is not None:
                self.db.log_checkpoint(
                    checkpoint_id=chk_id,
                    run_id=run_id,
                    step=step,
                    tokens=tokens_seen,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    file_path=str(target_path.resolve()),
                    file_size_bytes=file_size,
                    phase=phase,
                    workspace_id=workspace_id,
                    metadata={
                        "version": "2.0",
                        "dataset_revision": dataset_rev,
                        "tokenizer_version": tokenizer_ver,
                        "is_best": is_best,
                    },
                )

            # Keep a best_model.pt alias for older callers and saved-model
            # packages. A hard link shares the bytes on NTFS; a copy is the
            # fallback for filesystems without links.
            if is_best:
                self._link_or_copy(target_path, self.checkpoint_dir / "best_model.pt")

            # Enforce rolling retention on every save, including best-model
            # updates, so lowering the Settings limit takes effect immediately.
            try:
                self.prune_checkpoints(keep_last_n=self.max_checkpoints, current_phase=phase)
            except Exception as prune_err:
                logger.warning("Error during checkpoint pruning: %s", prune_err)

            return target_path
        finally:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    @staticmethod
    def _link_or_copy(source: Path, target: Path) -> None:
        """Makes target point at source without duplicating large weights."""
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            os.link(source, target)
            return
        except OSError:
            pass
        try:
            import shutil
            shutil.copy2(source, target)
        except OSError as err:
            logger.warning("Could not update %s alias: %s", target.name, err)

    def resolve_checkpoint_path(self, checkpoint_path: Union[str, Path]) -> Path:
        """
        Universally resolves a checkpoint path from:
        1. Exact absolute or relative path on disk
        2. Filename inside self.checkpoint_dir
        3. Filename inside models/ (or any subdirectory of models/)
        4. Filename inside checkpoints/ (or any subdirectory of checkpoints/)
        """
        p = Path(checkpoint_path)
        if p.is_file():
            return p.resolve()

        # Check self.checkpoint_dir
        cand = self.checkpoint_dir / p.name
        if cand.is_file():
            return cand.resolve()

        # Check models directory and subdirectories
        models_root = models_dir()
        if models_root.exists():
            cand_m = models_root / p
            if cand_m.is_file():
                return cand_m.resolve()
            cand_m2 = models_root / p.name
            if cand_m2.is_file():
                return cand_m2.resolve()
            for found in models_root.glob(f"**/{p.name}"):
                if found.is_file():
                    return found.resolve()

        # Check checkpoints directory subdirectories
        for found in self.checkpoint_dir.glob(f"**/{p.name}"):
            if found.is_file():
                return found.resolve()

        # Bounded fallback: only known artefact directories. A repository-wide search
        # could silently resolve to an unrelated file with the same name (e.g. a
        # downloaded copy) and is unbounded in time on large trees.
        for artefact_root in (Path("checkpoints_v2"), workspaces_dir()):
            if not artefact_root.is_dir():
                continue
            for found in artefact_root.glob(f"**/{p.name}"):
                if found.is_file():
                    return found.resolve()

        raise FileNotFoundError(f"Checkpoint not found on disk: {checkpoint_path}")

    def detect_architecture(self, checkpoint_path: Union[str, Path]) -> Dict[str, Any]:
        """Recovers the model architecture from checkpoint metadata or tensor shapes."""
        path = self.resolve_checkpoint_path(checkpoint_path)
        return architecture_from_checkpoint(path)

    def load_checkpoint(
        self,
        checkpoint_path: Union[str, Path],
        model: nn.Module,
        optimizers: Optional[Tuple[torch.optim.Optimizer, torch.optim.Optimizer]] = None,
        scheduler: Optional[Any] = None,
        device: Optional[torch.device] = None,
        restore_training_state: bool = True,
    ) -> Dict[str, Any]:
        """
        Loads checkpoint weights and optionally restores optimizer, scheduler, and RNG state.
        Preserves backward compatibility with legacy checkpoints (v1, LLM from Scratch, safetensors).
        """
        path = self.resolve_checkpoint_path(checkpoint_path)
        verify_checksum(path)

        target_device = device or (torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        logger.info("Loading checkpoint from %s onto %s", path, target_device)

        if path.suffix == ".safetensors":
            from safetensors.torch import load_file
            sd = load_file(str(path), device=str(target_device))
            raw_payload = {"model_state_dict": sd, "step": 0, "tokens_seen": 0}
        else:
            # Safe checkpoint deserialization: never fall back to unrestricted pickle.
            raw_payload = safe_torch_load(path, map_location="cpu")

        # Extract model state dict
        if isinstance(raw_payload, dict) and "model_state_dict" in raw_payload:
            sd = raw_payload["model_state_dict"]
        elif isinstance(raw_payload, dict) and any("weight" in k for k in raw_payload.keys()):
            sd = raw_payload
        else:
            raise ValueError(f"Unrecognized checkpoint format in {path}")

        # Transfer model weights to model parameters
        # Strip torch.compile / module prefixes if model doesn't use them
        target_keys = set(model.state_dict().keys())
        first_k = next(iter(sd.keys())) if sd else ""
        if first_k and first_k not in target_keys:
            clean_sd = {}
            for k, v in sd.items():
                ck = k
                for pfx in ("_orig_mod.", "module.", "model."):
                    if ck.startswith(pfx) and ck[len(pfx):] in target_keys:
                        ck = ck[len(pfx):]
                        break
                clean_sd[ck] = v
            sd = clean_sd

        try:
            missing, unexpected = model.load_state_dict(sd, strict=False)
            exact_match = len(missing) == 0 and len(unexpected) == 0
        except RuntimeError as r_err:
            logger.warning("Shape mismatch in load_state_dict: %s. Performing safe shape-filtered loading.", r_err)
            exact_match = False
            missing = ["shape_mismatch"]
            unexpected = []

        if not exact_match:
            # Vocabulary adaptation and shape-compatible loading for legacy or mismatched checkpoints
            model_sd = model.state_dict()
            transferred = 0
            adapted_emb = 0
            for k, v in sd.items():
                if k in model_sd and model_sd[k].shape == v.shape:
                    model_sd[k].copy_(v)
                    transferred += 1
                elif ("tok_embeddings" in k or "embed_tokens" in k or "head" in k) and k in model_sd:
                    try:
                        min_v = min(model_sd[k].shape[0], v.shape[0])
                        if len(model_sd[k].shape) > 1 and len(v.shape) > 1:
                            min_dim = min(model_sd[k].shape[1], v.shape[1])
                            model_sd[k][:min_v, :min_dim].copy_(v[:min_v, :min_dim])
                        else:
                            model_sd[k][:min_v].copy_(v[:min_v])
                        adapted_emb += 1
                    except Exception:
                        pass
            model.load_state_dict(model_sd)
            logger.info("Adapted checkpoint loaded: %d exact keys, %d adapted embeddings (missing=%d, unexpected=%d)", transferred, adapted_emb, len(missing), len(unexpected))
        else:
            logger.info("Exact checkpoint match loaded (%d keys) from %s", len(sd), path)

        # Restore optimizers, scheduler, and RNG if requested
        if restore_training_state and isinstance(raw_payload, dict):
            if optimizers is not None:
                muon_opt, adamw_opt = optimizers
                if muon_opt is not None and raw_payload.get("muon_state_dict"):
                    try:
                        muon_opt.load_state_dict(raw_payload["muon_state_dict"])
                        # Ensure optimizer tensor states are transferred to the target compute device
                        for state_entry in muon_opt.state.values():
                            for sk, sv in state_entry.items():
                                if isinstance(sv, torch.Tensor):
                                    state_entry[sk] = sv.to(device=target_device)
                    except Exception as e:
                        logger.warning("Could not restore Muon optimizer state: %s", e)
                if adamw_opt is not None and raw_payload.get("adamw_state_dict"):
                    try:
                        adamw_opt.load_state_dict(raw_payload["adamw_state_dict"])
                        # Ensure optimizer tensor states are transferred to the target compute device
                        for state_entry in adamw_opt.state.values():
                            for sk, sv in state_entry.items():
                                if isinstance(sv, torch.Tensor):
                                    state_entry[sk] = sv.to(device=target_device)
                    except Exception as e:
                        logger.warning("Could not restore AdamW optimizer state: %s", e)

            if scheduler is not None and raw_payload.get("scheduler_state_dict"):
                try:
                    if hasattr(scheduler, "load_state_dict"):
                        scheduler.load_state_dict(raw_payload["scheduler_state_dict"])
                except Exception as e:
                    logger.warning("Could not restore Scheduler state: %s", e)

            # Restore RNG states accurately (ensuring CPU ByteTensors remain on CPU)
            rng = raw_payload.get("rng_states")
            if rng:
                try:
                    if rng.get("torch_cpu") is not None:
                        cpu_rng = rng["torch_cpu"]
                        if isinstance(cpu_rng, torch.Tensor):
                            cpu_rng = cpu_rng.cpu()
                        torch.set_rng_state(cpu_rng)
                    if rng.get("torch_cuda") is not None and torch.cuda.is_available():
                        cuda_rng = rng["torch_cuda"]
                        if isinstance(cuda_rng, list):
                            cuda_rng = [s.cpu() if isinstance(s, torch.Tensor) else s for s in cuda_rng]
                        elif isinstance(cuda_rng, torch.Tensor):
                            cuda_rng = cuda_rng.cpu()
                        torch.cuda.set_rng_state_all(cuda_rng)
                    if rng.get("python") is not None:
                        random.setstate(rng["python"])
                    if rng.get("numpy") is not None:
                        try:
                            import numpy as np
                            np_st = rng["numpy"]
                            if isinstance(np_st[1], torch.Tensor):
                                np_st = (np_st[0], np_st[1].numpy(), int(np_st[2]), int(np_st[3]), float(np_st[4]))
                            np.random.set_state(np_st)
                        except Exception:
                            pass
                except Exception as e:
                    logger.warning("Could not restore RNG states: %s", e)

        return {
            "path": str(path.resolve()),
            "step": raw_payload.get("step", raw_payload.get("global_step", 0)),
            "tokens_seen": raw_payload.get("tokens_seen", 0),
            "phase": raw_payload.get("phase", "pretrain"),
            "phase_start_tokens": raw_payload.get("phase_start_tokens"),
            "phase_start_step": raw_payload.get("phase_start_step"),
            "dataset_tokens": raw_payload.get("dataset_tokens"),
            "dataset_name": raw_payload.get("dataset_name"),
            "val_loss": raw_payload.get("val_loss"),
            "train_loss": raw_payload.get("train_loss"),
            "exact_match": exact_match,
            "version": raw_payload.get("version", "1.0"),
        }

    def inspect_checkpoint(self, checkpoint_path: Union[str, Path]) -> Dict[str, Any]:
        """Reads metadata and parameter statistics safely without loading tensors into GPU or running unsafe pickles."""
        try:
            path = self.resolve_checkpoint_path(checkpoint_path)
        except Exception:
            path = Path(checkpoint_path)
            if not path.exists():
                cand = self.checkpoint_dir / path.name
                if cand.exists():
                    path = cand
                else:
                    return {"error": f"File not found: {checkpoint_path}"}

        stat = path.stat()
        is_saved_model = "models" in path.parts or (path.parent.name != "checkpoints" and path.parent.name != "checkpoints_v2")
        default_model_name = None
        if is_saved_model:
            if path.parent.name and path.parent.name != "models":
                default_model_name = path.parent.name
            else:
                default_model_name = path.stem.replace("_full", "").replace("_stripped", "")
        res: Dict[str, Any] = {
            "filename": path.name,
            "path": str(path.resolve()),
            "size_bytes": stat.st_size,
            "size_mb": round(stat.st_size / (1024 * 1024), 2),
            "modified": stat.st_mtime,
            "is_saved_model": is_saved_model,
            "model_name": default_model_name,
        }

        # Check for companion sidecar JSON metadata first (instant, 0% CPU memory overhead)
        meta_path = path.with_suffix(".json")
        if not meta_path.exists() and (path.parent / "metadata.json").exists():
            meta_path = path.parent / "metadata.json"

        if meta_path.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as mf:
                    meta = json.load(mf)
                res.update({
                    "run_id": meta.get("run_id"),
                    "workspace_id": meta.get("workspace_id", "default"),
                    "version": meta.get("version", "2.0"),
                    "step": meta.get("step", meta.get("global_step", 0)),
                    "tokens_seen": meta.get("tokens_seen", 0),
                    "val_loss": meta.get("val_loss") or meta.get("best_val_loss"),
                    "train_loss": meta.get("train_loss"),
                    "phase": meta.get("phase", "unknown"),
                    "total_params": meta.get("total_params", 0),
                    "format": "pytorch",
                    "model_name": meta.get("custom_name") or meta.get("name") or default_model_name or meta.get("model_id"),
                })
                if self.db is not None:
                    try:
                        with self.db._lock, self.db._get_connection() as conn:
                            row = conn.execute(
                                "SELECT run_id, workspace_id FROM checkpoints WHERE id = ? OR file_path LIKE ? ORDER BY created_at DESC LIMIT 1",
                                (path.stem, f"%{path.name}%"),
                            ).fetchone()
                            if row:
                                if row["run_id"] and not res.get("run_id"):
                                    res["run_id"] = row["run_id"]
                                if row["workspace_id"] and not res.get("workspace_id"):
                                    res["workspace_id"] = row["workspace_id"]
                    except Exception:
                        pass
                res.setdefault("workspace_id", "default")
                return res
            except Exception:
                pass

        try:
            if path.suffix == ".safetensors":
                res["format"] = "safetensors"
            else:
                res["format"] = "pytorch"
                try:
                    chk = torch.load(path, map_location="cpu", weights_only=True)
                except Exception as e:
                    # Record error safely without executing untrusted payload
                    res["load_error"] = str(e)
                    chk = None

                if isinstance(chk, dict):
                    res["version"] = chk.get("version", "1.0")
                    res["step"] = chk.get("step", chk.get("global_step", 0))
                    res["tokens_seen"] = chk.get("tokens_seen", 0)
                    res["val_loss"] = chk.get("val_loss")
                    res["train_loss"] = chk.get("train_loss")
                    res["phase"] = chk.get("phase", "unknown")
                    sd = chk.get("model_state_dict", chk)
                    res["num_tensors"] = len(sd)
                    res["total_params"] = sum(p.numel() for p in sd.values() if isinstance(p, torch.Tensor))
        except Exception as e:
            res["load_error"] = str(e)
        if self.db is not None:
            try:
                with self.db._lock, self.db._get_connection() as conn:
                    row = conn.execute(
                        "SELECT run_id, workspace_id FROM checkpoints WHERE id = ? OR file_path LIKE ? ORDER BY created_at DESC LIMIT 1",
                        (path.stem, f"%{path.name}%"),
                    ).fetchone()
                    if row:
                        if row["run_id"] and not res.get("run_id"):
                            res["run_id"] = row["run_id"]
                        if row["workspace_id"] and not res.get("workspace_id"):
                            res["workspace_id"] = row["workspace_id"]
            except Exception:
                pass
        res.setdefault("workspace_id", "default")
        return res

    def list_checkpoints_on_disk(self, workspace_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Scans checkpoint and model directories for all .pt and .safetensors files, optionally filtered by workspace."""
        files = []
        # Scan standard checkpoints directory
        for ext in ("*.pt", "*.bin", "*.safetensors"):
            for p in self.checkpoint_dir.glob(ext):
                if p.name.startswith(".tmp"):
                    continue
                info = self.inspect_checkpoint(p)
                files.append(info)
        # Scan models directory for saved local packages
        models_root = models_dir()
        if models_root.exists():
            for ext in ("*.pt", "*.bin", "*.safetensors"):
                for p in models_root.glob(f"**/{ext}"):
                    if p.name.startswith(".tmp"):
                        continue
                    info = self.inspect_checkpoint(p)
                    files.append(info)
        files.sort(key=lambda x: x.get("step", 0) or 0, reverse=True)
        if workspace_id:
            files = [f for f in files if f.get("workspace_id", "default") == workspace_id]
        return files

    def save_local_model_package(
        self,
        model_id: str = "general_causal_48m",
        custom_name: Optional[str] = None,
        save_mode: str = "best",
        active_model: Optional[nn.Module] = None,
        active_optimizers: Optional[Tuple[torch.optim.Optimizer, torch.optim.Optimizer]] = None,
        active_scheduler: Optional[Any] = None,
        training_config: Optional[Dict[str, Any]] = None,
        metrics_history: Optional[List[Dict[str, Any]]] = None,
        output_base_dir: Optional[Union[str, Path]] = None,
        workspace_id: str = "default",
        checkpoint_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """
        Saves model weights locally under a custom name or {model_id} name.
        When checkpoint_path is given, that checkpoint file is the only weight source.
        Otherwise weights come from best_model.pt, the active model, or the newest checkpoint:
        1. {name}_full.pt: Complete weights with optimizer/scheduler/RNG states for resuming training.
        2. {name}_stripped.pt: Stripped compact weights for inference (no optimizer moments, minimal size).
        3. High-resolution validation loss & training dynamics charts in the model folder.
        4. Companion metadata.json.
        """
        raw_name = (custom_name.strip() if custom_name and custom_name.strip() else model_id).strip()
        target_name = re.sub(r"[^\w\-_.]", "_", raw_name)
        out_folder = (Path(output_base_dir) if output_base_dir else models_dir()) / target_name
        out_folder.mkdir(parents=True, exist_ok=True)

        logger.info("Saving local model package '%s' into %s (mode=%s)", target_name, out_folder, save_mode)

        # 1. Determine model weights & training states
        payload_to_use: Dict[str, Any] = {}
        best_chk_path = self.checkpoint_dir / "best_model.pt"

        if checkpoint_path is not None:
            payload_to_use = safe_torch_load(Path(checkpoint_path), map_location="cpu")
            if payload_to_use.get("model_id"):
                model_id = str(payload_to_use["model_id"])
            logger.info("Loaded %s for local package '%s'", checkpoint_path, target_name)
        elif save_mode == "best" and best_chk_path.exists():
            try:
                payload_to_use = safe_torch_load(best_chk_path, map_location="cpu")
                logger.info("Loaded best_model.pt for local package '%s'", target_name)
            except Exception as e:
                logger.warning("Could not load best_model.pt (%s), falling back to active model or latest", e)

        if not payload_to_use and active_model is not None:
            # Active model in memory
            muon_sd = None
            adamw_sd = None
            if active_optimizers:
                m_opt, a_opt = active_optimizers
                if m_opt: muon_sd = m_opt.state_dict()
                if a_opt: adamw_sd = a_opt.state_dict()
            sched_sd = active_scheduler.state_dict() if active_scheduler and hasattr(active_scheduler, "state_dict") else None
            
            payload_to_use = {
                "version": "2.0",
                "step": int(getattr(active_scheduler, "current_step", 0) or 0),
                "tokens_seen": int(getattr(active_scheduler, "current_tokens", 0) or 0),
                "model_state_dict": {k: v.cpu() for k, v in unwrap_model(active_model).state_dict().items()},
                "muon_state_dict": muon_sd,
                "adamw_state_dict": adamw_sd,
                "scheduler_state_dict": sched_sd,
                "training_config": training_config or {},
            }
        elif not payload_to_use:
            # Check latest checkpoint in self.checkpoint_dir
            chk_files = [p for p in self.checkpoint_dir.glob("*.pt") if not p.name.startswith(".tmp")]
            if chk_files:
                chk_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                payload_to_use = safe_torch_load(chk_files[0], map_location="cpu")

        if not payload_to_use or "model_state_dict" not in payload_to_use:
            raise RuntimeError(f"No checkpoint or active model weights found to save package '{target_name}'.")

        model_sd = payload_to_use["model_state_dict"]
        step = payload_to_use.get("step", 0)
        tokens_seen = payload_to_use.get("tokens_seen", 0)
        val_loss = payload_to_use.get("val_loss")
        train_loss = payload_to_use.get("train_loss")
        config = payload_to_use.get("training_config") or training_config or {}

        # state_dict includes tied weights twice (embed_tokens and lm_head share
        # the same tensor). Count storage once, matching model.parameters().
        if active_model is not None:
            unique_params = sum(p.numel() for p in unwrap_model(active_model).parameters())
        else:
            unique_params = 0
            seen_storage = set()
            for tensor in model_sd.values():
                if not isinstance(tensor, torch.Tensor):
                    continue
                key = (tensor.data_ptr(), tuple(tensor.shape))
                if key in seen_storage:
                    continue
                seen_storage.add(key)
                unique_params += tensor.numel()

        # 2. Save Full Keep-Training Weights ({target_name}_full.pt)
        full_pt_name = f"{target_name}_full.pt"
        full_pt_path = out_folder / full_pt_name
        full_payload = {
            "version": "2.0",
            "type": "keep_training",
            "model_id": model_id,
            "name": target_name,
            "step": step,
            "tokens_seen": tokens_seen,
            "val_loss": val_loss,
            "train_loss": train_loss,
            "model_state_dict": model_sd,
            "muon_state_dict": payload_to_use.get("muon_state_dict"),
            "adamw_state_dict": payload_to_use.get("adamw_state_dict"),
            "scheduler_state_dict": payload_to_use.get("scheduler_state_dict"),
            "rng_states": payload_to_use.get("rng_states"),
            "training_config": config,
            "timestamp": time.time(),
        }
        torch.save(full_payload, full_pt_path)
        full_size_bytes = full_pt_path.stat().st_size
        full_sha256 = write_checksum(full_pt_path)

        # 3. Save Stripped Smaller Weights for Inference ({target_name}_stripped.pt)
        # Cast floating tensors to float16 or keep as-is, exclude all optimizer states
        stripped_pt_name = f"{target_name}_stripped.pt"
        stripped_pt_path = out_folder / stripped_pt_name
        stripped_sd = {
            k: (v.half() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
            for k, v in model_sd.items()
        }
        stripped_payload = {
            "version": "2.0",
            "type": "stripped_inference",
            "model_id": model_id,
            "name": target_name,
            "step": step,
            "val_loss": val_loss,
            "train_loss": train_loss,
            "total_params": unique_params,
            "model_state_dict": stripped_sd,
            "training_config": config,
            "timestamp": time.time(),
        }
        torch.save(stripped_payload, stripped_pt_path)
        stripped_size_bytes = stripped_pt_path.stat().st_size
        stripped_sha256 = write_checksum(stripped_pt_path)

        # 4. Generate validation loss and training dynamics charts in model folder
        chart_paths: Dict[str, str] = {}
        history = metrics_history
        if not history and self.db is not None:
            # Query recent metrics from database
            try:
                run_id = payload_to_use.get("run_id")
                if run_id:
                    history = self.db.get_metrics_history(run_id, limit=2000)
                else:
                    # Query latest run metrics
                    with self.db._lock, self.db._get_connection() as conn:
                        row = conn.execute("SELECT id FROM runs ORDER BY created_at DESC LIMIT 1").fetchone()
                        if row:
                            history = self.db.get_metrics_history(row["id"], limit=2000)
            except Exception as e:
                logger.warning("Could not retrieve metrics for charts: %s", e)

        if history:
            try:
                from .charts import generate_training_charts
                chart_paths = generate_training_charts(
                    metrics=history,
                    output_dir=out_folder,
                    model_id=target_name,
                    best_step=step,
                    best_val_loss=val_loss,
                )
            except Exception as ce:
                logger.warning("Failed to render charts for model package: %s", ce)

        # 5. Write metadata.json
        resolved_id = target_name if (custom_name and custom_name.strip()) else model_id
        meta_info = {
            "model_id": resolved_id,
            "workspace_id": workspace_id or "default",
            "name": target_name,
            "custom_name": custom_name.strip() if (custom_name and custom_name.strip()) else target_name,
            "saved_at": time.time(),
            "save_mode": save_mode,
            "step": step,
            "val_loss": val_loss,
            "train_loss": train_loss,
            "tokens_seen": tokens_seen,
            "total_parameters": unique_params,
            "config_arch": config,
            "files": {
                "full_weights": {
                    "file_name": full_pt_name,
                    "path": str(full_pt_path.resolve()),
                    "size_bytes": full_size_bytes,
                    "size_mb": round(full_size_bytes / (1024 * 1024), 2),
                    "sha256": full_sha256,
                    "description": "Full weights with Muon & AdamW optimizer states for continuing training",
                },
                "stripped_weights": {
                    "file_name": stripped_pt_name,
                    "path": str(stripped_pt_path.resolve()),
                    "size_bytes": stripped_size_bytes,
                    "size_mb": round(stripped_size_bytes / (1024 * 1024), 2),
                    "sha256": stripped_sha256,
                    "reduction_pct": round((1.0 - stripped_size_bytes / max(1, full_size_bytes)) * 100, 1),
                    "description": "Compact stripped weights for high-efficiency inference",
                },
                "charts": {k: str(Path(v).name) for k, v in chart_paths.items()},
            },
            "training_config": config,
        }
        meta_json_path = out_folder / "metadata.json"
        with open(meta_json_path, "w", encoding="utf-8") as mf:
            json.dump(meta_info, mf, indent=2)

        # 6. Auto-register network config in registry so it appears in LLM Builder & Training selectors
        try:
            reg_dir = data_dir() / "networks" / "registry"
            reg_dir.mkdir(parents=True, exist_ok=True)
            net_path = reg_dir / f"{target_name}.json"
            if not net_path.exists():
                from ..networks.registry import NetworkRegistry
                base_cfg = None
                try:
                    base_cfg = NetworkRegistry().get_network(model_id)
                except Exception:
                    pass
                if not base_cfg:
                    try:
                        base_cfg = NetworkRegistry().get_network("general_causal_48m")
                    except Exception:
                        pass
                if base_cfg:
                    new_cfg = dict(base_cfg)
                    new_cfg["id"] = target_name
                    new_cfg["name"] = target_name
                    new_cfg["workspace_id"] = workspace_id or "default"
                    new_cfg["description"] = f"Saved local model package {target_name} (Trained checkpoint step {step}, val loss {val_loss})."
                    with open(net_path, "w", encoding="utf-8") as nf:
                        json.dump(new_cfg, nf, indent=2)
        except Exception as n_err:
            logger.warning("Could not auto-register network for saved model: %s", n_err)

        return meta_info

    def delete_checkpoint(self, filename_or_path: str) -> bool:
        """Deletes a checkpoint file, its metadata sidecar and its database row."""
        path = Path(filename_or_path)
        if not path.is_absolute():
            path = self.checkpoint_dir / path.name

        chk_id = path.stem
        removed = False

        if path.exists():
            try:
                path.unlink()
                sidecar = checksum_path(path)
                if sidecar.exists():
                    sidecar.unlink()
                removed = True
            except Exception as e:
                logger.warning("Could not unlink %s: %s", path, e)
                return False

        # Delete companion JSON if present
        meta_path = path.with_suffix(".json")
        if meta_path.exists():
            try:
                meta_path.unlink()
            except Exception:
                pass

        # Always clear the row: a checkpoint whose file was removed outside the app
        # must not stay listed forever as a broken entry.
        if self.db is not None:
            try:
                if self.db.delete_checkpoint(chk_id) is not None:
                    removed = True
            except Exception:
                pass
        return removed

    def _checkpoint_phase(self, path: Path) -> Optional[str]:
        """Read the phase from the companion JSON written beside a checkpoint."""
        meta_path = path.with_suffix(".json")
        if not meta_path.is_file():
            return None
        try:
            with open(meta_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            phase = payload.get("phase")
            return str(phase) if phase else None
        except Exception:
            return None

    def prune_checkpoints(
        self, keep_last_n: int = 4, current_phase: Optional[str] = None
    ) -> List[str]:
        """
        Retains a rolling checkpoint window without erasing completed phases.

        The newest ``keep_last_n`` files belong to ``current_phase``.  In
        addition, the latest checkpoint of every earlier phase is kept as an
        immutable phase anchor.  Without that anchor, starting SFT would prune
        the last pretrain checkpoint and make a clean retrain impossible.
        ``best_model.pt`` is always preserved.
        """
        if keep_last_n <= 0:
            return []

        step_files: List[Tuple[int, float, Path, Optional[str]]] = []
        for p in self.checkpoint_dir.glob("*.pt"):
            if p.name.startswith(".tmp") or p.name == "best_model.pt":
                continue
            # Per-phase best and final checkpoints are permanent anchors.
            if p.name.startswith("best_") or p.name.startswith("final_"):
                continue

            # Extract step number if available from filename or fallback to mtime
            step_num = 0
            m = re.findall(r"step_(\d+)", p.name)
            if m:
                step_num = int(m[-1])
            else:
                try:
                    step_num = int(p.stat().st_mtime)
                except Exception:
                    pass

            step_files.append((step_num, p.stat().st_mtime, p, self._checkpoint_phase(p)))

        # Sort ascending by file mtime (oldest first, so newly saved runs/steps are never purged over old runs)
        step_files.sort(key=lambda x: x[1])

        if current_phase is None:
            to_delete = step_files[:-keep_last_n]
        else:
            current = [item for item in step_files if item[3] == current_phase]
            anchors: dict[str, Tuple[int, float, Path, Optional[str]]] = {}
            for item in step_files:
                if item[3] == current_phase:
                    continue
                key = item[3] or "unknown"
                previous = anchors.get(key)
                # Keep the newest checkpoint of each completed phase.
                if previous is None or (item[0], item[1]) > (previous[0], previous[1]):
                    anchors[key] = item
            keep = set(current[-keep_last_n:]) | set(anchors.values())
            to_delete = [item for item in step_files if item not in keep]

        deleted: List[str] = []
        for step_num, mtime, file_path, _phase in to_delete:
            try:
                logger.info("Pruning old checkpoint: %s (step %d)", file_path.name, step_num)
                if self.delete_checkpoint(file_path.name):
                    deleted.append(file_path.name)
            except Exception as err:
                logger.warning("Failed to prune checkpoint %s: %s", file_path.name, err)

        return deleted

