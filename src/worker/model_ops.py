"""Model package operations shared by the dashboard and desktop shell."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict

import torch

from ..utils.paths import models_dir


def _safe_model_id(model_id: str) -> str:
    safe_id = re.sub(r"[^\w\-_.]", "_", model_id).strip(".")
    if not safe_id:
        raise ValueError("Invalid model id")
    return safe_id


def _load_package(safe_id: str) -> tuple[Path, Dict[str, Any], Dict[str, Any]]:
    folder = models_dir() / safe_id
    candidates = [folder / f"{safe_id}_stripped.pt", folder / f"{safe_id}_full.pt"]
    checkpoint = next((path for path in candidates if path.is_file()), None)
    if checkpoint is None:
        raise FileNotFoundError(f"No saved model package found for {safe_id}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    info: Dict[str, Any] = {}
    meta_path = folder / "metadata.json"
    if meta_path.is_file():
        try:
            info = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            info = {}
    return checkpoint, payload, info


def _resolve_config(info: Dict[str, Any]) -> Dict[str, Any]:
    training_cfg = info.get("training_config") or {}
    if not isinstance(training_cfg, dict):
        training_cfg = {}
    config_arch = info.get("config_arch")
    if not isinstance(config_arch, dict):
        config_arch = {}
    config = {**config_arch, **training_cfg}
    if not config and info.get("model_id"):
        try:
            from ..networks.registry import NetworkRegistry

            config = NetworkRegistry().get_network(str(info["model_id"])) or {}
        except Exception:
            config = {}
    return config


def save_checkpoint_package(checkpoint: str, name: str | None = None) -> Dict[str, Any]:
    """Package one checkpoint file as a saved model in models/{name}/.

    Refuses to write into a folder that already holds files, so an existing
    saved model is never overwritten.
    """
    source = Path(checkpoint)
    if source.suffix != ".pt" or not source.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint}")
    safe_name = _safe_model_id(name or source.stem)
    folder = models_dir() / safe_name
    if folder.is_dir() and any(folder.iterdir()):
        raise FileExistsError(f"A saved model named '{safe_name}' already exists")

    from ..checkpoints.manager import CheckpointManager

    manager = CheckpointManager(checkpoint_dir=source.parent)
    package = manager.save_local_model_package(
        custom_name=safe_name,
        save_mode="best",
        checkpoint_path=source,
    )
    return {"success": True, "package": package}


def _checkpoint_source_dirs(db: Any) -> list[Path]:
    """Active workspace checkpoint dir first, then the shared checkpoints dir."""
    from ..utils.paths import checkpoints_dir, workspaces_dir

    dirs: list[Path] = []
    workspace_id = "default"
    if db is not None:
        try:
            workspace = db.get_active_workspace() or {}
            workspace_id = str(workspace.get("id") or "default")
        except Exception:
            workspace_id = "default"
    if workspace_id and workspace_id != "default":
        dirs.append(workspaces_dir() / workspace_id / "checkpoints")
    dirs.append(checkpoints_dir())
    unique: list[Path] = []
    for directory in dirs:
        if directory not in unique:
            unique.append(directory)
    return unique


def _pick_checkpoint(mode: str, dirs: list[Path]) -> Path:
    """Resolves the checkpoint requested by save mode ('best' or 'current')."""
    existing = [directory for directory in dirs if directory.is_dir()]
    if mode == "best":
        # Prefer the best checkpoint of the most recently updated phase, so
        # saving after SFT does not package the pretrain weights.
        best: list[Path] = []
        for directory in existing:
            for candidate in directory.glob("best_*.pt"):
                if candidate.name == "best_model.pt":
                    continue
                if candidate.is_file() and candidate.stat().st_size > 0:
                    best.append(candidate)
        if best:
            return max(best, key=lambda path: (path.stat().st_mtime, path.name))
        for directory in existing:
            candidate = directory / "best_model.pt"
            if candidate.is_file() and candidate.stat().st_size > 0:
                return candidate
        raise FileNotFoundError(
            "No best checkpoint found yet. Run a training session so a best_<phase>.pt checkpoint is written."
        )

    current: list[Path] = []
    for directory in existing:
        for candidate in directory.glob("*.pt"):
            if candidate.name.startswith(".tmp") or candidate.name == "best_model.pt":
                continue
            if candidate.is_file() and candidate.stat().st_size > 0:
                current.append(candidate)
    if current:
        return max(current, key=lambda path: (path.stat().st_mtime, path.name))
    # Only a best checkpoint exists so far: it is still the latest saved state.
    for directory in existing:
        candidate = directory / "best_model.pt"
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    raise FileNotFoundError(
        "No checkpoint found yet. Run a training session or save a checkpoint first."
    )


def save_model_package(
    model_id: str = "general_causal_48m",
    name: str | None = None,
    mode: str = "best",
    db: Any = None,
) -> Dict[str, Any]:
    """Packages the requested trained weights into models/{name}/ for the desktop app.

    The desktop shell cannot hold the live worker model, so 'current' packages the
    newest checkpoint written by training (best_model.pt is the fallback).
    """
    from ..checkpoints.manager import CheckpointManager

    if mode not in ("best", "current"):
        raise ValueError(f"Unsupported save mode: {mode}")

    if db is None:
        from ..db.database import StudioDatabase

        db = StudioDatabase()
    workspace_id = "default"
    try:
        workspace = db.get_active_workspace() or {}
        workspace_id = str(workspace.get("id") or "default")
    except Exception:
        workspace_id = "default"

    source = _pick_checkpoint(mode, _checkpoint_source_dirs(db))
    safe_name = _safe_model_id(name or model_id)
    manager = CheckpointManager(checkpoint_dir=source.parent, db=db)
    package = manager.save_local_model_package(
        model_id=model_id,
        custom_name=safe_name,
        save_mode=mode,
        checkpoint_path=source,
        workspace_id=workspace_id,
    )
    return {"success": True, "package": package}


def list_saved_models() -> Dict[str, Any]:
    """List saved packages in the same shape as GET /api/models."""
    items = []
    root = models_dir()
    for folder in sorted(root.iterdir(), key=lambda path: path.name):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        metadata: Dict[str, Any] = {}
        meta_path = folder / "metadata.json"
        if meta_path.is_file():
            try:
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                metadata = {}
        files = []
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix in (".pt", ".gguf", ".safetensors"):
                files.append({
                    "name": path.name,
                    "bytes": path.stat().st_size,
                    "has_sha256": path.with_suffix(path.suffix + ".sha256").is_file(),
                })
        items.append({
            "id": folder.name,
            "name": metadata.get("custom_name") or metadata.get("name") or folder.name,
            "saved_at": metadata.get("saved_at"),
            "step": metadata.get("step"),
            "val_loss": metadata.get("val_loss"),
            "total_parameters": metadata.get("total_parameters"),
            "files": files,
            "metadata": metadata,
        })
    items.sort(key=lambda item: item.get("saved_at") or 0, reverse=True)
    return {"models": items, "total": len(items)}


def export_saved_model_gguf(
    model_id: str,
    *,
    quant: str = "Q8_0",
    arch: str = "auto",
    tokenizer_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Export a saved package using its own saved architecture metadata."""
    from ..infer.gguf_export import export_gguf

    safe_id = _safe_model_id(model_id)
    checkpoint, payload, info = _load_package(safe_id)
    config = _resolve_config(info)
    tokenizer_path = Path(tokenizer_dir) if tokenizer_dir else Path(__file__).resolve().parents[1] / "tokenizer"
    manifest = export_gguf(
        payload,
        models_dir() / safe_id / f"{safe_id}-{arch}-{quant.upper()}.gguf",
        quant=quant,
        metadata={
            "general.name": safe_id,
            "general_causal.source_checkpoint": str(checkpoint),
        },
        architecture=arch,
        config=config,
        tokenizer_dir=tokenizer_path,
    )
    return {"success": True, "model_id": safe_id, **manifest}


def main() -> None:
    parser = argparse.ArgumentParser(description="Saved model package operations")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    export = sub.add_parser("export-gguf")
    export.add_argument("--model", required=True)
    export.add_argument("--quant", default="Q8_0")
    export.add_argument("--arch", default="auto")
    export.add_argument("--tokenizer", default=None)
    save_model = sub.add_parser("save-model")
    save_model.add_argument("--model-id", default="general_causal_48m")
    save_model.add_argument("--name", default=None)
    save_model.add_argument("--mode", choices=["best", "current"], default="best")
    save_ckpt = sub.add_parser("save-checkpoint")
    save_ckpt.add_argument("--checkpoint", required=True)
    save_ckpt.add_argument("--name", default=None)
    args = parser.parse_args()

    try:
        if args.command == "list":
            result = list_saved_models()
        elif args.command == "export-gguf":
            result = export_saved_model_gguf(
                args.model,
                quant=args.quant,
                arch=args.arch,
                tokenizer_dir=args.tokenizer,
            )
        elif args.command == "save-model":
            result = save_model_package(
                model_id=args.model_id,
                name=args.name,
                mode=args.mode,
            )
        elif args.command == "save-checkpoint":
            result = save_checkpoint_package(args.checkpoint, name=args.name)
        else:
            result = {"error": f"Unknown command: {args.command}"}
    except Exception as exc:
        result = {"error": str(exc)}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
