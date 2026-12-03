"""
tests/unit/test_checkpoint_resume.py
Verifies checkpoint resume mechanics in training worker:
1. Verifies payload with 'resume_checkpoint' is recognized and loaded into model.
2. Verifies weights are actually applied, preserving step count and not re-initializing to random weights.
3. Verifies metric dictionary aliases (loss, learning_rate, step_time_ms, tokens_seen).
"""

from pathlib import Path
import tempfile
import torch
import pytest

from src.model.architecture import ModelConfig, CausalLM
from src.checkpoints.manager import CheckpointManager
from src.db.database import StudioDatabase


def test_checkpoint_resume_weights_applied():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        db = StudioDatabase(db_path=db_path)
        chk_dir = Path(tmpdir) / "checkpoints"
        chk_dir.mkdir(parents=True, exist_ok=True)
        mgr = CheckpointManager(db=db, checkpoint_dir=chk_dir)

        # Create model 1 and modify weights to known values
        cfg = ModelConfig(n_layers=2, d_model=128, n_q=2, n_kv=1, d_h=64, d_ff=256, vocab_size=512)
        model1 = CausalLM(cfg)
        with torch.no_grad():
            for p in model1.parameters():
                p.fill_(0.42)

        # Save checkpoint
        chk_path = mgr.save_checkpoint(
            model=model1,
            step=1234,
            tokens_seen=56789,
            val_loss=2.625,
            train_loss=2.500,
            filename_prefix="test_model",
        )
        assert Path(chk_path).exists()

        # Create model 2 with random/zero weights
        model2 = CausalLM(cfg)
        with torch.no_grad():
            for p in model2.parameters():
                p.fill_(0.0)

        # Load checkpoint into model 2
        res = mgr.load_checkpoint(
            checkpoint_path=chk_path,
            model=model2,
            restore_training_state=False,
        )

        assert res["step"] == 1234
        assert res["tokens_seen"] == 56789
        assert res["val_loss"] == 2.625

        # Verify weights were actually loaded and match 0.42
        for p in model2.parameters():
            assert torch.allclose(p, torch.tensor(0.42), atol=1e-5), "Weights not loaded into model!"


def test_checkpoint_resume_relative_path_resolution():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        db = StudioDatabase(db_path=db_path)
        chk_dir = Path(tmpdir) / "checkpoints"
        chk_dir.mkdir(parents=True, exist_ok=True)
        mgr = CheckpointManager(db=db, checkpoint_dir=chk_dir)

        cfg = ModelConfig(n_layers=2, d_model=128, n_q=2, n_kv=1, d_h=64, d_ff=256, vocab_size=512)
        model = CausalLM(cfg)
        chk_path = mgr.save_checkpoint(
            model=model,
            step=50,
            tokens_seen=1000,
            filename_prefix="relative_snap",
        )
        filename = Path(chk_path).name

        # Load using just the filename
        res = mgr.load_checkpoint(
            checkpoint_path=filename,
            model=model,
            restore_training_state=False,
        )
        assert res["step"] == 50


def test_architecture_is_recovered_from_checkpoint_metadata():
    """A checkpoint alone is enough to rebuild the model used to write it."""
    from src.training.factory import create_model_from_dict
    from src.checkpoints.manager import architecture_from_checkpoint

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        chk_dir = Path(tmpdir) / "checkpoints"
        chk_dir.mkdir(parents=True, exist_ok=True)
        mgr = CheckpointManager(db=None, checkpoint_dir=chk_dir)

        cfg = ModelConfig(
            vocab_size=128,
            d_model=256,
            n_layers=3,
            n_q=8,
            n_kv=1,
            d_h=32,
            d_ff=512,
            kernel_size=3,
            use_local_conv=True,
            qk_norm=True,
        )
        model = CausalLM(cfg)

        class _Wrapper(torch.nn.Module):
            """Minimal DDP-like wrapper that must not hide the config."""

            def __init__(self, inner):
                super().__init__()
                self.module = inner

        chk_path = mgr.save_checkpoint(
            model=_Wrapper(model),
            step=7,
            tokens_seen=700,
            filename_prefix="moved_checkpoint",
        )

        detected = mgr.detect_architecture(chk_path)
        assert detected["source"] in ("metadata", "metadata+weights")
        recovered = detected["config"]
        assert recovered["vocab_size"] == 128
        assert recovered["d_model"] == 256
        assert recovered["n_layers"] == 3
        assert recovered["n_q"] == 8
        assert recovered["n_kv"] == 1  # MQA is never widened during recovery.
        assert recovered["d_h"] == 32
        assert recovered["d_ff"] == 512
        assert recovered["kernel_size"] == 3
        assert recovered["use_local_conv"] is True
        assert recovered["qk_norm"] is True
        assert recovered["residual_scale"] is True

        rebuilt = create_model_from_dict(recovered)
        mgr.load_checkpoint(chk_path, rebuilt, restore_training_state=False)
        for original, restored in zip(model.state_dict().values(), rebuilt.state_dict().values()):
            assert torch.equal(original, restored)


def test_architecture_is_inferred_from_bare_state_dict():
    """Older checkpoints without metadata fall back to tensor-shape inference."""
    from src.checkpoints.manager import architecture_from_checkpoint

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        cfg = ModelConfig(
            vocab_size=128,
            d_model=256,
            n_layers=2,
            n_q=4,
            n_kv=1,
            d_h=64,
            d_ff=512,
            kernel_size=4,
            use_local_conv=False,
            qk_norm=False,
        )
        model = CausalLM(cfg)
        bare_path = Path(tmpdir) / "legacy_weights.pt"
        torch.save({"model_state_dict": model.state_dict()}, bare_path)

        detected = architecture_from_checkpoint(bare_path)
        recovered = detected["config"]
        assert detected["source"] == "weights"
        assert recovered["vocab_size"] == 128
        assert recovered["d_model"] == 256
        assert recovered["n_layers"] == 2
        assert recovered["n_q"] == 4
        assert recovered["n_kv"] == 1
        assert recovered["d_h"] == 64
        assert recovered["d_ff"] == 512
        assert recovered["use_local_conv"] is False
        assert recovered["qk_norm"] is False
        assert recovered["residual_scale"] is False


def test_architecture_detection_skips_redundant_weight_load_with_full_sidecar(monkeypatch):
    """Complete companion metadata is trusted without a second full torch.load."""
    import src.checkpoints.manager as manager_module

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        chk_dir = Path(tmpdir) / "checkpoints"
        chk_dir.mkdir(parents=True, exist_ok=True)
        mgr = CheckpointManager(db=None, checkpoint_dir=chk_dir)
        cfg = ModelConfig(
            vocab_size=128,
            d_model=256,
            n_layers=2,
            n_q=4,
            n_kv=1,
            d_h=64,
            d_ff=512,
            kernel_size=3,
            use_local_conv=True,
            qk_norm=True,
        )
        chk_path = mgr.save_checkpoint(
            model=CausalLM(cfg),
            step=11,
            tokens_seen=1100,
            filename_prefix="sidecar_only",
        )

        def _unexpected_load(*args, **kwargs):
            raise AssertionError("checkpoint weights should not be read twice")

        monkeypatch.setattr(manager_module, "safe_torch_load", _unexpected_load)
        detected = mgr.detect_architecture(chk_path)
        assert detected["source"] == "metadata"
        assert detected["config"]["d_model"] == 256
        assert detected["config"]["n_kv"] == 1


def test_architecture_is_inferred_from_safetensors():
    """Imported safetensors checkpoints are self-describing too."""
    from safetensors.torch import save_file
    from src.checkpoints.manager import architecture_from_checkpoint

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        model = CausalLM(
            ModelConfig(
                vocab_size=64,
                d_model=128,
                n_layers=1,
                n_q=2,
                n_kv=1,
                d_h=64,
                d_ff=256,
                kernel_size=3,
            )
        )
        # Tied embeddings cannot be serialized twice by safetensors; real
        # tied exports omit the lm_head alias and infer it on load.
        tensors = {
            k: v.clone().contiguous()
            for k, v in model.state_dict().items()
            if k != "lm_head.weight"
        }
        path = Path(tmpdir) / "imported.safetensors"
        save_file(tensors, str(path))

        detected = architecture_from_checkpoint(path)
        assert detected["source"] == "weights"
        assert detected["config"]["vocab_size"] == 64
        assert detected["config"]["d_model"] == 128
        assert detected["config"]["n_layers"] == 1
        assert detected["config"]["n_q"] == 2
        assert detected["config"]["n_kv"] == 1
