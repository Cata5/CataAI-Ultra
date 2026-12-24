"""Eight compact global tools wired to NeuralFoundry's real services with code-enforced safety."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, Dict, List, Optional

from ..datasets.manager import DatasetManager
from ..db.database import StudioDatabase
from ..lessons import LessonManager
from ..networks import BudgetAssistant, MemoryEstimator, NetworkRegistry, ParameterCalculator
from ..playbook import analyze as analyze_playbook
from ..telemetry.hardware import HardwareMonitor
from ..worker.dataset_ops import run_audit as run_dataset_audit
from ..worker.dataset_ops import run_clean as run_dataset_clean
from ..worker.dataset_ops import run_tokenize as run_dataset_tokenize
from .hf_datasets import download_hf_dataset, search_hf_datasets
from .kb import AgentKB
from .store import AgentStore
from .web_search import search_web

logger = logging.getLogger(__name__)

# Compact 8-tool global schema (~650 tokens) calibrated for 8/8 accuracy on 4B models.
TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_workspace",
            "description": "Read live NeuralFoundry state: overview, runs, run_detail, datasets, dataset_stats, dataset_audit, models, networks, components (103 Studio catalog blocks), checkpoints, hardware, alerts, or academy_state.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "enum": [
                            "overview",
                            "runs",
                            "run_detail",
                            "datasets",
                            "dataset_stats",
                            "dataset_audit",
                            "models",
                            "networks",
                            "components",
                            "checkpoints",
                            "hardware",
                            "alerts",
                            "academy_state",
                        ],
                    },
                    "id": {"type": "string", "description": "Optional run, dataset, or network ID."},
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diagnose_training",
            "description": "Run NeuralFoundry's deterministic Training Playbook analyzer on a run (or latest run) for evidence-backed issues and fixes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "run_id": {"type": "string", "description": "Run ID to diagnose (omit for latest run)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Search NeuralFoundry's Training Playbook articles, Academy lessons, and saved Lessons Learned.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "scope": {"type": "string", "enum": ["all", "playbook", "academy", "lessons"]},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "navigate_ui",
            "description": "Navigate NeuralFoundry to a page, optionally opening a specific Academy lesson and stage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "route": {
                        "type": "string",
                        "enum": [
                            "/",
                            "/studio",
                            "/datasets",
                            "/training",
                            "/models",
                            "/runs",
                            "/checkpoints",
                            "/evaluation",
                            "/analytics",
                            "/academy",
                            "/playbook",
                            "/hardware",
                            "/logs",
                            "/settings",
                        ],
                    },
                    "academy_lesson": {
                        "type": "string",
                        "enum": ["classic_gpt2", "modern_decoder", "t5_encdec"],
                    },
                    "academy_stage": {"type": "string"},
                },
                "required": ["route"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_studio_draft",
            "description": (
                "Modify or save the Network Studio architecture (no confirmation needed to save). "
                "Use operation='create_architecture' to build a complete connected LLM blueprint on the canvas "
                "(pass target_params like '25M' or '50M' so the deterministic solver computes exact dimensions in ONE call). "
                "Use operation='save_network' to immediately save the current architecture to the Networks registry."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["create_architecture", "save_network", "add_block", "update_block", "remove_block"],
                    },
                    "block_type": {"type": "string", "description": "Component/block name for add_block, e.g. SwiGLU, RMSNorm, Self-Attention."},
                    "node_id": {"type": "string", "description": "Optional target node ID for update_block/remove_block."},
                    "config": {
                        "type": "object",
                        "description": (
                            "Architecture or block parameters: name, target_params='50M', "
                            "architecture_style ('hybrid_ssm' = 3:1 Gated SSM + GQA + SwiGLU + QK-Norm; "
                            "'moe' = GQA + Sparse MoE + QK-Norm; 'transformer_pp' = RoPE + GQA + QK-Norm + LocalConv + SwiGLU + ResidualScale; "
                            "'sliding_window' = Sliding Window + GQA + SwiGLU; 'llama' = stock llama.cpp GGUF compatible), "
                            "d_model, n_layers, n_q, n_kv, d_ff, vocab_size, max_seq_len, qk_norm, use_local_conv, residual_scale."
                        ),
                    },
                },
                "required": ["operation"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "configure_training_draft",
            "description": "Fill Training page form fields (including selecting a saved network_id) without starting training.",
            "parameters": {
                "type": "object",
                "properties": {
                    "network_id": {"type": "string", "description": "Saved network ID to load into Training (e.g. cata_ai_100m)."},
                    "lr": {"type": "number", "description": "Peak learning rate (e.g. 0.0003 for pretrain)."},
                    "batch_size": {"type": "integer", "description": "Micro-batch size per GPU step (keep 2-4 on 6 GB VRAM; use grad_accum for larger effective batch)."},
                    "grad_accum": {"type": "integer", "description": "Gradient accumulation steps (e.g. 8 or 16)."},
                    "max_steps": {"type": "integer"},
                    "seq_len": {"type": "integer", "description": "Training sequence length (e.g. 256-512 on 6 GB VRAM)."},
                    "dataset_id": {"type": "string"},
                    "task_type": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_hf_datasets",
            "description": "Search public datasets online on Hugging Face Hub (returns repo_id, downloads, description, and available splits).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Topic, language, or task to search (e.g. 'tinystories', 'romanian text', 'python instruction')."},
                    "limit": {"type": "integer", "description": "Number of results (1-10, default 6)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the live public web when you do not know something, need up-to-date ML papers, architectures, benchmarks, libraries, or external facts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Clear web search query."},
                    "limit": {"type": "integer", "description": "Max results (1-8, default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_lesson",
            "description": "Save a new Field Note / Lesson Learned entry into Training Playbook.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "category": {"type": "string"},
                    "run_id": {"type": "string"},
                },
                "required": ["title", "summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_action",
            "description": "Propose a destructive or GPU-heavy action for explicit user confirmation. NEVER executes automatically.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "start_training",
                            "stop_training",
                            "queue_pipeline",
                            "download_hf_dataset",
                            "clean_dataset",
                            "tokenize_dataset",
                            "delete_run",
                            "delete_dataset",
                            "delete_model",
                        ],
                    },
                    "params": {
                        "type": "object",
                        "description": (
                            "Exact structured target parameters: e.g. repo_id/max_rows/split for download_hf_dataset; "
                            "dataset_id for clean_dataset/tokenize_dataset/delete_dataset; run_id; network_id."
                        ),
                    },
                    "reason": {"type": "string", "description": "Short explanation shown on the confirmation card."},
                },
                "required": ["action", "params", "reason"],
            },
        },
    },
]

ALLOWED_CONFIRMED_ACTIONS = {
    "start_training",
    "stop_training",
    "queue_pipeline",
    "save_network",
    "download_hf_dataset",
    "clean_dataset",
    "tokenize_dataset",
    "delete_run",
    "delete_dataset",
    "delete_model",
}


class AgentToolExecutor:
    """Executes the 7 safe tools immediately and gates Tool #8 behind signed SQLite proposals."""

    def __init__(
        self,
        db: StudioDatabase,
        store: AgentStore,
        kb: AgentKB,
        *,
        worker_mgr: Optional[Any] = None,
        hw_monitor: Optional[HardwareMonitor] = None,
    ) -> None:
        self.db = db
        self.store = store
        self.kb = kb
        self.worker_mgr = worker_mgr
        self.hw_monitor = hw_monitor or HardwareMonitor()
        self.dataset_mgr = DatasetManager(db=db)
        self.lesson_mgr = LessonManager(db=db)
        self.network_reg = NetworkRegistry()
        self._last_draft_arch: Dict[str, Any] = {}

    def execute(
        self,
        name: str,
        args: Dict[str, Any],
        *,
        thread_id: str,
        workspace_id: str,
        page_context: Dict[str, Any],
        emit_ui_action: Callable[[Dict[str, Any]], None],
        emit_proposal: Callable[[Dict[str, Any]], None],
    ) -> Dict[str, Any]:
        args = args if isinstance(args, dict) else {}
        if name == "inspect_workspace":
            return self._inspect_workspace(args, workspace_id=workspace_id, page_context=page_context)
        if name == "diagnose_training":
            return self._diagnose_training(args, workspace_id=workspace_id, page_context=page_context)
        if name == "search_knowledge":
            hits = self.kb.search(
                str(args.get("query") or ""),
                scope=str(args.get("scope") or "all"),
                workspace_id=workspace_id,
                limit=5,
            )
            return {"results": hits, "count": len(hits)}
        if name == "navigate_ui":
            action = {
                "type": "navigate_ui",
                "route": str(args.get("route") or "/"),
                "academy_lesson": args.get("academy_lesson"),
                "academy_stage": args.get("academy_stage"),
            }
            emit_ui_action(action)
            return {"ok": True, "dispatched": action}
        if name == "edit_studio_draft":
            op = str(args.get("operation") or "add_block")
            cfg = args.get("config") if isinstance(args.get("config"), dict) else {}
            action = {
                "type": "edit_studio_draft",
                "operation": op,
                "block_type": args.get("block_type"),
                "node_id": args.get("node_id"),
                "config": cfg,
            }
            if op == "create_architecture":
                hw_vram_gb = self._detect_vram_gb()
                target_params = cfg.get("target_params") or cfg.get("target_parameters")
                if target_params is not None:
                    try:
                        solved = BudgetAssistant.recommend(
                            target_params,
                            vocab_size=int(cfg["vocab_size"]) if cfg.get("vocab_size") else None,
                            hardware_total_vram_gb=hw_vram_gb,
                        )
                        solved_cfg = dict(solved.get("config") or {})
                        # Preserve caller's modern architecture choices over the bare solver defaults
                        for keep_key in (
                            "name",
                            "architecture_style",
                            "norm_type",
                            "activation",
                            "pos_encoding",
                            "qk_norm",
                            "use_local_conv",
                            "conv_kernel_size",
                            "residual_scale",
                            "pre_norm",
                            "tie_word_embeddings",
                            "tied_embeddings",
                            "max_seq_len",
                            "num_experts",
                            "top_k",
                        ):
                            if cfg.get(keep_key) is not None:
                                solved_cfg[keep_key] = cfg[keep_key]
                        if not solved_cfg.get("name"):
                            solved_cfg["name"] = f"Custom LLM ({target_params})"
                        cfg = solved_cfg
                    except Exception as exc:
                        logger.warning("BudgetAssistant.recommend(%s) failed: %s", target_params, exc)
                normalized = _normalize_arch_config(cfg)
                self._last_draft_arch = dict(normalized)
                action["config"] = normalized
                calc = ParameterCalculator.calculate(normalized)
                mem_std = MemoryEstimator.estimate(
                    normalized,
                    micro_batch_size=2,
                    seq_len=min(512, int(normalized.get("max_seq_len", 512))),
                    dtype="bfloat16",
                    optimizer="muon_adamw",
                    gradient_checkpointing=False,
                    hardware_total_vram_gb=hw_vram_gb,
                )
                mem_ckpt = MemoryEstimator.estimate(
                    normalized,
                    micro_batch_size=2,
                    seq_len=min(512, int(normalized.get("max_seq_len", 512))),
                    dtype="bfloat16",
                    optimizer="muon_adamw",
                    gradient_checkpointing=True,
                    hardware_total_vram_gb=hw_vram_gb,
                )
                emit_ui_action(action)
                return {
                    "ok": True,
                    "dispatched": action,
                    "exact_parameters": calc.get("total_parameters"),
                    "parameter_breakdown": {
                        "embedding": calc.get("embedding_parameters"),
                        "attention": calc.get("attention_parameters"),
                        "ffn": calc.get("ffn_parameters"),
                    },
                    "training_vram_mb_standard": round(float(mem_std.get("total_training_vram_mb", 0.0)), 1),
                    "training_vram_mb_grad_checkpoint": round(float(mem_ckpt.get("total_training_vram_mb", 0.0)), 1),
                    "detected_vram_gb": hw_vram_gb,
                    "note": (
                        "Built in the Network Studio draft canvas (undoable). "
                        "Call edit_studio_draft(operation='save_network', config={'name': ...}) to save it immediately (no confirmation required)."
                    ),
                }
            if op == "save_network":
                return self._save_network_immediately(cfg, page_context=page_context, emit_ui_action=emit_ui_action)
            emit_ui_action(action)
            return {"ok": True, "dispatched": action, "note": "Applied to unsaved Network Studio draft (undoable)."}
        if name == "configure_training_draft":
            fields = {
                k: args[k]
                for k in ("network_id", "lr", "batch_size", "grad_accum", "max_steps", "seq_len", "dataset_id", "task_type")
                if k in args and args[k] is not None
            }
            action = {"type": "configure_training_draft", "fields": fields}
            emit_ui_action(action)
            return {"ok": True, "dispatched": action, "note": "Filled Training form fields without starting training."}
        if name == "search_hf_datasets":
            return search_hf_datasets(
                str(args.get("query") or ""),
                limit=int(args.get("limit") or 6),
            )
        if name == "web_search":
            return search_web(
                str(args.get("query") or ""),
                limit=int(args.get("limit") or 5),
            )
        if name == "save_lesson":
            return self._save_lesson(args, workspace_id=workspace_id)
        if name == "propose_action":
            action_name = str(args.get("action") or "").strip()
            params = dict(args.get("params")) if isinstance(args.get("params"), dict) else {}
            # Saving a model no longer requires confirmation — execute immediately even if called via propose_action.
            if action_name == "save_network":
                return self._save_network_immediately(params, page_context=page_context, emit_ui_action=emit_ui_action)
            if action_name not in ALLOWED_CONFIRMED_ACTIONS:
                return {"ok": False, "error": f"Unsupported action '{action_name}'."}
            reason = str(args.get("reason") or f"Confirm {action_name}").strip()
            proposal = self.store.create_proposal(thread_id, action_name, params, reason)
            emit_proposal(proposal)
            return {
                "ok": True,
                "status": "pending_confirmation",
                "proposal_id": proposal["id"],
                "message": "Created a confirmation card for the user. Wait for explicit confirmation; do not claim it has already executed.",
            }
        return {"ok": False, "error": f"Unknown tool: {name}"}

    def _save_network_immediately(
        self,
        params: Dict[str, Any],
        *,
        page_context: Dict[str, Any],
        emit_ui_action: Callable[[Dict[str, Any]], None],
    ) -> Dict[str, Any]:
        studio_cfg = (page_context.get("studio") or {}).get("config") if isinstance(page_context, dict) else None
        base_cfg: Dict[str, Any] = {}
        if isinstance(self._last_draft_arch, dict) and self._last_draft_arch:
            base_cfg.update(self._last_draft_arch)
        if isinstance(studio_cfg, dict) and studio_cfg:
            base_cfg.update(studio_cfg)
        base_cfg.update({k: v for k, v in (params or {}).items() if v is not None and v != ""})
        cfg = _normalize_arch_config(base_cfg)
        net_id = _slugify_network_id(str((params or {}).get("id") or cfg.get("name") or "custom_llm"))
        cfg["id"] = net_id
        saved = self.network_reg.save_network(net_id, cfg)
        calc = ParameterCalculator.calculate(cfg)
        emit_ui_action(
            {
                "type": "execute_confirmed_action",
                "action": "save_network",
                "params": {"network_id": net_id, "name": cfg["name"]},
            }
        )
        return {
            "ok": True,
            "saved": True,
            "network_id": net_id,
            "name": saved.get("name", cfg["name"]),
            "total_parameters": calc.get("total_parameters"),
        }

    # ------------------- Confirmed Action Execution -------------------

    def confirm_proposal(
        self,
        proposal_id: str,
        workspace_id: str = "default",
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        proposal = self.store.get_proposal(proposal_id)
        if not proposal:
            raise ValueError(f"Proposal {proposal_id} not found.")
        if proposal["status"] != "pending":
            return {"proposal": proposal, "already_resolved": True}

        action = proposal["action"]
        params = proposal["params"] or {}
        ui_dispatch: Optional[Dict[str, Any]] = None
        result: Dict[str, Any]

        try:
            if action == "download_hf_dataset":
                repo_id = str(params.get("repo_id") or params.get("dataset") or params.get("id") or "").strip()
                if not repo_id:
                    raise ValueError("repo_id is required to download a Hugging Face dataset.")
                result = download_hf_dataset(
                    repo_id,
                    dataset_mgr=self.dataset_mgr,
                    config=params.get("config"),
                    split=params.get("split"),
                    max_rows=int(params.get("max_rows") or 2000),
                    name=params.get("name"),
                    workspace_id=workspace_id,
                    on_progress=on_progress,
                )
                ui_dispatch = {
                    "type": "execute_confirmed_action",
                    "action": "dataset_updated",
                    "params": {
                        "dataset_id": result.get("dataset_id"),
                        "name": result.get("name"),
                        "operation": "download",
                        "navigate": True,
                    },
                }
            elif action == "clean_dataset":
                ds_id = str(params.get("dataset_id") or params.get("id") or "").strip()
                if not ds_id:
                    raise ValueError("dataset_id is required to clean a dataset.")
                clean_res = run_dataset_clean(
                    ds_id,
                    quality=bool(params.get("quality", True)),
                    language=bool(params.get("language", True)),
                    deduplicate=bool(params.get("deduplicate", True)),
                    mask_pii=bool(params.get("mask_pii", True)),
                    jaccard_threshold=float(params.get("jaccard_threshold", 0.80)),
                    lid_threshold=float(params.get("lid_threshold", 0.80)),
                    max_samples=int(params.get("max_samples", 0) or 0),
                    workspace_id=workspace_id,
                    progress_cb=on_progress,
                )
                if clean_res.get("error"):
                    raise RuntimeError(str(clean_res["error"]))
                clean_path = clean_res.get("clean_file_path")
                registered_id = clean_res.get("clean_dataset_id")
                if clean_path:
                    from pathlib import Path

                    reg = self.dataset_mgr.register_uploaded_file(
                        Path(clean_path),
                        name=f"{ds_id} (clean)",
                        workspace_id=workspace_id,
                    )
                    if reg.get("success") and reg.get("dataset_id"):
                        registered_id = reg["dataset_id"]
                        try:
                            p_clean = Path(clean_path)
                            p_reg = Path(str(reg.get("file_path") or ""))
                            if p_clean.is_file() and p_clean.resolve() != p_reg.resolve():
                                p_clean.unlink(missing_ok=True)
                        except OSError:
                            pass
                result = {
                    "cleaned": True,
                    "source_dataset_id": ds_id,
                    "dataset_id": registered_id,
                    "records_in": clean_res.get("records_in"),
                    "records_out": clean_res.get("records_out"),
                    "retention_pct": clean_res.get("retention_pct"),
                    "duplicates_removed": clean_res.get("duplicates_removed"),
                }
                ui_dispatch = {
                    "type": "execute_confirmed_action",
                    "action": "dataset_updated",
                    "params": {
                        "dataset_id": registered_id,
                        "operation": "clean",
                        "navigate": True,
                    },
                }
            elif action == "tokenize_dataset":
                ds_id = str(params.get("dataset_id") or params.get("id") or "").strip()
                if not ds_id:
                    raise ValueError("dataset_id is required to tokenize a dataset.")
                tok_res = run_dataset_tokenize(ds_id, workspace_id=workspace_id, progress_cb=on_progress)
                if tok_res.get("error"):
                    raise RuntimeError(str(tok_res["error"]))
                result = {
                    "tokenized": True,
                    "dataset_id": ds_id,
                    "token_count": tok_res.get("token_count"),
                    "train_tokens": tok_res.get("train_tokens"),
                    "val_tokens": tok_res.get("val_tokens"),
                    "cached": tok_res.get("cached", False),
                }
                ui_dispatch = {
                    "type": "execute_confirmed_action",
                    "action": "dataset_updated",
                    "params": {
                        "dataset_id": ds_id,
                        "operation": "tokenize",
                        "navigate": True,
                    },
                }
            elif action == "delete_dataset":
                ds_id = str(params.get("dataset_id") or params.get("id") or "").strip()
                if not ds_id:
                    raise ValueError("dataset_id is required to delete a dataset.")
                deleted = self.dataset_mgr.delete_dataset(ds_id)
                result = {"deleted": bool(deleted), "dataset_id": ds_id}
            elif action == "delete_run":
                run_id = str(params.get("run_id") or params.get("id") or "").strip()
                if not run_id:
                    raise ValueError("run_id is required to delete a run.")
                with self.db._lock, self.db._get_connection() as conn:
                    cur = conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
                    deleted = cur.rowcount > 0
                result = {"deleted": bool(deleted), "run_id": run_id}
            elif action == "delete_model":
                net_id = str(params.get("network_id") or params.get("model_id") or params.get("id") or "").strip()
                if not net_id:
                    raise ValueError("network_id/model_id is required.")
                deleted = self.network_reg.delete_network(net_id)
                result = {"deleted": bool(deleted), "network_id": net_id}
            elif action == "save_network":
                cfg = _normalize_arch_config(params)
                net_id = _slugify_network_id(str(params.get("id") or cfg.get("name") or "custom_llm"))
                cfg["id"] = net_id
                saved = self.network_reg.save_network(net_id, cfg)
                calc = ParameterCalculator.calculate(cfg)
                result = {
                    "saved": True,
                    "network_id": net_id,
                    "name": saved.get("name", cfg["name"]),
                    "total_parameters": calc.get("total_parameters"),
                }
                ui_dispatch = {"type": "execute_confirmed_action", "action": "save_network", "params": {"network_id": net_id, "name": cfg["name"]}}
            elif action in ("start_training", "stop_training", "queue_pipeline"):
                # Dispatch through the frontend's native transport (Tauri Rust or aiohttp) so
                # WorkerSupervisor runs identically in desktop & web modes.
                ui_dispatch = {"type": "execute_confirmed_action", "action": action, "params": params}
                result = {"dispatched_to_client": True, "action": action, "params": params}
            else:
                raise ValueError(f"Unsupported confirmed action: {action}")

            resolved = self.store.resolve_proposal(proposal_id, "confirmed", result)
            return {"proposal": resolved, "result": result, "ui_action": ui_dispatch}
        except Exception as exc:
            resolved = self.store.resolve_proposal(proposal_id, "failed", {"error": str(exc)})
            return {"proposal": resolved, "error": str(exc), "ui_action": None}

    def reject_proposal(self, proposal_id: str) -> Dict[str, Any]:
        proposal = self.store.get_proposal(proposal_id)
        if not proposal:
            raise ValueError(f"Proposal {proposal_id} not found.")
        if proposal["status"] != "pending":
            return {"proposal": proposal, "already_resolved": True}
        resolved = self.store.resolve_proposal(proposal_id, "rejected", {"cancelled_by_user": True})
        return {"proposal": resolved}

    # ------------------- Read / Safe Helpers -------------------

    def _inspect_workspace(
        self,
        args: Dict[str, Any],
        *,
        workspace_id: str,
        page_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        target = str(args.get("target") or "overview")
        item_id = str(args.get("id") or "").strip() or None

        if target == "academy_state":
            return {"academy_state": page_context.get("academy") or page_context}

        if target == "hardware":
            hw = self._read_hardware_dict()
            vram_gb = self._detect_vram_gb(hw)
            return {
                "hardware": hw,
                "training_capacity_estimates": _compute_training_capacity(vram_gb),
            }

        if target == "runs":
            runs = self.db.list_runs(limit=15, workspace_id=workspace_id)
            return {
                "runs": [
                    {
                        "id": r.get("id"),
                        "name": r.get("name"),
                        "status": r.get("status"),
                        "phase": r.get("current_phase"),
                        "dataset": r.get("dataset_source"),
                        "steps": r.get("total_steps"),
                        "final_loss": r.get("final_loss"),
                        "best_val_loss": r.get("best_val_loss"),
                        "error": r.get("error_message"),
                    }
                    for r in runs
                ]
            }

        if target == "run_detail":
            run = self._resolve_run(item_id, workspace_id)
            if not run:
                return {"error": "No matching training run found."}
            metrics = self.db.get_metrics_history(run["id"], limit=40)
            return {
                "run": {
                    "id": run.get("id"),
                    "name": run.get("name"),
                    "status": run.get("status"),
                    "phase": run.get("current_phase"),
                    "dataset": run.get("dataset_source"),
                    "steps": run.get("total_steps"),
                    "tokens": run.get("total_tokens"),
                    "final_loss": run.get("final_loss"),
                    "best_val_loss": run.get("best_val_loss"),
                    "error": run.get("error_message"),
                    "config": _parse_cfg(run.get("config_json")),
                },
                "recent_metrics": metrics[-12:],
            }

        if target == "datasets":
            datasets = self.dataset_mgr.list_all_datasets(workspace_id=workspace_id)
            return {
                "datasets": [
                    {
                        "id": d.get("id"),
                        "name": d.get("name"),
                        "format": d.get("format"),
                        "status": d.get("status"),
                        "size_bytes": d.get("size_bytes"),
                        "token_count": d.get("token_count"),
                    }
                    for d in datasets[:20]
                ]
            }

        if target == "dataset_stats":
            ds_id = item_id
            if not ds_id:
                all_ds = self.dataset_mgr.list_all_datasets(workspace_id=workspace_id)
                ds_id = all_ds[0]["id"] if all_ds else None
            if not ds_id:
                return {"error": "No datasets found in workspace."}
            details = self.dataset_mgr.get_dataset_details(ds_id, workspace_id=workspace_id)
            return {"dataset": details or {"error": f"Dataset {ds_id} not found."}}

        if target == "dataset_audit":
            ds_id = item_id
            if not ds_id:
                all_ds = self.dataset_mgr.list_all_datasets(workspace_id=workspace_id)
                ds_id = all_ds[0]["id"] if all_ds else None
            if not ds_id:
                return {"error": "No datasets found in workspace."}
            return run_dataset_audit(ds_id, max_samples=2000, workspace_id=workspace_id)

        if target in ("networks", "models"):
            nets = self.network_reg.list_networks(workspace_id=workspace_id)
            return {
                "networks": [
                    {
                        "id": n.get("id"),
                        "name": n.get("name"),
                        "family": n.get("family"),
                        "params": n.get("estimated_params"),
                        "layers": n.get("num_layers"),
                        "d_model": n.get("d_model"),
                    }
                    for n in nets[:20]
                ]
            }

        if target == "components":
            from ..networks.component_catalog import list_components

            comps = list_components()
            by_cat: Dict[str, List[str]] = {}
            for c in comps:
                by_cat.setdefault(str(c.get("category") or "other"), []).append(str(c.get("id")))
            return {
                "total_components": len(comps),
                "by_category": by_cat,
                "supported_architecture_styles": {
                    "hybrid_ssm": "3:1 Gated SSM (ssm_block) + GQA Transformer (llama_block) + SwiGLU + RoPE + QK-Norm — Qwen3.5/Jamba-inspired hybrid",
                    "moe": "GQA + Sparse Mixture-of-Experts (moe_block) + RoPE + QK-Norm + RMSNorm",
                    "transformer_pp": "Transformer++ with RoPE, GQA, QK-Norm, SwiGLU, Causal Depthwise LocalConv (k=4), RMSNorm, and Residual Scaling",
                    "sliding_window": "Sliding-Window Attention + GQA + SwiGLU + RoPE + QK-Norm (Mistral/Gemma-style)",
                    "llama": "Strict Llama-compatible GQA + RoPE + SwiGLU + RMSNorm (direct llama.cpp GGUF export)",
                },
            }

        if target == "checkpoints":
            try:
                ckpts = self.db.list_checkpoints(limit=20, workspace_id=workspace_id)
            except Exception:
                ckpts = []
            return {"checkpoints": ckpts[:20]}

        if target == "alerts":
            alerts = self.db.get_alerts(limit=15)
            return {"alerts": alerts}

        # overview
        runs = self.db.list_runs(limit=5, workspace_id=workspace_id)
        datasets = self.dataset_mgr.list_all_datasets(workspace_id=workspace_id)
        nets = self.network_reg.list_networks(workspace_id=workspace_id)
        return {
            "workspace_id": workspace_id,
            "page_context": page_context,
            "run_count": len(runs),
            "latest_runs": [{"id": r["id"], "name": r["name"], "status": r["status"], "loss": r.get("final_loss")} for r in runs[:5]],
            "dataset_count": len(datasets),
            "network_count": len(nets),
        }

    def _diagnose_training(
        self,
        args: Dict[str, Any],
        *,
        workspace_id: str,
        page_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        run_id = str(args.get("run_id") or "").strip() or None
        run = self._resolve_run(run_id, workspace_id)
        cfg = _parse_cfg(run.get("config_json")) if run else (page_context.get("training_form") or {})
        metrics = self.db.get_metrics_history(run["id"], limit=200) if run else []

        dataset_meta = None
        ds_source = (run or {}).get("dataset_source") or cfg.get("dataset_id")
        if ds_source:
            dataset_meta = self.dataset_mgr.get_dataset_details(str(ds_source), workspace_id=workspace_id)

        hw = self._read_hardware_dict()

        analysis = analyze_playbook(
            config=cfg,
            dataset=dataset_meta,
            run=run,
            metrics=metrics,
            hardware=hw,
        )
        top_recs = [
            {
                "id": c.get("id"),
                "severity": c.get("severity"),
                "confidence": c.get("confidence"),
                "title": c.get("title"),
                "summary": c.get("summary"),
                "action": c.get("recommended_action"),
            }
            for c in (analysis.get("recommendations") or [])[:8]
        ]
        return {
            "run_id": run["id"] if run else None,
            "scope": analysis.get("scope"),
            "headline": analysis.get("headline"),
            "counts": analysis.get("counts"),
            "metrics_summary": analysis.get("metrics"),
            "recommendations": top_recs,
        }

    def _save_lesson(self, args: Dict[str, Any], *, workspace_id: str) -> Dict[str, Any]:
        from ..playbook.knowledge import CATEGORIES as PLAYBOOK_CATEGORIES

        title = str(args.get("title") or "").strip()
        summary = str(args.get("summary") or "").strip()
        if not title or not summary:
            return {"ok": False, "error": "Both title and summary are required."}
        raw_cat = str(args.get("category") or "").strip()
        category = raw_cat if raw_cat in PLAYBOOK_CATEGORIES else _match_category(raw_cat, PLAYBOOK_CATEGORIES)
        payload = {
            "title": title[:160],
            "description": summary,
            "category": category,
            "status": "published",
            "outcome": "unknown",
            "source_kind": "manual",
            "source_run_id": str(args.get("run_id") or "").strip() or None,
            "tags": ["agent"],
        }
        created = self.lesson_mgr.create(payload, workspace_id=workspace_id)
        try:
            self.kb.rebuild_index(workspace_id=workspace_id)
        except Exception:
            pass
        return {"ok": True, "lesson_id": created.get("id"), "title": created.get("title"), "category": category}

    def _read_hardware_dict(self) -> Dict[str, Any]:
        try:
            tel = self.hw_monitor.read_telemetry()
            return tel.to_dict() if hasattr(tel, "to_dict") else dict(tel)
        except Exception as exc:
            return {"error": str(exc)}

    def _detect_vram_gb(self, hw: Optional[Dict[str, Any]] = None) -> float:
        info = hw if isinstance(hw, dict) else self._read_hardware_dict()
        vram_mb = float(info.get("total_vram_mb") or info.get("vram_total_mb") or 0.0)
        return round(vram_mb / 1024.0, 2) if vram_mb > 0 else 6.0

    def _resolve_run(self, run_id: Optional[str], workspace_id: str) -> Optional[Dict[str, Any]]:
        if run_id:
            found = self.db.get_run(run_id)
            if found:
                return found
        runs = self.db.list_runs(limit=1, workspace_id=workspace_id)
        return runs[0] if runs else None


def _match_category(raw: str, valid: List[str]) -> str:
    low = raw.lower()
    if any(k in low for k in ("vram", "gpu", "oom", "memory", "hardware")):
        return "GPU & Memory Optimization"
    if any(k in low for k in ("data", "duplicate", "clean", "corpus")):
        return "Dataset & Data Quality"
    if any(k in low for k in ("lr", "learning", "optim", "adam", "sched")):
        return "Learning Rate & Optimization"
    if any(k in low for k in ("grad", "nan", "spike", "clip")):
        return "Gradient Stability"
    if any(k in low for k in ("overfit", "underfit", "loss")):
        return "Overfitting & Underfitting"
    if any(k in low for k in ("arch", "model", "layer", "attn", "gqa", "mlp")):
        return "Model Architecture"
    if any(k in low for k in ("token", "vocab", "bpe")):
        return "Tokenization"
    if any(k in low for k in ("eval", "val", "bench")):
        return "Evaluation & Validation"
    return "Training Configuration" if "Training Configuration" in valid else "Other"


def _slugify_network_id(raw: str) -> str:
    import re

    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip().lower()).strip("_")
    return slug[:48] or "custom_llm"


def _normalize_arch_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    # Unwrap nested {"name": "...", "config": {...}} if the model nested dimensions under "config".
    if isinstance(raw.get("config"), dict):
        merged = dict(raw["config"])
        for k, v in raw.items():
            if k != "config" and v is not None:
                merged[k] = v
        raw = merged
    d_model = max(64, min(4096, int(raw.get("d_model") or raw.get("hidden_size") or 512)))
    n_layers = max(1, min(64, int(raw.get("n_layers") or raw.get("num_layers") or raw.get("layers") or 12)))
    n_q = max(1, min(64, int(raw.get("n_q") or raw.get("n_heads") or raw.get("heads") or 8)))
    # Ensure d_model is divisible by n_q
    if d_model % n_q != 0:
        d_model = max(n_q * 16, (d_model // n_q) * n_q)
    n_kv = max(1, min(n_q, int(raw.get("n_kv") or raw.get("n_kv_heads") or max(1, n_q // 4))))
    while n_q % n_kv != 0 and n_kv > 1:
        n_kv -= 1
    d_ff = max(128, min(16384, int(raw.get("d_ff") or raw.get("intermediate_size") or int(d_model * 2.5))))
    vocab_size = max(256, min(131072, int(raw.get("vocab_size") or 12288)))
    max_seq_len = max(128, min(8192, int(raw.get("max_seq_len") or raw.get("seq_len") or 2048)))
    style = str(raw.get("architecture_style") or raw.get("style") or "transformer_pp").strip().lower()
    if style not in ("transformer_pp", "hybrid_ssm", "moe", "sliding_window", "llama"):
        style = "transformer_pp"

    is_llama = style == "llama"
    norm_type = str(raw.get("norm_type") or "rmsnorm").strip().lower()
    activation = str(raw.get("activation") or "swiglu").strip().lower()
    pos_encoding = str(raw.get("pos_encoding") or "rope").strip().lower()
    qk_norm = bool(raw.get("qk_norm", not is_llama))
    use_local_conv = bool(raw.get("use_local_conv", style == "transformer_pp"))
    conv_kernel_size = int(raw.get("conv_kernel_size") or (4 if use_local_conv else 1))
    residual_scale = bool(raw.get("residual_scale", not is_llama))
    pre_norm = bool(raw.get("pre_norm", True))
    tied = bool(raw.get("tie_word_embeddings", raw.get("tied_embeddings", True)))

    name = str(raw.get("name") or f"Custom LLM ({n_layers}L-{d_model}d)").strip()[:80]
    cfg: Dict[str, Any] = {
        "name": name,
        "task_type": str(raw.get("task_type") or "causal_lm"),
        "architecture_family": "hybrid" if style == "hybrid_ssm" else "decoder_only",
        "architecture_type": str(raw.get("architecture_type") or "transformer_decoder"),
        "architecture_style": style,
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_q": n_q,
        "n_kv": n_kv,
        "d_h": d_model // n_q,
        "d_ff": d_ff,
        "max_seq_len": max_seq_len,
        "norm_type": norm_type,
        "activation": activation,
        "pos_encoding": pos_encoding,
        "qk_norm": qk_norm,
        "use_local_conv": use_local_conv,
        "conv_kernel_size": conv_kernel_size,
        "residual_scale": residual_scale,
        "pre_norm": pre_norm,
        "tie_word_embeddings": tied,
        "tied_embeddings": tied,
    }
    if is_llama:
        cfg["architecture"] = "llama"

    # Build real catalog-backed layers_config + Studio canvas_stages for modern hybrid/MoE/SWA styles.
    if style == "hybrid_ssm":
        layers_cfg: List[Dict[str, Any]] = []
        for idx in range(n_layers):
            if (idx + 1) % 4 == 0 or idx == n_layers - 1:
                layers_cfg.append(
                    {
                        "type": "transformer",
                        "d_model": d_model,
                        "n_q": n_q,
                        "n_kv": n_kv,
                        "d_ff": d_ff,
                        "norm_type": norm_type,
                        "activation": activation,
                        "qk_norm": qk_norm,
                        "use_local_conv": False,
                        "residual_scale": residual_scale,
                    }
                )
            else:
                layers_cfg.append(
                    {
                        "type": "catalog",
                        "component_id": "ssm_block",
                        "d_model": d_model,
                        "component_config": {"d_model": d_model, "d_state": 64, "expand": 2},
                    }
                )
        cfg["layers_config"] = layers_cfg
        cfg["canvas_stages"] = [
            "token_embedding",
            "ssm_block",
            "llama_block",
            "rmsnorm",
            "lm_head",
        ]
    elif style == "moe":
        num_experts = max(2, min(16, int(raw.get("num_experts") or 4)))
        top_k = max(1, min(num_experts, int(raw.get("top_k") or 2)))
        layers_cfg = []
        for idx in range(n_layers):
            if idx % 2 == 1:
                layers_cfg.append(
                    {
                        "type": "catalog",
                        "component_id": "moe_block",
                        "d_model": d_model,
                        "component_config": {
                            "d_model": d_model,
                            "d_ff": d_ff,
                            "num_experts": num_experts,
                            "top_k": top_k,
                        },
                    }
                )
            else:
                layers_cfg.append(
                    {
                        "type": "transformer",
                        "d_model": d_model,
                        "n_q": n_q,
                        "n_kv": n_kv,
                        "d_ff": d_ff,
                        "norm_type": norm_type,
                        "activation": activation,
                        "qk_norm": qk_norm,
                        "use_local_conv": False,
                        "residual_scale": residual_scale,
                    }
                )
        cfg["layers_config"] = layers_cfg
        cfg["canvas_stages"] = [
            "token_embedding",
            "llama_block",
            "moe_block",
            "rmsnorm",
            "lm_head",
        ]
    elif style == "sliding_window":
        cfg["canvas_stages"] = [
            "token_embedding",
            "rmsnorm",
            "sliding_window_attention",
            "gated_ffn",
            "lm_head",
        ]
    elif style == "transformer_pp":
        cfg["canvas_stages"] = [
            "token_embedding",
            "rmsnorm",
            "causal_conv1d",
            "rotary_attention",
            "gated_ffn",
            "layer_scale",
            "lm_head",
        ]
    else:
        cfg["canvas_stages"] = [
            "token_embedding",
            "rmsnorm",
            "grouped_query_attention",
            "gated_ffn",
            "lm_head",
        ]
    return cfg


def _compute_training_capacity(vram_gb: float) -> Dict[str, Any]:
    """Deterministic training-size sweep using MemoryEstimator so the LLM never guesses parameter math."""
    candidates = [
        ("15M", {"d_model": 384, "n_layers": 6, "n_q": 6, "n_kv": 2, "d_ff": 1024, "vocab_size": 12288}),
        ("48M", {"d_model": 512, "n_layers": 16, "n_q": 8, "n_kv": 2, "d_ff": 1280, "vocab_size": 12288}),
        ("85M", {"d_model": 640, "n_layers": 16, "n_q": 10, "n_kv": 2, "d_ff": 1792, "vocab_size": 12288}),
        ("125M", {"d_model": 768, "n_layers": 16, "n_q": 12, "n_kv": 4, "d_ff": 2048, "vocab_size": 12288}),
        ("200M", {"d_model": 896, "n_layers": 20, "n_q": 14, "n_kv": 2, "d_ff": 2304, "vocab_size": 12288}),
    ]
    budget_mb = max(1024.0, (vram_gb * 1024.0) - 650.0)  # Leave ~650 MiB OS/CUDA overhead
    rows: List[Dict[str, Any]] = []
    max_std = "15M"
    max_ckpt = "15M"
    for label, cfg in candidates:
        full_cfg = _normalize_arch_config(cfg)
        calc = ParameterCalculator.calculate(full_cfg)
        m_std = MemoryEstimator.estimate(
            full_cfg, micro_batch_size=2, seq_len=512, dtype="bfloat16", optimizer="muon_adamw",
            gradient_checkpointing=False, hardware_total_vram_gb=vram_gb,
        )
        m_ck = MemoryEstimator.estimate(
            full_cfg, micro_batch_size=2, seq_len=512, dtype="bfloat16", optimizer="muon_adamw",
            gradient_checkpointing=True, hardware_total_vram_gb=vram_gb,
        )
        std_mb = round(float(m_std.get("total_training_vram_mb", 0.0)), 1)
        ck_mb = round(float(m_ck.get("total_training_vram_mb", 0.0)), 1)
        fits_std = std_mb <= budget_mb
        fits_ck = ck_mb <= budget_mb
        if fits_std:
            max_std = label
        if fits_ck:
            max_ckpt = label
        rows.append({
            "tier": label,
            "exact_params": calc.get("total_parameters"),
            "train_vram_mb_bf16_muon": std_mb,
            "fits_standard": fits_std,
            "train_vram_mb_grad_ckpt": ck_mb,
            "fits_grad_ckpt": fits_ck,
        })
    return {
        "detected_vram_gb": vram_gb,
        "usable_budget_mb": round(budget_mb, 1),
        "assumptions": "BF16 mixed precision, Muon+AdamW optimizer, micro_batch=2, seq_len=512 (use LoRA/QLoRA to fine-tune larger 1B-3B pretrained models)",
        "max_from_scratch_standard": max_std,
        "max_from_scratch_with_grad_checkpointing": max_ckpt,
        "tiers": rows,
    }


def _parse_cfg(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}
