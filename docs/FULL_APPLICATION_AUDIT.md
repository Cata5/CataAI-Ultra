# NeuralFoundry – Full Application Audit, Capability Assessment & Product Roadmap

**Audit Date:** 2026-12-09  
**Repository:** `d:\proiecte\CataAI Ultra`  
**Scope:** Complete end-to-end codebase audit across Python ML backend, `aiohttp` API/WebSocket server, Next.js 16 frontend, Tauri 2 Rust desktop shell, Python hardware-aware installer, SQLite persistence, CI/CD, and automated test suites.

---

## 1. Executive Summary

NeuralFoundry is a local-first LLM engineering workbench combining a custom PyTorch training & architecture engine, a dual-transport Next.js 16 frontend, a Tauri 2 Rust desktop shell, and a hardware-aware CUDA/CPU installer.

### Major Strengths
- **Real ML & Training Core:** Genuine PyTorch implementation of a 48.5M-parameter `CausalLM` (`src/model/architecture.py`), `Muon` + `AdamW` hybrid optimizer (`src/training/optimizer.py`), `ChunkedCrossEntropyLoss` (`src/training/loss.py`), `GenericModularNetwork` (`src/networks/factory.py`) with 1,774 lines of validated catalog components (`src/networks/component_catalog.py`), and a dedicated FP16/SDPA/KV-cache GPT-2 Small runtime for Academy (`src/academy/gpt2/`).
- **Strong Security & Data Integrity Fundamentals:** Strict `torch.load(..., weights_only=True)` across `src/`, SHA-256 checkpoint sidecars, atomic `.tmp` + `os.replace` writes, SQLite WAL + schema migrations with online backups (`src/db/migrations.py`), AES-256-GCM + Windows DPAPI secret storage (`src/security/secrets.py`), ZipSlip/ZipBomb-hardened workspace archives (`src/workspace/archive.py`), and localhost-enforced CORS/WebSocket origin checks (`src/dashboard/server.py`).
- **Tauri Desktop Architecture:** The Rust desktop shell (`src-tauri/src/`) handles SQLite, `sysinfo`/`nvidia-smi` hardware telemetry, grid sweeps, and DPAPI secrets natively without keeping a heavy Python server resident, spawning Python lazily for training and data/playbook helpers.
- **High Test Pass Rate in Core Modules:** 1,370 Python unit/integration/E2E tests passed across `tests/unit/`, `tests/e2e/`, and 14 root test files, plus all 7 Rust tests and `tsc --noEmit` (0 errors).

### Major Weaknesses & Risks
- **Critical Training & Inference Bugs:** Preference/RL task adapters (`SimPO`, `ORPO`, `GRPO`, `DPO`) crash on masked `-100` labels in `torch.gather`; `eval/inference.py:stream_generate` has an unhandled `NameError` (`min_new_tokens`); `infer/serving.py:generate_stream` is a sync generator typed as `AsyncIterator` with an unused `asyncio.Lock`; `training_worker.py` has silent `NameError`s breaking all start/progress webhooks; and `CausalLM` / `GenericModularNetwork` lack KV-caching during text generation.
- **Desktop vs. Web Split-Brain (Especially Academy):** In Tauri desktop mode, `explainerApi.ts` targets `http://127.0.0.1:8000` (while `server.py` defaults to `8080` and Tauri never launches `server.py` at all), making Live Academy GPT-2 mode unreachable in the standalone desktop `.exe`. Additionally, `run_setup` in `commands.rs` does not pass `HF_HOME` to `installer`, caching GPT-2 in `~/.cache/huggingface` instead of `<data_dir>/cache/huggingface`.
- **Dead / Duplicated Subsystems & Monolithic UI:** Two parallel task adapter systems (`src/training/task_adapter.py` vs. unused `src/training/tasks/`), an unused 3,671-line legacy HTML dashboard (`src/dashboard/ui.py`), ~20 orphaned files in `frontend/src/features/academy/` (one of which causes the sole Vitest failure), unused `d3` / `d3-sankey` packages, and giant frontend components (`TrainingView.tsx` 2,092L, `NetworkStudioView.tsx` 1,993L, `ConfigInspector.tsx` 1,493L).

---

## 2. Application Architecture Map

### 2.1 Entry Points
| Mode | Entry Point | Description |
|---|---|---|
| **Web / Studio Backend** | `dashboard.py` -> `src/dashboard/server.py` (`127.0.0.1:8080`) | `aiohttp` REST + WebSocket server managing `WorkerManager`, `StudioDatabase`, `CheckpointManager`, `DatasetManager`, `Gpt2Runtime`, etc. |
| **Web / Studio Frontend** | `frontend/src/app/layout.tsx` (Next.js 16 App Router) | `dev` on `:3000` or static export (`frontend/out`) served by Tauri or `run_studio.{bat,sh}`. |
| **Desktop Shell** | `src-tauri/src/main.rs` -> `src-tauri/src/lib.rs` | Tauri 2 app serving `frontend/out`; manages SQLite, hardware telemetry, sweeps, secrets natively in Rust, spawning `src.worker.standalone_runner` and helper CLIs lazily. |
| **CLI Pilot** | `train.py --pilot` | Runs a 15-step synthetic bilingual pilot (non-pilot mode only prints config name and exits). |
| **Installer CLI** | `installer/__main__.py` (`detect`, `plan`, `torch`, `install`, `gpt2`, `verify`, `status`) | Stdlib-only hardware probe, CUDA wheel planner, venv + PyTorch + requirements + `openai-community/gpt2` installer. |

### 2.2 Backend Module Map (`src/`)
- **ML Core & Architectures:** `src/model/` (`CausalLM`, `RMSNorm`, `RotaryEmbedding`, `CausalDepthwiseConv1d`), `src/networks/` (`component_catalog.py`, `component_ops.py`, `components.py`, `factory.py`, `estimator.py`, `architecture_search.py`, `validator.py`, `registry.py`, `explainer.py`, `foundation_loader.py`, `custom_loader.py`, `templates.py`).
- **Training & Workers:** `src/training/` (`trainer.py`, `optimizer.py`, `scheduler.py`, `loss.py`, `peft.py`, `distributed.py`, `sweeps.py`, `task_adapter.py`, `tasks/` [unused]), `src/worker/` (`worker_manager.py`, `training_worker.py`, `standalone_runner.py`, `ddp_runner.py`, `dataset_ops.py`, `model_ops.py`, `protocol.py`, `state_machine.py`).
- **Inference & Evaluation:** `src/infer/` (`generate.py`, `serving.py`, `export.py`, `gguf_export.py`), `src/eval/` (`inference.py`, `benchmarks.py`, `runner.py`).
- **Academy Dedicated Runtime:** `src/academy/gpt2/` (`gpt2_config.py`, `gpt2_loader.py`, `gpt2_memory_manager.py`, `gpt2_inference.py`, `gpt2_instrumentation.py`, `gpt2_runtime.py`).
- **Data & Tokenization:** `src/data/` (`curation.py`, `custom_loader.py`, `dataset.py`, `dataset_cleaning.py`, `dataset_progress.py`, `document_io.py`, `mixer.py`, `quality_audit.py`, `sft_formatter.py`, `text_repair.py`), `src/datasets/` (`manager.py`, `validator.py`, `analyzer.py`), `src/tokenizer/` (`tokenizer.py`, `chat_template.py`, `train_tokenizer.py`).
- **Persistence, Knowledge & Infra:** `src/db/` (`database.py`, `migrations.py`, `migrations/001..006`), `src/checkpoints/` (`manager.py`, `charts.py`), `src/playbook/` (`engine.py`, `knowledge.py`, `cli.py`), `src/lessons/` (`manager.py`, `bridge.py`, `examples.json`), `src/pipeline/` (`manager.py`, `runner.py`, `scheduler_math.py`), `src/telemetry/` (`hardware.py`, `profiles.py`, `vram_guard.py`), `src/notifications/` (`webhook.py`), `src/plugins/` (`manager.py`, `manifest.py`), `src/security/` (`secrets.py`), `src/workspace/` (`manager.py`, `archive.py`), `src/utils/` (`paths.py`, `memory.py`).

### 2.3 Frontend Architecture (`frontend/src/`)
- **Shell:** `BootSplash` -> `AppErrorBoundary` -> `QueryProvider` -> `RuntimeSetupGate` -> `AppShell` (`I18nProvider`, `DatasetOperationsProvider`, `AlertsProvider`, `Sidebar`, `Topbar`, `StatusBar`).
- **Routes (14 nav links + `/projects` redirect):** `/`, `/models`, `/academy`, `/playbook`, `/studio`, `/datasets`, `/training`, `/evaluation`, `/runs`, `/checkpoints`, `/analytics`, `/hardware`, `/logs`, `/settings`.
- **Transport:** `src/services/api.ts` (dual Tauri `invoke` / HTTP `fetch`), `src/services/websocket.ts` (`wsService` + Tauri events `tauri://training-metrics`, `tauri://run-stopped`), `src/features/academy/explainer/explainerApi.ts` (HTTP-only `fetch`).

### 2.4 Persistence Architecture
- **Database:** Single SQLite DB at `data_dir() / "studio.db"` (WAL mode, `NORMAL` sync, foreign keys ON), 6 SQL migrations (`001`–`006`), scoped by `workspace_id`. (`cata_ai.db` in root is a 0-byte leftover.)
- **Filesystem:** Per-workspace folders under `workspaces/<id>/` (`checkpoints/`, `datasets/`, `models/`, `runs/`, `manifest.json`), network configs under `networks/`, encrypted secrets key in `.secrets.key`, DB backups in `backups/`.

---

## 3. Feature Inventory

| Feature | Status | Location (Backend / Frontend) | Verification & Notes |
|---|---|---|---|
| **CausalLM 48.5M Core** | **FULLY IMPLEMENTED** | `src/model/architecture.py` | Verified via `test_architecture.py`, `test_attention.py` |
| **Network Studio & Block Library** | **FULLY IMPLEMENTED** | `src/networks/{component_catalog,component_ops,factory,registry,validator,estimator}.py`, `frontend/src/features/network-studio/` | Verified via `test_component_catalog.py`, `test_network_studio.py`, `test_studio_canvas_api.py`, Vitest |
| **Architecture Search ("Find Best")** | **FULLY IMPLEMENTED** | `src/networks/architecture_search.py`, `NetworkStudioView.tsx` | Verified via `test_architecture_search.py` |
| **Pretraining & SFT Training** | **FULLY IMPLEMENTED** | `src/training/{trainer,optimizer,loss}.py`, `src/worker/training_worker.py`, `TrainingView.tsx` | Verified via `test_optimizer.py`, `test_e2e/` |
| **Muon + AdamW Dual Optimizer** | **FULLY IMPLEMENTED** | `src/training/optimizer.py` | Verified via `test_optimizer.py` |
| **Chunked Cross-Entropy Loss** | **FULLY IMPLEMENTED** | `src/training/loss.py` | Verified via `test_optimizer.py` |
| **Checkpoint Save / Resume / Prune** | **FULLY IMPLEMENTED** | `src/checkpoints/manager.py`, `RunsView.tsx` | Verified via `test_checkpoint_resume.py`, `test_resume_continuity.py` |
| **Hyperparameter Grid Sweeps** | **FULLY IMPLEMENTED** | `src/training/sweeps.py`, `src-tauri/src/sweeps.rs`, `SweepsPanel.tsx` | Verified via `test_sweeps.py` and Rust `sweeps::tests` |
| **Dataset Upload / Clean / Curate / Audit / Tokenize / SFT Format** | **FULLY IMPLEMENTED** | `src/data/*`, `src/datasets/*`, `src/worker/dataset_ops.py`, `DatasetsView.tsx` | Verified via `test_dataset_*.py`, `test_quality_audit*.py`, `test_sft_formatter.py` |
| **Academy GPT-2 Runtime & UI** | **PARTIALLY IMPLEMENTED** | `src/academy/gpt2/*`, `server.py`, `ExplainerWorkbench.tsx`, `explainerApi.ts` | **16/16 backend tests pass**; **25/25 Vitest pass**; **broken in Tauri desktop** (targets `:8000`, no Tauri IPC) + minor `MlpColumn.tsx` duplicate render |
| **Academy Architecture / Multi-Model Mode** | **BACKEND ONLY / DISABLED** | `src/networks/explainer.py`, `useExplainer.ts` | `architecture` mode hidden from `MODES` in `ExplainerWorkbench.tsx` |
| **Preference / RL Task Adapters (DPO, GRPO, ORPO, SimPO)** | **BROKEN** | `src/training/task_adapter.py:544-787` | Crashes on `-100` masked labels in `torch.gather` |
| **LoRA / PEFT Training** | **PARTIALLY IMPLEMENTED** | `src/training/peft.py`, `training_worker.py:760-770` | Injects LoRA, but never calls `save_lora_weights` or `merge_and_unload`; saves full `state_dict` |
| **FP16 Mixed Precision Training** | **PARTIALLY IMPLEMENTED** | `src/worker/training_worker.py:814` | Uses `autocast(float16)` **without `GradScaler`** |
| **Gradient Checkpointing** | **PLACEHOLDER (Estimator Only)** | `src/networks/estimator.py:461,514` | Modeled in VRAM estimator, not implemented in `CausalLM` or `GenericModularNetwork` |
| **KV-Cached Local Inference (`CausalLM`)** | **PLACEHOLDER (Docstring Only)** | `src/infer/{generate,serving}.py`, `src/eval/inference.py` | Recomputes full sequence every step ($O(S^2)$); GPT-2 runtime *does* have real KV cache |
| **Streaming Evaluation (`stream_generate`)** | **BROKEN** | `src/eval/inference.py:473` | `NameError: min_new_tokens` on stop token |
| **OpenAI-Compatible `/v1/chat/completions`** | **BROKEN (Streaming)** | `src/infer/serving.py:42-50`, `server.py` | `generate_stream` is sync generator typed as `AsyncIterator` |
| **GGUF Export (`F32`, `F16`, `Q8_0`)** | **FULLY IMPLEMENTED** | `src/infer/gguf_export.py`, `ModelsView.tsx` | Verified via `test_gguf_export.py`, `test_gguf_export_e2e.py` |
| **Ollama Modelfile Export** | **UNSUPPORTED / STUB** | `src/dashboard/server.py:2779-2789` | Endpoint explicitly returns `400` (`LocalConv` incompatible with stock `llama.cpp`) |
| **Training Playbook & Field Notes (Lessons)** | **FULLY IMPLEMENTED** | `src/playbook/*`, `src/lessons/*`, `frontend/src/features/playbook/` | Verified via `test_playbook_*.py`, `test_lessons_*.py`, Vitest |
| **Discord / Telegram Webhooks** | **BROKEN (Worker Live Events)** | `src/worker/training_worker.py:1148,1749-1750`, `src/notifications/webhook.py` | Settings test works; worker start/progress webhooks fail silently due to `NameError`s |
| **Multi-Stage Pipelines** | **BACKEND ONLY** | `src/pipeline/{manager,runner}.py`, `server.py` | `api.ts` has methods, zero UI callers |
| **Plugin System** | **PARTIALLY IMPLEMENTED (BACKEND ONLY)** | `src/plugins/{manager,manifest}.py`, `server.py` | Metadata/toggle only; never dynamically loads `entry_point` code; zero UI callers |
| **StageBatchScheduler & `train.py` CLI** | **BACKEND ONLY / INCOMPLETE** | `src/training/scheduler.py:200`, `train.py:195-200` | `StageBatchScheduler` never wired; `train.py` without `--pilot` exits without training |
| **Hardware-Aware Installer & `setup.exe`** | **FULLY IMPLEMENTED** | `installer/*`, `scripts/*`, `src-tauri/src/commands.rs` | Verified via `test_installer.py` and dry-run/gpt2 CLI; minor `HF_HOME` path mismatch |
| **Legacy Academy (`flow/`, `components/`) & Legacy HTML UI (`ui.py`)** | **REDUNDANT / DEAD CODE** | `src/dashboard/ui.py`, `frontend/src/features/academy/{flow,components}/` | Unreferenced in app; `flow/model.test.ts` fails in Vitest |

---

## 4. Integration Matrix & End-to-End Workflows

| Workflow | Status | Breakpoints / Friction |
|---|---|---|
| **1. Build & Train a Model** (Studio -> Registry -> Validator -> Worker -> Checkpoint -> Models) | **Connected** | Works end-to-end for `CausalLM` / `GenericModularNetwork`. Estimator ignores custom modules (`TypeError` in `estimator.py:379`). |
| **2. Import & Prepare Dataset** (Upload -> Audit -> Clean -> Curate -> SFT Format -> Tokenize -> Train) | **Connected** | Works for `.txt`, `.json`, `.jsonl`, `.csv`, `.parquet`, `.arrow`. HTTP `handle_tokenize_dataset` blocks `asyncio` loop; `_load_pretrain_text` reads Parquet as text before pyarrow (`custom_loader.py:324`). |
| **3. Train & Resume** (Config -> Start -> GPU Lock -> Checkpoint -> Stop/Crash -> Resume) | **Mostly Connected** | Resume works cleanly. **Gap:** if Python worker crashes mid-run in Tauri without emitting `RUN_FAILED`, `worker.rs:751` leaves SQLite row `RUNNING` until next restart. `training_worker.py:655` can leave `state_machine` stuck in `STARTING`. |
| **4. Load & Run a Model** (Registry -> Checkpoint -> Inference -> Stream/Export) | **Partially Broken** | Batch-1 non-streaming `generate` & GGUF export work. `eval/inference.py:stream_generate` hits `NameError` on stop token; `serving.py:generate_stream` has sync/async mismatch; no KV cache on custom models. |
| **5. Monitor & Diagnose** (Worker -> WS/Tauri -> Charts -> Playbook -> Lessons) | **Connected** | Real metrics flow through WS/Tauri to `OverviewView` and `Playbook`. Live worker webhooks silently fail (`NameError`). |
| **6. Academy (GPT-2)** (Prompt -> Tokenizer -> GPT-2 -> Instrumentation -> Sankey/Attention -> Logits) | **Connected (Web) / Broken (Tauri)** | Works when `server.py` is running on web `:8080`, **broken in Tauri desktop** (`explainerApi.ts:17` calls `:8000` with no backend running). |

---

## 5. Critical Bugs

1. **Preference/RL Loss Crash on `-100` Labels (`src/training/task_adapter.py:544-545, 628-629, 708, 786-787` and `src/training/tasks/{dpo,grpo,orpo,simpo}.py`):** `torch.gather(log_probs, 2, labels.unsqueeze(2))` passes raw `labels` containing `-100` (`ignore_index`), causing `IndexError` / CUDA device-side assert whenever prompt tokens are masked.
2. **Academy Live Mode Unreachable in Tauri Desktop (`frontend/src/features/academy/explainer/explainerApi.ts:17, 23`):** Targets `http://127.0.0.1:8000`, which Tauri never starts (`server.py` defaults to `8080` and is not spawned by Tauri), and has no Tauri `invoke` commands.
3. **`NameError` in Streaming Evaluation (`src/eval/inference.py:473`):** `stream_generate` checks `len(generated_token_ids) >= min_new_tokens`, but `min_new_tokens` is not a parameter of `stream_generate`.
4. **Sync/Async Mismatch in OpenAI Serving (`src/infer/serving.py:34, 42-50`):** `generate_stream` is a synchronous generator annotated as `AsyncIterator[str]` and never acquires `self._lock`.
5. **Silent `NameError`s Breaking Training Webhooks (`src/worker/training_worker.py:1148, 1749-1750`):** References undefined `effective_batch`, `muon_lr`, and `adamw_lr`, silently swallowed by `except Exception`.
6. **Stuck `RunStateMachine` on Early Validation Error (`src/worker/training_worker.py:655-658`):** `ValueError` raised before the `try...except` leaves run stuck in `STARTING` without `RUN_FAILED`.
7. **Tauri Mid-Run Crash Leaves DB `RUNNING` (`src-tauri/src/worker.rs:751-761`):** Unexpected Python worker exit resets UI `WorkerStatus` to `IDLE` but does not mark the SQLite `runs` row `FAILED` until next app restart.
8. **Dataset Deletion Glob Injection (`src/dashboard/server.py:1971-1985`):** `uploads_dir.glob(f"*{dataset_id}*")` does not escape glob metacharacters (`*`, `?`, `[`).
9. **`CustomModuleRegistry.get_module` Called as Staticmethod (`src/networks/estimator.py:379`):** Raises `TypeError` (silently returning `0` custom params).
10. **Setup `HF_HOME` Cache Mismatch (`src-tauri/src/commands.rs:3081-3105` vs `worker.rs:541-558`):** `run_setup` downloads GPT-2 to `~/.cache/huggingface`, while `WorkerSupervisor` redirects `HF_HOME` to `<data_dir>/cache/huggingface`.
11. **Vitest Failure in Dead Academy Code (`frontend/src/features/academy/flow/model.test.ts:96`):** Fails expecting last connector ID `"logits"` instead of `"mlp-down"`.

---

## 6. Incomplete Features

- **FP16 Mixed Precision (`training_worker.py:814`):** Missing `torch.amp.GradScaler` when `dtype=torch.float16`.
- **Gradient Checkpointing:** Modeled in `MemoryEstimator` (`estimator.py:461,514`), absent from model forward passes.
- **LoRA / PEFT Persistence (`src/training/peft.py`):** No adapter-only save or `merge_and_unload` hook in `TrainingWorkerProcess`.
- **KV Cache for Custom Models (`CausalLM` / `GenericModularNetwork`):** Missing `past_key_values` support in `src/model/architecture.py` and `src/networks/factory.py`.
- **Plugin Runtime Loading (`src/plugins/manager.py`):** Reads `plugin.json` metadata only; never imports or registers `entry_point`.
- **Multi-Stage Pipelines (`src/pipeline/`):** Backend API exists; zero frontend integration.
- **Automated DB Restore:** Pre-migration backups exist (`src/db/migrations.py`), no UI/API restore flow.
- **`MlpColumn.tsx` Duplicate Visualization (`MlpColumn.tsx:49-63`):** Renders `mlp.expanded` twice consecutively for non-gated MLPs (including GPT-2).
- **Navigation Completeness:** `Topbar.tsx` `TITLES` lacks `/playbook`; `CommandPalette.tsx` lacks `/academy`, `/playbook`, `/logs`.
- **`cancel_setup` Process Tree Cleanup (`commands.rs:3174-3179`):** Uses `child.kill()` instead of `kill_process_tree`.

---

## 7. Technical Debt

- **Duplicate Task Adapter Systems:** `src/training/tasks/` (745 lines, 11 files) duplicates `src/training/task_adapter.py` (743 lines) and is completely unused by `Trainer` and `TrainingWorkerProcess`.
- **Legacy Dead UIs:** `src/dashboard/ui.py` (3,671 lines) and ~20 orphaned files in `frontend/src/features/academy/{components,flow}/` + root helpers, plus unused `d3` / `d3-sankey` npm dependencies.
- **Oversized Monoliths:** `src/dashboard/server.py` (3,189L), `src/worker/training_worker.py` (1,890L), `src/networks/component_catalog.py` (1,774L), `src/lessons/manager.py` (1,484L), `src/playbook/engine.py` (1,371L), `frontend/src/features/training/TrainingView.tsx` (2,092L), `NetworkStudioView.tsx` (1,993L), `ConfigInspector.tsx` (1,493L), `api.ts` (1,445L).
- **Version & Python Floor Drift:** Root `package.json` (`2.0.0`), `installer/__init__.py` (`1.0.0`), Tauri/Frontend (`0.1.5`); Tauri requires Python `3.11+` while `bootstrap.ps1`/`setup.sh` accept `3.10+`.
- **Dev Script Footguns:** `run_desktop.bat:64` copies a debug `cargo build` binary into `src-tauri\target\release\llm-maker.exe`; `server.py:3004` sets `client_max_size=4GiB` without enforcing the commented 500 MB upload cap; `tauri.conf.json:25` sets `"csp": null`.
- **Event-Loop Blocking & Synchronous Text Reads:** `server.py:1143` blocks the `asyncio` loop during tokenization; `custom_loader.py:324` reads entire files (even `.parquet`) into a Python string before checking suffix.

---

## 8. Performance Findings

### 8.1 Actual Measured Numbers (RTX 3060 Laptop GPU 6 GB VRAM, `torch 2.11.0+cu128`, `safetensors 0.8.0`)
- **Academy GPT-2 Small (FP16, `sdpa`):**
  - Model load: **1,033.11 ms**
  - VRAM: `0.0 MB` -> **243.48 MB** allocated (`256.0 MB` reserved) -> **254.61 MB** peak -> **9.12 MB** allocated (`22.0 MB` reserved) after unload
  - Fast forward latency (short prompt): **19.48 ms**
  - Educational viz forward latency: **107.11 ms**
  - 24-token KV-cache generation: **122.62 ms** TTFT, **48.57 tok/s**, **1.0898 MB** KV cache
- **Test Suite Timings:** `tests/unit` 2m17s; 12 root integration suites 2m2s; `tests/e2e` 28s; `vitest` 65.91s (`jsdom` recreated 29 times = 70% overhead).

### 8.2 Key Optimization Opportunities (6–8 GB VRAM Target)
1. **Add KV Cache (`past_key_values`) to `CausalLM` & `GenericModularNetwork`:** Eliminates quadratic $O(S^2)$ prompt recomputation per generated token in Evaluation/Serving.
2. **Implement True Activation / Gradient Checkpointing:** Unlocks larger batch sizes and longer contexts on 6 GB VRAM (currently estimated in UI but not executed).
3. **Offload Blocking CPU/Disk Ops in `server.py`:** Move `handle_tokenize_dataset` and dataset cleaning/curation into `asyncio.to_thread` / `run_in_executor`.
4. **Stream Parquet Without Full Text Read:** Fix `custom_loader.py:324` to dispatch `.parquet` directly to `pyarrow.parquet.read_table`.
5. **Vitest `vmThreads` / Shared Environment:** Reduce 65.9s frontend test wall time by avoiding 29× `jsdom` tear-up.

---

## 9. Missing Capabilities (Grounded in Current Architecture)

Each proposal connects directly to existing modules and is evaluated for 6 GB VRAM feasibility:

1. **Tauri-Native Academy GPT-2 Bridge (IPC / Sidecar):**
   - *What/Why:* Enables Live GPT-2 Academy inside the standalone desktop `.exe` without manually launching `server.py`.
   - *Connects to:* `src-tauri/src/commands.rs`, `src/academy/gpt2/gpt2_runtime.py`, `explainerApi.ts`.
   - *6 GB VRAM:* Yes (~255 MB FP16, auto-unloads on training). Complexity: **Medium**.
2. **KV Cache (`past_key_values`) for `CausalLM` & `GenericModularNetwork`:**
   - *What/Why:* Real incremental decoding for `/api/evaluation/{generate,stream}` and `/v1/chat/completions`.
   - *Connects to:* `src/model/architecture.py`, `src/networks/factory.py`, `src/eval/inference.py`, `src/infer/serving.py`.
   - *6 GB VRAM:* Yes (minimal KV footprint for <= 50M–500M models). Complexity: **Medium**.
3. **Real Activation / Gradient Checkpointing:**
   - *What/Why:* Matches `MemoryEstimator` predictions and prevents OOM on 6 GB laptops during long-context runs.
   - *Connects to:* `src/model/architecture.py`, `src/networks/factory.py`, `src/worker/training_worker.py` (`torch.utils.checkpoint.checkpoint`).
   - *6 GB VRAM:* High value specifically for 6 GB VRAM. Complexity: **Low–Medium**.
4. **Adapter-Only LoRA Checkpointing & Merge Workflow:**
   - *What/Why:* Completes `src/training/peft.py` so fine-tuning saves tiny adapter weights and merges on export.
   - *Connects to:* `src/training/peft.py`, `src/checkpoints/manager.py`, `src/worker/training_worker.py`.
   - *6 GB VRAM:* Yes (dramatically reduces optimizer state VRAM). Complexity: **Medium**.
5. **Frontend Pipeline Builder / Multi-Stage UI:**
   - *What/Why:* Exposes existing `src/pipeline/{manager,runner}.py` (Pretrain -> Midtrain -> SFT -> SimPO) in `/training`.
   - *Connects to:* `src/pipeline/`, `api.ts`, `TrainingView.tsx`.
   - *6 GB VRAM:* Yes (runs phases sequentially). Complexity: **Medium**.
6. **Perplexity & Standard Benchmark Harness (HellaSwag/MMLU-lite/Token-Accuracy):**
   - *What/Why:* Supplements keyword-match evals (`src/eval/benchmarks.py`) with quantitative validation perplexity & loss curves across checkpoints.
   - *Connects to:* `src/eval/benchmarks.py`, `src/eval/inference.py`, `EvaluationView.tsx`.
   - *6 GB VRAM:* Yes. Complexity: **Low–Medium**.

*(Avoided bloat: distributed multi-node Ray/DeepSpeed, multi-user auth/RBAC, or speculative decoding — unnecessary for single-user 6–8 GB local hardware.)*

---

## 10. Simplification Opportunities

1. **Delete Dead Code:** Remove `src/training/tasks/`, `src/dashboard/ui.py`, orphaned `frontend/src/features/academy/{components,flow}/` + root helpers, unused `d3` / `d3-sankey` packages, and 0-byte `cata_ai.db`.
2. **Split Monoliths:** Extract `server.py` route groups into `aiohttp` sub-routers (`routes_datasets.py`, `routes_runs.py`, `routes_networks.py`, `routes_academy.py`); decompose `TrainingView.tsx` and `NetworkStudioView.tsx` into focused sub-hooks/panels.
3. **Deduplicate Aliased Routes:** Standardize REST paths in `server.py` (e.g., `/api/runs/{id}/lr`, `/api/datasets/{id}/{op}`) and deprecate legacy `/api/state`, `/api/action`, `/api/config` aliases.
4. **Hide Advanced Knobs Behind Progressive Disclosure:** Move niche optimizer/scheduler/packing flags in `TrainingView.tsx` under an "Advanced" drawer matching Academy's 3-level model.

---

## 11. Prioritized Roadmap

- **P0 – Critical Correctness & Reliability**
  1. Fix `-100` label masking in `SimPO`, `ORPO`, `GRPO`, `DPO` (`src/training/task_adapter.py`).
  2. Fix `NameError` in `src/eval/inference.py:473` (`min_new_tokens`) and sync/async mismatch in `src/infer/serving.py:42-50`.
  3. Fix undefined webhook variables (`effective_batch`, `muon_lr`, `adamw_lr`) and early `ValueError` state-machine leak in `src/worker/training_worker.py`.
  4. Mark SQLite runs `FAILED` on unexpected Python exit in `src-tauri/src/worker.rs:751-761`.
  5. Sanitize glob metacharacters in `server.py:1971-1985` (`handle_delete_dataset`) and validate numeric params in `handle_eval_generate` / `handle_get_logs`.
  6. Unify `HF_HOME` in `src-tauri/src/commands.rs:3081` with `worker.rs` (`<data_dir>/cache/huggingface`) and use `kill_process_tree` in `cancel_setup`.
- **P1 – Essential Missing Functionality & Desktop Parity**
  1. Bridge Academy GPT-2 (`explainerApi.ts` + Tauri commands / persistent lightweight Academy worker) so Live GPT-2 works in `setup.exe` desktop mode.
  2. Add `GradScaler` for FP16 in `training_worker.py:814` and real activation checkpointing in `CausalLM` / `GenericModularNetwork`.
  3. Fix `MlpColumn.tsx:49-63` duplicate render, `Topbar.tsx` `/playbook` title, `CommandPalette.tsx` routes, and `custom_loader.py:324` Parquet read.
  4. Wire `CustomModuleRegistry().get_module(c_name)` properly in `estimator.py:379`.
- **P2 – High-Value Improvements & Debt Cleanup**
  1. Implement KV cache (`past_key_values`) in `CausalLM` and `GenericModularNetwork`.
  2. Remove dead code (`src/training/tasks/`, `src/dashboard/ui.py`, orphaned `academy/` files, `d3`), fixing the failing Vitest suite cleanly.
  3. Complete LoRA adapter-only save & merge in `TrainingWorkerProcess` + `CheckpointManager`.
  4. Offload `handle_tokenize_dataset` to executor thread; enforce 500 MB upload limit in `handle_upload_dataset`.
  5. Unify Python >= 3.11 checks and version numbers across manifests; fix `run_desktop.bat` release copy.
- **P3 – Advanced Capabilities**
  1. Expose Multi-Stage Pipelines (`src/pipeline/`) in `/training` UI.
  2. Add quantitative Perplexity / Eval Loss comparison across checkpoints in `EvaluationView`.
  3. Modularize `server.py`, `TrainingView.tsx`, `NetworkStudioView.tsx`, and enable CSP in `tauri.conf.json`.
- **P4 – Future Research & Experimental**
  1. Additional Academy modules (Transformer Evolutions, Diffusion Transformers, Multi-Token Prediction, Loop Transformers).
  2. Optional dynamic plugin execution sandbox (`src/plugins/`).

---

## 12. Implementation Estimates

| Item | Complexity | Dependencies | Risk | Affected Modules | Expected Value |
|---|---|---|---|---|---|
| P0.1–P0.3 Training/Inference Bugfixes | Low | None | Low | `task_adapter.py`, `inference.py`, `serving.py`, `training_worker.py` | Prevents crashes & silent failures |
| P0.4–P0.6 Tauri/Server Hardening | Low–Med | `commands.rs`, `worker.rs`, `server.py` | Low | `src-tauri/src/`, `src/dashboard/server.py` | Fixes DB state, cache path, glob safety |
| P1.1 Tauri Academy GPT-2 Bridge | Medium | `gpt2_runtime.py`, Tauri IPC | Medium | `src-tauri/src/`, `explainerApi.ts`, `src/academy/gpt2/` | Unlocks Academy in desktop `.exe` |
| P1.2 FP16 `GradScaler` + Checkpointing | Medium | PyTorch AMP/checkpoint | Low | `training_worker.py`, `architecture.py`, `factory.py` | Safer FP16 & lower 6 GB VRAM usage |
| P2.1 KV Cache for Custom Models | Medium | `CausalLM`, `GenericModularNetwork` | Medium | `src/model/`, `src/networks/`, `src/eval/`, `src/infer/` | 3–10× faster local generation |
| P2.2 Dead Code & `d3` Removal | Low | Test cleanup | Low | `src/training/tasks/`, `ui.py`, `features/academy/` | Cleaner repo & 100% green Vitest |
| P3.1 Pipeline UI & Perplexity Eval | Medium | `src/pipeline/`, `src/eval/` | Low | `TrainingView.tsx`, `EvaluationView.tsx` | Full multi-stage training UX |

---

## 13. Testing Coverage (Verified Execution Results)

| Suite | Command | Result | Notes |
|---|---|---|---|
| **Python Unit Tests** | `.\.venv\Scripts\python.exe -m pytest tests/unit -q` | **364 passed** (2m17s) | 1 PyTorch UserWarning in `test_graph_initialization.py` |
| **Academy & GPT-2 Runtime** | `.\.venv\Scripts\python.exe -m pytest tests/test_explainer_api.py tests/test_gpt2_academy_runtime.py -q` | **16 passed** (1m11s) | Covers GPT-2 124M weights, FP16, KV cache, training auto-unload |
| **Root Integration Suites (12 files)** | `.\.venv\Scripts\python.exe -m pytest tests/test_{network_studio,canvas_composition,canvas_deploy,component_api,component_catalog,explainer,frontend_integration,graph_inference,resume_continuity,studio_canvas_api,v2_features,gguf_export_e2e}.py -q` | **912 passed** (2m2s) | 6 cuDNN RNN non-contiguous warnings in `test_component_catalog.py` |
| **Python E2E Suite** | `.\.venv\Scripts\python.exe -m pytest tests/e2e -q` | **78 passed** (28s) | Covers mandatory acceptance & tier 1–4 workloads |
| **API Endpoints Suite** | `.\.venv\Scripts\python.exe -m pytest tests/test_api_endpoints.py -v` | **25/28 passed, hung at test #26** | Hung >1m on `test_eval_generate_api` (CPU/uncheckpointed gen) before cancellation |
| **Frontend TypeScript** | `npx tsc --noEmit` | **0 errors** | Clean typecheck |
| **Frontend Vitest** | `npx vitest run` | **158 passed, 1 failed** (28/29 files, 65.91s) | Fails in dead code `src/features/academy/flow/model.test.ts:96` (`mlp-down` vs `logits`) |
| **Rust Desktop (`cargo test`)** | `.\scripts\test_rust.ps1` | **7 passed, 0 failed** (3m47s) | 5 lib unit tests + 2 `data_dir.rs` integration tests |

**Missing Test Coverage:**
- Automated Playwright E2E UI tests (`npm run test:e2e`) were not executed against a live server.
- No automated test covers Tauri desktop -> Academy GPT-2 connectivity or `Preference/RL` task adapters with `-100` masked prompt labels.
- CI (`ci.yml`) runs `cargo check` only and skips `cargo test`.
