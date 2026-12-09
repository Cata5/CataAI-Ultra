![NeuralFoundry — Build. Train. Evolve.](assets/branding/neuralfoundry-banner.png)

# NeuralFoundry

> **High-Performance Local Neural Architecture Studio & Distributed LLM Training Platform**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900.svg?style=flat&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Tauri](https://img.shields.io/badge/Tauri-2.0-24C8DB.svg?style=flat&logo=tauri)](https://tauri.app)
[![Rust](https://img.shields.io/badge/Rust-1.80+-DEA584.svg?style=flat&logo=rust)](https://rust-lang.org)
[![Next.js](https://img.shields.io/badge/Next.js-16-black.svg?style=flat&logo=next.js)](https://nextjs.org)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Tests](<https://img.shields.io/badge/Tests-412%20Passed-brightgreen.svg>)]()
[![Website](https://img.shields.io/badge/Website-cata5.github.io%2FCataAI--Ultra-0f766e.svg)](https://cata5.github.io/CataAI-Ultra/)

**NeuralFoundry** is an end-to-end, local-first research platform designed to democratize pretraining, post-training alignment, and architectural experimentation for Large Language Models. Built for consumer hardware (from 6GB VRAM laptop GPUs up to multi-node distributed clusters), it combines a **native desktop workstation** (Rust + Tauri 2.0), **visual node-based neural architecture studio**, **WDDM-aware zero-paging VRAM protection**, **hybrid Muon + AdamW optimizers**, **percentage-based WSD scheduling**, and **Hugging Face Hub foundation imports**.

---

## Platform Tour

### 1. Visual Neural Architecture Studio

Design, inspect, and benchmark custom transformer and hybrid architectures on a node-based visual canvas. Validates tensor shapes and calculates memory headroom in real time before training.

![Network Studio](screenshots/network_studio.png)

---

### 2. Training Controller, FIFO Multi-Stage Queue & Dynamic WSD Engine

Configure any training stage in **Training** (Pretrain, Midtrain, Instruction SFT, Persona, SimPO, DPO, ORPO, GRPO) with full optimizer, percentage-based Warmup-Stable-Decay scheduling, FP16 `GradScaler` / BF16 precision, and activation checkpointing, then click **Add to Queue** to append stages in strict **FIFO** order. Start, monitor, and stop the sequential queue directly from **Overview** with automatic checkpoint handoff between stages and zero-paging WDDM VRAM protection.

![Training Controller](screenshots/training.png)

---

### 3. Evaluation & Interactive Inference Lab

Test model checkpoints with full sampling controls (temperature, top-p, top-k, min-p, min new tokens, repetition penalties, chat templates), multi-model comparison matrix, and automated benchmark suites. Select one or more saved checkpoints to delete them in bulk from the checkpoint manager.

![Evaluation & Inference Lab](screenshots/evaluation.png)

---

### 4. Dataset Manager & Binary Memmap Tokenization

Inspect, clean, and tokenize datasets into high-speed binary memmaps (`.bin` + `.meta.json`). Imports are cleaned by default: block-aware `.txt` handling that preserves ChatML, format-aware JSONL/CSV/Parquet/Arrow parsing, quality and lenient language filtering, PII masking, UTF-8/cp1252 mojibake repair, removal of standalone NaN lines and missing/NaN fields, and exact/near-duplicate removal through a vectorized MinHash LSH index that is substantially faster on long documents. The original upload is retained under `raw/`, while the cleaned file becomes the visible dataset. Existing datasets can be cleaned into a `_clean` copy from the dataset row action. Uploads, cleaning, tokenization and quality audits report live counts and keep running when you change views. Cleaning, tokenization and quality status also survives a page reload for the current session; an upload interrupted by a reload is marked as such. Tokenization guarantees zero runtime tokenization overhead and constant memory consumption.

![Dataset Manager](screenshots/datasets.png)

---

### 5. Training Playbook & Field Notes

A working playbook that turns runs into reusable knowledge. `Before Training` reviews the selected dataset, network and hardware for known failure modes; `During Training` watches live telemetry; `Troubleshooting` maps symptoms to ranked causes; and `Field Notes` is a searchable lesson library that captures the real experiment behind each finding.

Every completed, failed or stopped run has a **Lesson** action that snapshots its configuration, dataset metadata, metric summaries, alerts and log excerpt into a new lesson draft, leaving the auto-captured values separate from what you write. Lessons distinguish a one-off personal observation from a repeated pattern, an experimentally validated recommendation and a general best practice, so a single failed run never silently becomes a universal rule. Before/after attempt tables show exactly which variables changed and refuse to imply causality when more than one did. Bundled example lessons are marked as educational, are read-only, and are excluded from your statistics.

---

### 6. NeuralFoundry Academy (Interactive GPT-2 Small Explainer)

An interactive, PoloClub-inspired Transformer walkthrough powered by a dedicated **GPT-2 Small (`openai-community/gpt2`, 124M)** runtime (`src/academy/gpt2/`), available in both Web Studio and the native Tauri desktop app:

- **Progressive 3-Level Learning:** Switch between **Guided** (5 chapters), **Explore** (12 stages with Q/K/V, multi-head attention heatmaps, layer navigation, and sampling), and **Advanced** (tensor replay verification and raw vs. post-sampling token probability inspector).
- **Optimized Local Inference:** Runs FP16 + PyTorch SDPA + KV-cached generation on CUDA (or FP32 on CPU), and automatically releases all Academy GPU memory whenever a NeuralFoundry training run or FIFO queue starts.
- **Installer Bundling:** `setup.bat`, `setup.sh`, `python -m installer install`, and the Windows `setup.exe` runtime setup automatically download and verify `openai-community/gpt2` into the shared cache.

---

## Key Capabilities

### 1. Native Desktop Workstation (Rust + Tauri 2.0)

- **Zero Browser Overhead**: Ships as an optimized native executable (`llm-maker.exe`) communicating directly with a decoupled Python ML worker via high-speed asynchronous OS IPC.
- **0 MB Idle VRAM**: When not actively training, PyTorch CUDA memory is cleanly released back to the operating system, keeping GPU idle consumption at 0 MB.
- **Resilient Process Supervisor**: Continuous stderr streaming to `tauri_debug.log` prevents OS pipe buffer exhaustion and captures worker telemetry without deadlocks.
- **Dual Mode**: Run natively on the desktop or launch as a shared web studio over your LAN.

### 2. Flexible Compute Targets: Single GPU, CPU, Multi-GPU & Cluster DDP

NeuralFoundry dynamically inspects your hardware topology via NVML and provides 1-click execution target selection:

- **Single GPU (`cuda:0` / `cuda:1`)**: Hardware-accelerated training with active WDDM paging cliff protection (restricting peak allocations beneath Windows OS limits to prevent throughput collapse).
- **CPU Fallback (`cpu`)**: Pure CPU execution utilizing host RAM for smoke testing and debugging without a dedicated GPU.
- **Multi-GPU Parallel (`multi_gpu`)**: Wraps one process across all local GPUs with PyTorch DataParallel. This is the one-click local option; it replicates the batch, not the process.
- **Distributed Node Cluster (`cluster` / real PyTorch DDP)**:
  - Uses `DistributedDataParallel` with per-rank processes, gradient all-reduce, rank-sharded batch windows, and rank-0-only SQLite/checkpoint writes.
  - Accepts `MASTER_ADDR`, `MASTER_PORT`, `WORLD_SIZE`, `RANK`, `LOCAL_RANK` from `torchrun` or explicit UI input, with NCCL (CUDA) or Gloo (CPU) backends.
  - Headless launch: `torchrun --standalone --nproc_per_node=2 -m src.worker.ddp_runner --payload-file run.json`.
  - CPU/Gloo two-process gradient-equality test: `tests/unit/test_ddp.py`.

### 3. Task-Specific Optimal Hyperparameter Presets

Different LLM training tasks require fundamentally different learning dynamics. Selecting any task in NeuralFoundry immediately applies verified AdamW, Muon, learning rate floor, warmup, and stable percentages:

| Task Preset                           | Optimizer        | AdamW Peak LR      | Muon Peak LR       | Min LR Floor        | Warmup % | Stable % | Decay % | Rationale                                                                        |
| :------------------------------------ | :--------------- | :----------------- | :----------------- | :------------------ | :------- | :------- | :------ | :------------------------------------------------------------------------------- |
| **Pretrain Causal LM**          | `Muon + AdamW` | `0.003` (3e-3)   | `0.02` (2e-2)    | `0.0001` (1e-4)   | `3%`   | `82%`  | `15%` | Long stable plateau maximizes raw token throughput & representation formation    |
| **Instruction SFT**             | `Muon + AdamW` | `0.0003` (3e-4)  | `0.005` (5e-3)   | `0.00001` (1e-5)  | `5%`   | `45%`  | `50%` | Gentle steering preserves base capabilities and prevents catastrophic forgetting |
| **SimPO / ORPO**                | `Muon + AdamW` | `0.00005` (5e-5) | `0.001` (1e-3)   | `0.000005` (5e-6) | `10%`  | `30%`  | `60%` | Reference-free preference optimization requires conservative step sizes          |
| **GRPO**                        | `Muon + AdamW` | `0.00002` (2e-5) | `0.0005` (5e-4)  | `0.000001` (1e-6) | `10%`  | `40%`  | `50%` | Group relative policy optimization with tight reward clipping bounds             |
| **DPO**                         | `Muon + AdamW` | `0.00002` (2e-5) | `0.0005` (5e-4)  | `0.000002` (2e-6) | `10%`  | `20%`  | `70%` | Implicit reward model alignment benefits from extended decay annealing           |
| **Masked LM**                   | `Muon + AdamW` | `0.002` (2e-3)   | `0.015` (1.5e-2) | `0.0001` (1e-4)   | `5%`   | `75%`  | `20%` | Bidirectional representation learning                                            |
| **Classification / Regression** | `Muon + AdamW` | `0.0001` (1e-4)  | `0.002` (2e-3)   | `0.00001` (1e-5)  | `10%`  | `40%`  | `50%` | Downstream head convergence                                                      |

### 4. Percentage-Based WSD (Warmup-Stable-Decay) Scheduling

Unlike rigid step-count schedulers, NeuralFoundry schedules training by percentage ratios (`warmup_steps_pct` and `stable_steps_pct`). When your planned steps or epoch target changes, warmup, plateau, and decay automatically scale proportionally:

- **Warmup Phase ($0 \to \text{Warmup}$)**: Linear increase from min LR floor to peak LR.
- **Stable Plateau ($\text{Warmup} \to \text{Stable}$)**: Constant maximum learning rate where the bulk of token representations are learned.
- **Decay Phase ($\text{Stable} \to \text{Total}$)**: Cosine annealing condensing representations down to the minimum learning rate floor.

Resuming a checkpoint continues the original `run_id`; the LR schedule is evaluated relative to the current phase start (stored in the checkpoint), so resuming inside a phase stays continuous without restarting warmup, while a new phase such as SFT gets its own full warmup/stable/decay window instead of inheriting the pretraining decay tail. Epoch and token counters continue from the checkpoint, and the full SQLite metric history for loss, learning rate, gradient norm, throughput and progress stays attached to the same run. Resuming from an older checkpoint truncates metric points after that step, keeping the chart consistent with the restored branch. Epoch targets are measured from the start of the current phase, so starting SFT from a pretrained checkpoint gets its full SFT epoch budget instead of inheriting millions of pretraining tokens. The **Resume** action starts training immediately, the checkpoint manager keeps one `best_<phase>.pt` and one `final_<phase>.pt` per phase (plus a `best_model.pt` alias for older callers), and Settings controls how many rolling step checkpoints are retained. Each completed phase keeps both anchors, so starting SFT can no longer prune the last pretrain checkpoint or its best weights. Checkpoints are self-describing: the model architecture (vocabulary, depth, attention layout, FFN width, LocalConv/QK-norm/tied-embedding flags and training-time settings) is restored from the checkpoint metadata, with tensor-shape inference as a fallback for legacy files, so a checkpoint can be moved to another machine and resumed without recreating the network configuration.

### 5. Hugging Face Pretrained Model Import

- Load pretrained foundation models directly from the Hugging Face Hub (e.g. `meta-llama/Llama-3.2-1B`, `Qwen/Qwen2.5-0.5B`, `mistralai/Mistral-7B`, `gpt2`).
- 1-click import pulls model configuration, tokenizer vocabularies, and safetensors weights.
- Converts Hub models into native NeuralFoundry JSON architecture configs (`networks/registry/`) ready for SFT, PEFT/LoRA, or architecture surgery in the visual builder.

### 6. Zero-Copy Binary Memmap Tokenization

- High-throughput multi-threaded tokenization converts raw text or JSONL datasets into optimized `uint16` binary memmaps (`.bin` + `.meta.json`).
- Pre-tokenized binaries are cached on disk and memory-mapped directly into PyTorch worker processes with zero runtime re-tokenization overhead.
- Constant RAM footprint regardless of whether the dataset contains 1M or 100M tokens.

### 7. Visual Neural Architecture Studio

- **Drag-and-Drop Canvas**: Visually compose custom transformer and hybrid architectures with strict tensor dimension contracts.
- **A guide that builds what it describes**: the Blueprint Guide names the five registry blocks a causal LM is made of and places the real components, and the canvas only trains blocks whose contract is `[B, S, D] -> [B, S, D]`. Step-by-step instructions: [`docs/NETWORK_STUDIO.md`](docs/NETWORK_STUDIO.md).
- **Modular Blocks**: MHA, GQA, MQA, RoPE (Rotary Position Embeddings), RMSNorm, LayerNorm, SwiGLU, GeLU, and MoE routing.
- **Instant Parameter & Memory Estimator**: Real-time analytical VRAM breakdown (weights, optimizer states, activations, KV-cache) before spending a single GPU second.
- **Find Best Architecture Search**: Enumerates legal MHA/GQA/MQA head layouts instead of sampling independent dimensions. It solves the SwiGLU/MLP width analytically, counts parameters with the same closed form the factory instantiates, and ranks a shortlist by parameter error, head/FFN balance, KV-cache cost and hardware memory.
- **Transparent Recommendations**: Every plan reports the exact parameter count and delta, attention type, head dimension, KV-cache reduction, training/inference/full fine-tuning/quantized-inference VRAM estimates, scoring breakdown, warnings and side-by-side candidates. Selecting a different candidate applies that specific architecture.
- **Persistent Budget Sessions**: The target and last recommendation survive tab switches, view remounts and reloads through local storage, so returning to the inspector does not lose the search result.

---

## Hardware Requirements & Batches

| Hardware Tier                                                   | Recommended Model Size  | Context Length      | Batch Configuration                 | Compute Mode                             |
| :-------------------------------------------------------------- | :---------------------- | :------------------ | :---------------------------------- | :--------------------------------------- |
| **Consumer (6 GB VRAM)***(e.g. RTX 3060 / 4060 Laptop)* | 5M – 48.5M parameters  | 256 – 1024 tokens  | Micro-batch: 4–8Accumulation: 4–8 | Single GPU (`cuda:0`) with Zero-Paging |
| **Mid-range (8 – 12 GB VRAM)***(e.g. RTX 3080 / 4070)* | 50M – 130M parameters  | 1024 – 2048 tokens | Micro-batch: 8–16Accumulation: 4   | Single GPU / Multi-GPU                   |
| **High-end (16 – 24 GB VRAM)***(e.g. RTX 3090 / 4090)* | 150M – 500M parameters | 2048 – 4096 tokens | Micro-batch: 16–32Accumulation: 4  | Single GPU / Multi-GPU                   |
| **Enterprise / Cluster***(e.g. Multi-node A100 / H100)* | 1B – 7B+ parameters    | 4096 – 8192 tokens | High-throughput distributed         | Distributed Cluster (PyTorch DDP)        |

---

## Quickstart

> **Platform scope:** the packaged desktop app is Windows 10/11 x64 only. The
> Python backend and web studio run on Linux/macOS, but those desktop bundles
> are untested and not released. See `docs/INSTALL.md`.

### Launch Desktop Application (Windows Native)

```cmd
REM 1. One-time setup: detects the GPU and installs the matching CUDA/CPU PyTorch
setup.bat

REM 2. Launch Native Desktop App
run_desktop.bat
```

*(Or launch `llm-maker.exe` directly from the project root).*

### Launch Web Studio Mode (Cross-Platform)

```bash
# Windows
run_studio.bat

# Linux / macOS
chmod +x setup.sh run_studio.sh
./run_studio.sh
```

Open **[http://localhost:8080](http://localhost:8080)** in your browser. All requests to the headless Python backend (port 8081) automatically synchronize with the studio interface.

---

## Windows Installer & In-App Updates

The NSIS installer is per-user and does not need admin rights. It remains
Authenticode-unsigned by default: no code-signing certificate is required for
local use, and Windows SmartScreen may warn on a downloaded copy. Verify the
SHA-256 published next to the artifact before running it. Update packages carry a
separate Tauri minisign signature that the app verifies before launching the
installer.

The latest experimental desktop release is tagged at
[Releases: desktop-v0.1.52](https://github.com/Cata5/CataAI-Ultra/releases/tag/desktop-v0.1.52)
(`NeuralFoundry_0.1.52_x64-setup.exe`; see the release page for its published `.sha256` and updater manifest). First-run setup inside the installer also downloads and verifies `openai-community/gpt2` for NeuralFoundry Academy.

### In-app updates

0.1.3 was the first release with the in-app updater. Because 0.1.2 and older do
not include the updater code, the first 0.1.3 install is manual; later releases
can be installed from **Settings → Application Updates**.

The check is manual and runs only after you press **Check for updates**; there is
no startup phone-home. The app downloads the signed NSIS package from GitHub
Releases, verifies its minisign signature, refuses to install while a training
run is active, then launches the installer and restarts. The update signing key
is kept outside the repository; release builds require
`TAURI_SIGNING_PRIVATE_KEY` and optionally
`TAURI_SIGNING_PRIVATE_KEY_PASSWORD`. See `docs/UPDATES.md` for the release and
key-handling procedure.

By default the shell keeps writable state beside the installation:
`<install>\data` holds the SQLite database, models, datasets, uploads, caches
and logs, and `<install>\checkpoints` holds training checkpoints. Settings can
point checkpoints at another drive; `LLMMAKER_DATA_DIR` and
`LLMMAKER_CHECKPOINTS_DIR` override both roots for advanced setups. If the
install folder is not writable, the shell falls back to
`%LOCALAPPDATA%\LLMMaker` and shows a warning in Settings.

Build it with a pinned `python-build-standalone` archive (the archive must
contain `python.exe`, `venv` and `pip`):

```powershell
npm ci --prefix frontend
.\scripts\build_installer.ps1 `
  -PythonArchive C:\downloads\cpython-3.11-install_only.tar.gz `
  -PythonSha256 <sha256>
```

The script stages the private Python runtime and app sources, builds the static
frontend, and writes the installer under
`%LOCALAPPDATA%\LLMMaker\cargo-target\release\bundle\nsis` and writes a
`.sha256` beside it. It installs per-user into `%LOCALAPPDATA%\NeuralFoundry`
(0.1.1 and older installed under `%LOCALAPPDATA%\LLM Maker`); `uninstall.exe` is
written there. Run `scripts\verify_installer.ps1` first if you only want to check
the staged payload.

For a local updater-enabled bundle, expose the private key generated with
`tauri signer generate`; the build writes the installer signature beside the
`.exe`:

```powershell
$env:TAURI_SIGNING_PRIVATE_KEY = Get-Content C:\keys\neuralfoundry.key -Raw
$env:TAURI_SIGNING_PRIVATE_KEY_PASSWORD = Get-Content C:\keys\neuralfoundry.password -Raw
```

The release workflow uses the same build, re-signs the updater artifact after
optional Authenticode signing, generates `latest.json`, and publishes a
non-draft GitHub release. Authenticode signing remains optional when certificate
secrets are absent; the Tauri updater signature is mandatory.

---

## Model Export

- **Safetensors**: `src/infer/export.py` writes portable PyTorch weights.
- **GGUF (Q8_0 / F16 / F32)**: `GET /api/models/{id}/export_gguf?quant=Q8_0&arch=auto`
  writes a GGUF v3 container with a SHA-256 manifest next to it. Q8_0 quantizes
  2-D tensors whose last dimension is divisible by 32; 1-D norm vectors stay
  F32 because llama.cpp applies them to F32 activations. Other tensors fall
  back to F16. The manifest reports the exact tensor-type counts.
- `arch=llama` writes the standard Llama tensor layout and metadata. It refuses
  LocalConv depthwise convolutions and tokenizer/embedding-vocabulary mismatches
  instead of producing a file that will not load. `arch=general_causal` keeps the
  LocalConv tensors in a lossless custom layout.

> **Verified runtime:** llama.cpp build `b12723` (CPU, Windows x64) loaded and
> generated from test exports in Q8_0, F16 and F32. The repeatable smoke test is
> `scripts/verify_gguf_runtime.ps1 -LlamaCli <path> -Gguf <file>`. Ollama is
> still unverified because it is not installed here. A General Causal LM GGUF is a
> lossless custom container, not a llama.cpp-executable model, and Q4_K_M is
> rejected rather than silently downgraded.
>
> **Tokenizer limit:** GGUF reports `tokenizer_exact` per checkpoint. When it
> is false, NeuralFoundry's custom normalizer/pre-tokenizer cannot be expressed
> exactly in GGUF, so llama.cpp may split prompts differently. The tensor
> container and generation are still valid; do not claim tokenizer parity from
> an approximate export.

## Running the Test Suite

NeuralFoundry includes 434 automated Python tests, 18 frontend tests and 7 Rust tests, verifying neural layer arithmetic, tokenizer parity, dataset pipelines, VRAM estimators, checkpoint resumption, GGUF export, the Save Model dialog, and IPC commands:

```bash
# Run the complete test suite
pytest

# Run specific modules
pytest tests/unit/test_architecture.py
pytest tests/unit/test_optimizer.py
pytest tests/e2e/test_product_generalization.py

# Frontend component tests
cd frontend && npx vitest run

# Rust tests (Windows: keeps artifacts outside paths with spaces and links
# the Common-Controls manifest that test binaries need)
powershell -ExecutionPolicy Bypass -File scripts/test_rust.ps1
```

---

## Website

The public site is live at **[cata5.github.io/CataAI-Ultra](https://cata5.github.io/CataAI-Ultra/)**.

The site lives in `website/` and is a separate static Next.js export, so its
dependencies and build do not affect the desktop app:

```bash
cd website
npm ci
npm run dev      # http://localhost:3000
npm run build    # static output in website/out
```

`.github/workflows/pages.yml` deploys `website/out` to GitHub Pages on a push to
`main` or `experimental` that touches the site. **The repository Pages source must
be "GitHub Actions"** (Settings -> Pages -> Build and deployment -> Source). If it
is left on "Deploy from a branch", GitHub ignores the workflow and renders
`README.md` through Jekyll. For a project site the workflow builds with
`NEXT_PUBLIC_BASE_PATH=/<repo>`; a user site or custom domain builds with an empty
base path. Delete any duplicate Pages workflow; `pages.yml` is the only deploy
workflow.

---

## Architecture & Project Layout

```
llm-maker/
├── screenshots/               # Application screenshots for platform documentation
│   ├── network_studio.png     # Visual architecture builder canvas
│   ├── training.png           # Training controller & live WSD curve
│   ├── evaluation.png         # Interactive inference & benchmark suite
│   └── datasets.png           # Dataset management & tokenization lab
│
├── src-tauri/                 # Rust Native Desktop Host (Tauri 2.0)
│   ├── src/
│   │   ├── main.rs            # Desktop window lifecycle
│   │   ├── lib.rs             # Tauri application entrypoint & command handlers
│   │   ├── commands.rs        # IPC command bridges & hardware telemetry
│   │   ├── worker.rs          # Decoupled Python ML worker supervisor
│   │   └── database.rs        # SQLite query adapter for desktop
│   └── Cargo.toml             # Rust package manifest
│
├── src/                       # Core Python ML Engine
│   ├── checkpoints/           # Atomic checkpointing, save/load & metadata
│   ├── dashboard/             # aiohttp async REST & control plane
│   ├── datasets/              # Binary memmap tokenization & streaming loaders
│   ├── db/                    # SQLite WAL persistence for metrics & runs
│   ├── eval/                  # Real-time inference engine & benchmark lab
│   ├── lessons/               # Field Notes lesson manager, examples & Tauri bridge
│   ├── model/                 # Baseline General Causal LM architectures & layers
│   ├── networks/              # Visual Builder factory & MemoryEstimator
│   ├── optimizers/            # Hybrid Muon + AdamW implementations
│   ├── playbook/              # Deterministic pre-flight, live and troubleshooting rules
│   ├── telemetry/             # NVML hardware monitoring & compute topology
│   ├── training/              # Task adapters (Pretrain, SFT, SimPO, DPO, DDP)
│   └── worker/                # Decoupled standalone ML worker process
│
├── frontend/                  # Next.js 16 / React 19 Studio UI
│   ├── src/
│   │   ├── components/        # High-contrast UI components & visual canvas
│   │   ├── features/          # Builder, Training, Datasets, Runs, Inference, Playbook
│   │   └── services/api.ts    # Dual-mode API adapter (Tauri IPC + HTTP/WS)
│   └── package.json
│
├── website/                   # Static marketing/audit site (Next.js export)
│   ├── app/                   # Single-page dossier & styles
│   └── public/                # Screenshots and static assets
│
├── networks/registry/         # Exported model architecture configs (JSON)
├── datasets/                  # Datasets & pre-tokenized memmap binaries (.bin/.meta.json)
└── tests/                     # 434 unit and end-to-end tests
```

---

## License

This project is open-source under the [Apache License 2.0](LICENSE).

Copyright 2026 Cata5. Third-party dependencies and assets remain under their respective licenses.
