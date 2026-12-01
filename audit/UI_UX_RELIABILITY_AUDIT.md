# CataAI Ultra / LLM Maker — UI, UX, Functional & Reliability Audit

**Audit date:** 2026-11-28  
**Application:** CataAI Ultra / LLM Maker  
**Audit target:** live web dashboard (`localhost:8080`) against the local Python control plane (`localhost:8081`), plus source-level verification of the Tauri shell paths.  
**Auditor:** interactive black-box testing, API probing, DOM/accessibility inspection, database/file checks, and code tracing.

> This report contains only issues directly observed in the running application or proven from the code path that serves it. Where a finding came from code inspection rather than a live click-through, that is stated explicitly. Test artifacts are identified so they are not mistaken for production data.

---

## 1. Scope, environment and limitations

| Item | Value |
| --- | --- |
| OS | Windows, AMD64 |
| CPU / RAM | CPU-only run; 39.4 GB host RAM reported |
| Python / Torch | Python 3.14.6; `torch 2.11.0+cu128`; `cuda_available: false` |
| Frontend | Next.js 16.4.6 App Router, React 19.3, Tailwind 4, dev server on port 8080 |
| Backend | `src/dashboard/server.py` (aiohttp), port 8081; SQLite `studio.db` |
| Desktop shell | Tauri 2.0 code paths reviewed; packaged desktop app was not launched in this session |
| Browser viewport | 1280 × 800, Chromium automation tab |
| Workspaces | Active workspace `CataAI`; a second `default` workspace exists |
| Test data | `audit_sample` dataset was created and deleted; dataset `q_repro` is a leftover test artifact; run `run_b90fa1ed48e5` is the stopped-run test case |

**Not covered:** GPU execution (no CUDA device), multi-GPU/cluster training, long soak tests, packaged-installer upgrade paths, mobile layouts, and destructive production-data testing. These are not used to excuse any finding below.

---

## 2. Executive summary

The visual design is coherent and the app degrades gracefully when the backend is unavailable. Several core workflows, however, are not reliable:

1. **Starting training from a non-default workspace can silently train on the wrong dataset.** The form displays one dataset while React state still holds the hard-coded preset `tech_wiki_ro`; the request sends that preset, which does not exist outside the `default` workspace. The run fails, but the UI reports success and never surfaces the reason.
2. **Stopping a long-step run can lose the run's progress and leave a permanent phantom RUNNING record.** The stop path force-reaps the worker after roughly four seconds, before the training loop can execute its graceful checkpoint/update block. In the tested CPU run, one step took ~298 seconds, so the worker was killed mid-step. The run row still says RUNNING, counts as active, and remains RUNNING after a backend restart, while `/api/system/status` says IDLE.
3. **Hardware telemetry is materially fabricated on this machine.** The page shows 6,144 MB VRAM, an 80 W ceiling, CUDA 12.8, and green NVML/FlashAttention/Liger/Muon badges while the API reports no CUDA device, no VRAM, no power limit, and fp32-only support.
4. **Several advertised controls are non-functional or inconsistent:** Ctrl+K does nothing, Projects is a duplicate of Experiments, the alert bell shows 0 events while Settings shows 46, and timestamps in both runs and alerts are blank.
5. **CPU training is effectively unusable on this machine** — even a reduced run (sequence 64, micro-batch 1, 1k tokens) took 297.93 s for the first step (1 tok/s), implying roughly 100 minutes for a 20-step smoke run, with no warning or estimate. The stored defaults are much heavier.

**What works well:** backend-offline degradation (clear degraded/offline banners, Retry, no hang); dataset upload, clean, tokenize, inspect and delete; confirmation dialogs for destructive actions; settings persistence; network save/clone/deploy; evaluation generation; and generally consistent visual language. No uncaught exception or hard browser crash was observed during normal navigation.

### Finding count

| Severity | Count |
| --- | ---: |
| Critical | 2 |
| High | 8 |
| Medium | 12 |
| Low | 2 |
| **Total** | **24** |

Severity definitions used here:

- **Critical** — blocks a core workflow or causes data/progress loss with no reliable recovery.
- **High** — a core workflow produces wrong results, silently fails, or presents fabricated operational data.
- **Medium** — a real usability/reliability/a11y defect with a workaround, or a secondary workflow that is broken.
- **Low** — cosmetic or polish issue that does not block work.

---

## 3. Critical findings

### C-01 — Training sends the wrong dataset and reports success before failing

**Severity:** Critical  
**Area:** Training / workspace isolation  
**Evidence:** live repro on workspace `CataAI`; POST body captured as `"dataset_id":"tech_wiki_ro","dataset_source":"tech_wiki_ro"`; backend stderr `FileNotFoundError: Preset dataset 'tech_wiki_ro' was not found`.

**What is broken**

The dataset dropdown can visually show a valid dataset from the active workspace while the form state and request still contain `tech_wiki_ro`. The run is created and immediately fails because that preset exists only in the `default` workspace. The green banner says **“Training initiated successfully.”** and the UI gives no failure reason.

**Reproduce**

1. Switch to a non-default workspace (the test workspace was `CataAI`).
2. Open **Training**.
3. Observe the **Dataset Source** select: it displays a real dataset such as `q_repro.jsonl` (or another first list item).
4. Click **Start Training**. The toast/banner reports success.
5. Watch the state become `FAILED`; the run list later shows a failed run with `tech_wiki_ro` in its config.
6. Check the backend log: `Preset dataset 'tech_wiki_ro' was not found`.

**Why it happens**

- `frontend/src/features/training/TrainingView.tsx:190` hard-codes `selectedDataset: "tech_wiki_ro"` in `DEFAULT_TRAINING_CONFIG`.
- `src/datasets/manager.py:170-197` only injects the `tech_wiki_ro` preset when the workspace is `default`. The active workspace is `CataAI`, so the option does not exist.
- The select is controlled with `value={form.selectedDataset}` (`TrainingView.tsx:962`); when that value is absent from its options, Chromium displays the first option visually while React state remains `tech_wiki_ro`. The displayed value and the submitted value therefore diverge.
- `TrainingView.tsx:479-480` sends `dataset_id` and `dataset_source` directly from `form.selectedDataset`; there is no preflight check that the selected ID is present in the current dataset list.

**User impact**

- Training is broken for every custom/non-default workspace until the user happens to select a dataset again.
- The UI actively lies about which data will be used — a correctness and trust problem, not a cosmetic one.
- The failure is not actionable: the only evidence is backend stderr, which the Logs page does not show (see H-01/M-08).

**Fix**

1. Add a first-class placeholder option (`"Select a dataset…"`, empty value) and never allow a controlled select to hold a value absent from its options.
2. Initialize the form from the active workspace's dataset list; if the saved ID is not present, clear it and show a validation message.
3. Validate on submit: the dataset must exist in the current workspace and its file must exist. Disable Start with an inline reason when invalid.
4. Reset/reconcile `selectedDataset` when the workspace changes or the dataset list is refreshed.
5. Send the canonical dataset ID only; derive `dataset_source` server-side.
6. Add a regression test for the exact case: non-default workspace → no preset in the list → Start is disabled.

---

### C-02 — Stop can lose the run, leave a phantom RUNNING record, and contradict the status API

**Severity:** Critical  
**Area:** Training lifecycle / persistence  
**Evidence:** run `run_b90fa1ed48e5`; UI showed step 1 at 04:57 and `297.93 s/step`; after Stop, `/api/system/status` returned `STOPPED`/`IDLE`, but `/api/runs` still returned `"status": "RUNNING"`, `total_steps: 0`, `total_tokens: 0`; Projects showed **ACTIVE/RUNNING 1**; the row was still RUNNING after a backend restart.

**What is broken**

Stopping a run during a long step kills the worker before it can save the stop snapshot or update the run row. The confirmation dialog promises **“State will be saved to disk.”** In the observed run, no state was saved to the run record, the 255 tokens and step 1 were lost from history, and the app continued to count the run as active indefinitely.

**Reproduce**

1. Start a training run on this CPU-only machine with the default 48.5M model and a tiny dataset.
2. Wait until step 1 is reported (`297.93 s/step`; 255 tokens).
3. Click **Halt Training Run**, then confirm **Halt training**.
4. Wait for the backend status to become `STOPPED` (it did within a few minutes).
5. Query `/api/system/status` → reports `IDLE` with `run_id: null`.
6. Query `/api/runs` → `run_b90fa1ed48e5` still reports `RUNNING`, with `total_steps: 0` and `total_tokens: 0`.
7. Reload `/projects` → the row still says RUNNING and the page counts 1 active/running run.
8. Restart the backend and repeat step 6 → still RUNNING.

**Why it happens**

- `src/worker/worker_manager.py:191-221`: `stop_run()` sends STOP, sets `STOPPING`, and immediately starts a daemon thread that sleeps 2.5 s, joins for 1.5 s, then calls `terminate()` if the worker is still alive. In total it force-kills after roughly four seconds.
- `src/worker/training_worker.py:1881-1914`: the graceful stop block — stop snapshot, `RUN_STOPPED` event, metric flush, and `db.update_run_status(...)` — runs only after the training loop yields at a step boundary. With a ~298 s step, that boundary is minutes away.
- The reaper in `worker_manager.py:207-219` then sets `current_state = STOPPED`, so the status endpoint looks correct while the database row was never finalized.
- No startup reconciliation marks orphaned `RUNNING` rows as interrupted/stopped, so the phantom record survives restarts.

**User impact**

- Silent loss of the current run's metrics and stop checkpoint.
- A permanently active run inflates running counts and makes the Experiments/Projects list wrong.
- Resume/history decisions are based on a run that does not exist.
- The stop confirmation makes a false promise, which is worse than a clearly labeled forced stop.

**Fix**

1. On STOP, persist an immediate `STOPPING` state and a `stop_requested_at` timestamp in the DB.
2. Do not force-kill until either (a) the worker acknowledges the stop and finalizes, or (b) a user-visible timeout expires. If a step can take minutes, show **“Stopping after the current step (estimated up to N min)”** and keep a Cancel/Force stop option.
3. In the manager's reaper, write the terminal status and a `termination_reason` before killing the process; never leave the row RUNNING.
4. On backend startup, reconcile any `RUNNING`/`STOPPING` rows with no live worker to `INTERRUPTED` or `STOPPED`, and surface that in history.
5. Flush metrics per step to the DB, not only at run end, so a stop/restart retains completed work.
6. Change the dialog copy to match actual behavior; if state is saved, prove it and test it.
7. Add a regression test: start → stop mid-step → assert DB status, step/token totals, and a restart.

---

## 4. High-severity findings

### H-01 — Asynchronous training failures are silent; success is shown before the run is known to be valid

**Severity:** High  
**Area:** Training / error handling  
**Evidence:** invalid-dataset run; green “Training initiated successfully.” immediately after start; state became `FAILED`; no reason in the Training page, run history, or Logs page; only backend stderr contained the exception.

**What is broken**

`startRun` only validates the HTTP POST. Any failure after the worker accepts the job (dataset missing, tokenizer missing, CUDA/OOM, model error) is delivered asynchronously and is not displayed. The UI therefore celebrates a start that is already doomed, then shows an unexplained `FAILED`.

**Reproduce**

1. Trigger C-01 (or otherwise submit a dataset whose file/preset is unavailable).
2. Observe the green success banner.
3. Within seconds, the global state becomes `FAILED`; the Training page has no error text, no “view details”, and no retry guidance.
4. Open **Logs** — it shows Tauri startup lines, not the worker traceback.

**Why it happens**

- `TrainingView.tsx:535` sets `feedback` to “Training initiated successfully.” right after `api.startRun(...)` returns.
- `TrainingView.tsx:539` only catches errors thrown by the start request itself (`alert()`), not the asynchronous run failure.
- The run record has no error/reason field consumed by the UI; `RUN_FAILED` events are used for state only.
- `LogsView` reads `/api/logs`, which is backed by `tauri_debug.log` (server.py:1971+), not the worker's stderr.

**User impact**

Users cannot tell whether the dataset, model, disk, tokenizer, or hardware is at fault. The natural response is to retry the same broken configuration, generating duplicate failed runs and support load.

**Fix**

1. Persist a human-readable `error` / `failure_reason` on the run at the point of failure, including the exception class and a short cause.
2. Include the reason in the `RUN_FAILED` WebSocket payload and show a dismissible error panel with **View logs** on Training and the run row.
3. Change the start message to “Run queued” (or “Starting…”) until `RUN_STARTED`/the first status confirmation arrives; only then say “Training started.”
4. Do a preflight validation pass before creating the run: dataset file exists, tokenizer exists, model config loads, output directory writable.
5. Ingest worker stderr into the Logs page, tagged by run ID (see M-08).

---

### H-02 — Hardware page shows fabricated GPU/CUDA/VRAM/power telemetry on a CPU-only machine

**Severity:** High  
**Area:** Hardware / trust  
**Evidence:** `/hardware` screenshot `screenshots/hardware_fake_cuda.png`; API reports `cuda_available:false`, `backend_type:"cpu"`, `total_vram_mb:null`, `power_limit_watts:null`, `supported_precisions:["fp32"]`.

**What is broken**

The page presents GPU hardware and capabilities that do not exist: a 6,144 MB VRAM budget, an 80 W power ceiling, CUDA 12.8, and green badges for NVML, FlashAttention-2, Liger, and Muon. The status bar and sidebar repeat `0 / 6144 MB` on every screen. Host RAM is shown as `0 / 39.4 GB` even though the API reports free memory.

**Reproduce**

1. On the CPU-only test machine, open **Hardware**.
2. Compare the page with `GET /api/system/hardware` (or the telemetry endpoint used by the page).
3. The page shows `VRAM 0 / 6144 MB`, `Power Ceiling 80 W`, `Compute Backend CUDA 12.8`, and green NVML/FlashAttention/Liger/Muon badges.
4. The API says no CUDA, no total VRAM, no power limit, and fp32-only.
5. Open any other screen: the status bar still shows `VRAM: 0 / 6144 MB`.

**Why it happens**

- `frontend/src/features/hardware/HardwareView.tsx:25-42` uses hard-coded NVIDIA fallbacks: `"NVIDIA GeForce RTX 3060 Laptop GPU"`, `total_vram_mb ?? 6144`, `power_limit_w ?? 80`, RAM total `40`.
- Field names do not match the API: the UI reads `gpu_utilization_pct`, `power_draw_w`, `power_limit_w`, and `system_ram_used_gb/mb`; the backend exposes different keys (or null). Missing values fall through to the fake constants.
- `HardwareView.tsx:185` hard-codes “CUDA 12.8”; lines 201-223 render the green capability badges unconditionally.
- `StatusBar.tsx` and `Sidebar.tsx` independently fall back to `6144`, spreading the fiction across the app.

**User impact**

Operators make bad decisions about batch size, precision, memory headroom, and expected speed. The page claims capabilities the runtime does not have, which undermines every other telemetry number. On a shared/remote machine this is operationally dangerous.

**Fix**

1. Delete all NVIDIA/VRAM/power fallback constants. Represent unknown as `—` / “Unavailable”, not a plausible number.
2. Branch on `cuda_available`/`backend_type`: show **CPU backend**, **No CUDA device**, **VRAM N/A**, and a one-line explanation.
3. Map the exact backend schema (add a typed adapter; do not scatter `??` fallbacks). Compute used RAM as `total - free` when only free is available.
4. Gate NVML/FlashAttention/Liger/Muon badges on reported capabilities; show “Not detected”/“Unavailable” otherwise.
5. Remove the static “CUDA 12.8” label; use the runtime/driver version from the API or omit it.
6. Make the sidebar/status bar use the same typed telemetry object, and test the CPU-only case explicitly.

---
### H-03 — Alert bell reports “0 events / No system alerts” while Settings shows 46 alerts

**Severity:** High  
**Area:** Alerts / global navigation  
**Evidence:** topbar bell screenshot `screenshots/topbar_dropdowns.png`; Settings alert table `screenshots/settings_alerts.png` shows 46 alerts and 46 blank timestamps.

**What is broken**

The topbar bell is seeded only from alerts received during the current WebSocket session. After a reload, it starts empty and never hydrates from the persisted alert history. The Settings page simultaneously lists 46 alerts. The count and the history are two different truths.

**Reproduce**

1. Open **Settings** and note the alert history count (46 in the test session).
2. Click the bell in the topbar.
3. It says **0 events** and **No system alerts.**
4. Reload the app and repeat: still 0.

**Why it happens**

- `frontend/src/components/layout/Topbar.tsx:213-266` renders `recentAlerts` from the WebSocket singleton only.
- There is no initial `api.getAlerts()` fetch and no hydration of the WebSocket alert buffer.
- `SettingsView` fetches `/api/alerts` independently, so the two surfaces diverge.

**User impact**

Loss-spike, gradient, and system warnings are missed unless the user opens Settings. The bell looks broken and the “0” is actively misleading during a failed run.

**Fix**

1. On app mount, fetch the persisted alerts (or a lightweight summary) and seed the bell/buffer.
2. Track unread state separately from the live feed; mark read when the panel opens.
3. Link **View all** to Settings → Alerts; keep the bell count consistent with that list.
4. Add an empty state that distinguishes “no alerts yet” from “failed to load”.

---

### H-04 — Ctrl+K is advertised but does nothing

**Severity:** High  
**Area:** Global keyboard UX  
**Evidence:** topbar placeholder includes `Ctrl+K`; pressing Ctrl+K on Training, Overview, and Datasets produced no dialog (`dialogs: 0`, active element `BODY`). Clicking the search box opens the palette; pressing Ctrl+K inside the open palette closes it.

**What is broken**

The primary keyboard shortcut promised by the UI has no global handler. Keyboard-first users cannot open the command palette; the hint is false advertising.

**Reproduce**

1. From any page, press **Ctrl+K** (and **Cmd+K** on macOS).
2. Nothing opens; focus stays on the page.
3. Click the search box: the palette opens.
4. With the palette open, press Ctrl+K: it closes.

**Why it happens**

- `frontend/src/components/ui/CommandPalette.tsx:63` starts its keydown effect with `if (!isOpen) return;`, so the component only listens while already open.
- No other component registers a global Ctrl/Cmd+K shortcut.

**User impact**

Broken advertised affordance; poor keyboard accessibility; users conclude the app is unresponsive.

**Fix**

1. Register a document-level keydown listener in `AppShell`/`Topbar` (capture phase) for `(ctrlKey || metaKey) && key === "k"`, `preventDefault()`, and toggle the palette.
2. Keep the palette's internal Escape/arrow/Enter handling.
3. Ignore the shortcut while typing in inputs/textareas/contenteditable only if that is the intended product behavior; otherwise still open.
4. Add a test that dispatches the key event and asserts the dialog appears.

---

### H-05 — “Projects” is a duplicate of Experiments; its initial tab is invalid

**Severity:** High  
**Area:** Navigation / information architecture  
**Evidence:** `/projects` screenshot `screenshots/projects_duplicate.png`: breadcrumb **Workspace / Projects**, page title **EXPERIMENTS & RUNS REPOSITORY**, `Experiments (19)` — identical content to `/runs`.

**What is broken**

Projects is presented as a distinct destination but renders the Experiments view. The URL-driven `initialTab="projects"` is not in the allowed union, so it silently falls back to `experiments`. The nav has two entries for one screen, and deep links to Projects cannot be distinguished from Experiments.

**Reproduce**

1. Click **Projects** in the sidebar.
2. Observe the breadcrumb says Projects while the page title and tab say Experiments.
3. Click **Experiments**: the same table appears.
4. Change tabs; the URL remains `/projects` and a refresh resets to Experiments.

**Why it happens**

- `frontend/src/app/projects/page.tsx` renders `<RunsView initialTab="projects" />`.
- `frontend/src/features/runs/RunsView.tsx:34` allows only `experiments | checkpoints | analytics | logs | all`; lines 44-48 coerce unknown values to `experiments`.

**User impact**

Dead/duplicated navigation; users cannot tell whether Projects is a missing feature or a bug. Any future project-level organization is blocked by the fake route.

**Fix**

1. Either implement a real Projects view (grouping runs by project/workspace, project metadata, empty state) or remove the Projects nav entry.
2. If kept, add `projects` to the tab union and implement its content; do not silently coerce invalid tabs.
3. Synchronize the active tab with the URL (`/runs?tab=...`, `/projects?tab=...`) so refresh/back/forward and bookmarks work.

---

### H-06 — CPU training is pathologically slow with no warning; the displayed precision does not match the worker

**Severity:** High  
**Area:** Training performance / defaults  
**Evidence:** `screenshots/training_running.png`: step 1, **Train Loss 9.7506**, **297.93 s/step**, **1 tok/s**, **255 / 1.0k tokens**, **04:57 elapsed**; 48.5M model on CPU; UI header says `Precision: BF16`; worker reports fp32-only.

**What is broken**

Even a heavily reduced configuration is not viable on the only compute backend available. A 20-step smoke run at this rate is roughly 100 minutes; the UI offers no CPU warning, no ETA, and no recommended profile. The header displays BF16 even though the CPU worker uses float32. The actual stored defaults are much heavier than the observed run (sequence length 256, micro-batch 4, gradient accumulation 8, 10,000 steps).

**Reproduce**

1. On the CPU-only machine, open Training with the observed reduced configuration: 48.5M model, 1k tokens, micro-batch 1, sequence length 64, Muon+AdamW.
2. Start the run and wait for the first step.
3. Observe ~298 s for one step and ~1 tok/s.
4. Note `Precision: BF16` in the header while the backend reports `supported_precisions: ["fp32"]` and the worker uses float32.
5. Compare with the stored defaults (`TrainingView.tsx:201-204`: batch 4, accumulation 8, seq 256, 10,000 steps), which are substantially heavier.

**Why it happens**

- `DEFAULT_TRAINING_CONFIG` sets `deviceMode: "cuda:0"` and `precision: "bf16"`; on a CPU-only host the worker silently falls back to CPU/float32 (`training_worker.py:550-562`, `:688`).
- The UI keeps rendering the configured values, not the effective runtime device/dtype.
- No capability check or performance estimate is performed before Start.
- The default model/optimizer combination is expensive on CPU; Muon's orthogonalization is a likely major contributor, but the app does not profile or warn.

**User impact**

First-run users think the app is frozen. They stop the run (which triggers C-02), lose progress, and may conclude the product does not work. The BF16 label is a correctness issue for anyone reasoning about memory/precision.

**Fix**

1. On load, detect the backend and select CPU-safe defaults (e.g., smaller model/sequence/batch, AdamW, fp32) or require an explicit “I understand this will be slow” confirmation.
2. Show effective device, dtype, and a rough ETA after the first step; never show BF16 when the worker is fp32.
3. Add a **CPU profile** preset and a short explanation (expected tok/s, memory, time).
4. Benchmark/profile the first step; if Muon dominates, document/switch the CPU default to AdamW.
5. Make Stop safe before encouraging long CPU runs (see C-02).

---

### H-07 — Run “Started At” and alert “Timestamp” columns are always blank

**Severity:** High  
**Area:** History / auditability  
**Evidence:** `/projects` shows `STARTED AT` as `—` on every one of 19 rows; Settings shows `TIMESTAMP` as `—` on all 46 alerts; API returns `created_at` (runs) and numeric `timestamp` (alerts).

**What is broken**

Two independent key mismatches make the audit columns useless. Users cannot order, correlate, or investigate runs and alerts by time. Sorting by the blank column is meaningless.

**Reproduce**

1. Open **Projects/Experiments**; every `STARTED AT` cell is `—`.
2. Open **Settings → Alerts**; every `TIMESTAMP` cell is `—`.
3. Compare with the API: `/api/runs` items contain `created_at`; `/api/alerts` items contain `timestamp` (e.g., `1795640682.5292132`).

**Why it happens**

- `frontend/src/services/api.ts:142-152` maps `created_at` to `started_at` only in the Tauri branch; the web branch at line 157 returns the raw `/api/runs` payload, which has no `started_at`.
- `RunsView.tsx:312-316` binds the column to `started_at` without a fallback.
- `SettingsView.tsx:251-258` binds alerts to `created_at`, but the HTTP alert shape uses `timestamp`.

**User impact**

No temporal audit trail; incident correlation is manual or impossible; the UI looks broken on two primary screens.

**Fix**

1. Normalize API responses in one typed adapter (`started_at: raw.started_at ?? raw.created_at`; `created_at: raw.created_at ?? raw.timestamp`) for both HTTP and Tauri.
2. Use the canonical field in both tables; add a unit test with a numeric-seconds timestamp.
3. Prefer ISO strings over epoch seconds in the API, or make the formatter explicit at the boundary.

---

### H-08 — Tokenizer Inspector reports 0 characters and no compression ratio

**Severity:** High  
**Area:** Datasets / tokenizer analysis  
**Evidence:** after inspecting a sample, the panel showed **Characters: 0** and **Compression: —** while **Tokens: 32**; the backend returns `char_count`, not `character_count`.

**What is broken**

The inspector contradicts itself: 32 tokens from 0 characters is impossible. Compression is never displayed because the backend does not return `compression_ratio`.

**Reproduce**

1. Open **Datasets**.
2. Paste/select sample text and run **Inspect**/tokenizer analysis.
3. Observe `Tokens: 32`, `Characters: 0`, `Compression: —`.

**Why it happens**

- `src/datasets/analyzer.py:203` returns `"char_count": len(text)`.
- `frontend/src/features/datasets/DatasetsView.tsx:771-772` reads `result.character_count` and `result.compression_ratio`.

**User impact**

The inspector cannot be used to judge tokenizer efficiency or dataset size; it looks broken and reduces confidence in token counts used for training budgets.

**Fix**

1. Read `char_count` (or rename the backend field consistently).
2. Compute `compression_ratio = char_count / token_count` in the backend or UI; label the unit (chars/token).
3. Add a contract test for the inspector response shape.

---

## 5. Medium-severity findings

### M-01 — Status bar keeps stale step/loss after a stop and can say PHASE: IDLE while a run is active

**Severity:** Medium  
**Area:** Global status / state consistency  
**Evidence:** after stopping `run_b90fa1ed48e5`, the bottom bar still showed `RUN: run_b90fa1ed48e5  PHASE: PRETRAIN  STEP: 1  LOSS: 9.7506`; after a reload while the header said RUNNING, the bar showed `PHASE: IDLE`.

**What is broken**

The status bar treats the last metric as the source of truth even after a terminal state, and its phase fallback is `IDLE` when the latest metric lacks a phase. It therefore reports live-looking numbers for a stopped run and an idle phase for a running one.

**Reproduce**

1. Run training until step 1 metrics appear.
2. Stop the run and wait for the state to become STOPPED/IDLE.
3. Observe the bottom bar still showing step 1, loss 9.7506, and 1 tok/s.
4. Reload while the run is RUNNING: the header says RUNNING but the bar can say PHASE: IDLE until a metric with phase arrives.

**Why it happens**

- `frontend/src/components/layout/StatusBar.tsx:15-20` derives run/step/tokens/loss/phase from `latestMetric` first, then falls back to status only when the metric is null.
- The WebSocket metric buffer is not cleared on `RUN_STOPPED`/`RUN_FAILED`/`RUN_COMPLETED`.
- The backend status payload may omit `phase`; the bar defaults to `IDLE` instead of the run state.

**User impact**

Contradictory live telemetry; users cannot tell whether training is still running or what phase it is in.

**Fix**

1. On terminal states, clear the metric buffer and show `STOPPED`/`FAILED`/`COMPLETED` with the final values, not “live” values.
2. Prefer the status API for run ID/state/phase; use metrics only for step/tokens/loss.
3. If phase is unknown, show `—` or the run state, never `IDLE` while RUNNING.

---

### M-02 — Dataset details modal is not a dialog, cannot be dismissed with Escape/backdrop, and has an unlabeled close button

**Severity:** Medium  
**Area:** Accessibility / modal behavior  
**Evidence:** `screenshots/dataset_modal.png`; DOM has no `role="dialog"`/`aria-modal`; Escape and backdrop click do not close; only Close/✕ works; ✕ has no accessible name; focus is not trapped and is not restored.

**What is broken**

The modal violates standard dialog behavior and keyboard expectations. Screen-reader users are not told a dialog opened; keyboard users can tab into the page behind it; Escape does nothing.

**Reproduce**

1. Open **Datasets** and click **Inspect** on a dataset.
2. Press **Escape** → nothing.
3. Click the dimmed backdrop → nothing.
4. Tab repeatedly → focus reaches controls behind the modal.
5. Inspect the DOM → no dialog role; the ✕ button has no label.

**Why it happens**

- `DatasetsView.tsx:795-838` is a hand-rolled fixed overlay with no dialog semantics, no keydown handler, no backdrop `onMouseDown`, no focus management, and an unlabeled `✕` (`:802-807`).

**User impact**

Keyboard and assistive-technology users can get stuck or lose context; the modal feels broken compared with the rest of the app.

**Fix**

1. Use the shared accessible Dialog/Modal component (role, `aria-modal`, labelled title, focus trap, focus restore, Escape, backdrop close).
2. Add `aria-label="Close dataset details"` to ✕.
3. Prevent background scroll while open.

---

### M-03 — Topbar dropdowns can be open at the same time, overlap, and ignore outside clicks

**Severity:** Medium  
**Area:** Topbar / overlays  
**Evidence:** `screenshots/topbar_dropdowns.png`: Alerts and Workspace panels are both open; the workspace panel covers the alerts panel; clicking outside did not close either.

**What is broken**

The two popovers are independent booleans with no mutual exclusion and no outside-click/Escape handling. The result is stacked, overlapping panels that can only be closed by toggling their trigger.

**Reproduce**

1. Click the bell; the alerts panel opens.
2. Click the workspace selector; the workspace panel opens on top of the alerts panel.
3. Click elsewhere on the page; both remain open.
4. Press Escape; neither closes.

**Why it happens**

- `Topbar.tsx:213-340` manages separate `alertsOpen`/`workspaceOpen` state; there is no shared popover controller and no document `mousedown`/`keydown` listener.

**User impact**

Obscured content, accidental interactions, and a cluttered topbar; the alerts panel is effectively unusable while the workspace menu is open.

**Fix**

1. Use one `openMenu` state (or a popover group) so opening one closes the other.
2. Add outside-click and Escape handling; return focus to the trigger.
3. Anchor panels so they do not cover each other; add `aria-expanded`/`aria-haspopup`.

---

### M-04 — Light theme leaves plugin cards as fixed dark blocks with low-contrast text

**Severity:** Medium  
**Area:** Theming / readability  
**Evidence:** `screenshots/light_theme_plugins.png`: the page is light, but plugin cards remain `#1F1F1F`/`#1B1B1B` with muted gray text; the cards read as black rectangles and descriptions/authors are hard to read.

**What is broken**

The light theme does not cover plugin cards (and likely other hard-coded dark surfaces). Text colors are tuned for dark backgrounds, so contrast and visual hierarchy break in light mode.

**Reproduce**

1. Toggle the theme to light.
2. Open **Settings → Plugins** and scroll to the plugin cards.
3. Observe black cards on a light page and low-contrast gray text.

**Why it happens**

- `SettingsView.tsx:486-509` uses hard-coded `bg-[#1F1F1F]`/`bg-[#1B1B1B]`, `text-[#F2F2F2]`, `text-[#A3A3A3]`, and `text-[#525252]` instead of theme tokens.

**User impact**

Readability and visual consistency; users in light mode may not be able to read plugin descriptions.

**Fix**

1. Replace hard-coded surfaces/text with theme tokens (`bg-card`, `text-foreground`, `text-muted-foreground`).
2. Add a light/dark visual regression check for Settings cards.
3. Verify contrast (WCAG AA) in both themes.

---

### M-05 — A dataset whose file is missing remains listed and selectable; Quality/Training fail later

**Severity:** Medium  
**Area:** Dataset integrity  
**Evidence:** dataset `q_repro` (1 row, 14 tokens) is listed as Uploaded, but **Quality** returns “Dataset file not found”; training with it would fail at worker time. The file is absent from the uploads directory.

**What is broken**

The dataset list reflects a database row, not the actual file. A stale record can be inspected and selected; failures surface only when an operation touches the file. This is partly a test artifact (created during upload/delete probing), but the app has no integrity check to prevent the state.

**Reproduce**

1. Create/upload a dataset, then remove its backing file from the uploads directory (simulating a moved/deleted file or partial upload).
2. Reload **Datasets**; the row still appears as a valid dataset.
3. Click **Quality**; it reports “Dataset file not found”.
4. Select it in Training; the run fails at start.

**Why it happens**

- The list/detail path trusts `file_path` from the DB without `exists()`/size validation.
- Failed validation does not mark the dataset as stale/error or remove it from the usable set.

**User impact**

Confusing late failures; users cannot distinguish a deleted file from a code bug; training can be started on unusable data.

**Fix**

1. On list/load, check file existence and size; expose a `status: ready | missing | error` field with a clear badge.
2. Disable Inspect/Quality/Tokenize/Training for missing datasets; offer **Locate file** / **Remove record**.
3. Make dataset deletion remove the record only after the file is gone (or mark it tombstoned).
4. Surface the reason in a row tooltip and the run preflight.

---

### M-06 — Export/Save actions are enabled with zero files/checkpoints and fail only after the click

**Severity:** Medium  
**Area:** Models / save flow  
**Evidence:** `screenshots/models_export.png`: both saved models show **FILES 0**, yet every export button (four per model) is enabled; clicking one produced a red **“Export failed: 404”** banner. Save Model allows “Best checkpoint” with 0 checkpoints and returns a backend error banner.

**What is broken**

The UI offers impossible actions. Buttons are disabled only while an export is in flight, not when the model has no checkpoint files. The user has to click to discover there is nothing to export.

**Reproduce**

1. Open **Models**; note `FILES 0` on a saved model.
2. Click **llama.cpp Q8_0** (or any export).
3. A red `Export failed` banner appears (404/no file).
4. Open **Save Model** from a run with no checkpoints; Save is available and fails server-side.

**Why it happens**

- `ModelsView.tsx:139-156` disables export buttons only when `exporting !== null`; `model.files.length` is not part of the disabled condition.
- The save dialog does not require at least one checkpoint before enabling Save.

**User impact**

Unnecessary errors, wasted clicks, and reduced trust in the action bar; users may think exports are broken rather than empty.

**Fix**

1. Disable exports when `model.files.length === 0`; show “No checkpoint files — train or import first” with a tooltip.
2. Disable Save when the checkpoint list is empty; explain why.
3. Add a server-side preflight that returns a structured 409/422, and still show a friendly inline error.

---
### M-07 — Compare results render below the fold with no scroll or loading cue, so the action appears dead

**Severity:** Medium  
**Area:** Runs / compare  
**Evidence:** selecting two runs and clicking **Compare (2)** produced no visible change at the current scroll position; the comparison panel and chart were rendered below the table, outside the viewport.

**What is broken**

The Compare action works, but the result is inserted below the run table without scrolling to it or showing an in-place loading/progress state. Users see nothing happen and click again or abandon the feature.

**Reproduce**

1. Open **Experiments** and select two runs.
2. Click **Compare (2)**.
3. Stay at the current scroll position: no visible result, no spinner.
4. Scroll down: the comparison panel/chart is there.

**Why it happens**

- `RunsView.tsx` renders the comparison panel after the table (~lines 732-850) and does not call `scrollIntoView` or move focus when compare starts.

**User impact**

The compare feature looks broken; users may not discover the result, and repeated clicks waste time.

**Fix**

1. On Compare, scroll the result container into view and focus its heading (or use a side drawer).
2. Show an inline skeleton/spinner while metrics load.
3. Put a one-line summary above the table, with details below.
4. If only one run has data, show a clear empty state rather than a single-point chart.

---

### M-08 — Logs page has the wrong breadcrumb, shows only Tauri startup lines, and omits worker errors

**Severity:** Medium  
**Area:** Logs / diagnosability  
**Evidence:** `screenshots/logs_page.png`: breadcrumb **Workspace / Overview** on `/logs`; only 8 Tauri startup lines; no worker stdout/stderr; filter counts 0; Windows paths rendered with doubled backslashes.

**What is broken**

The page that users are expected to use for debugging does not contain the worker traceback that explains a failed run. The title/breadcrumb is wrong, and the empty/error filters imply there are no errors when the relevant errors are simply not ingested.

**Reproduce**

1. Trigger a failed run (C-01/H-01).
2. Open **Logs**.
3. The page shows startup lines and no `FileNotFoundError`/`RUN_FAILED` reason.
4. Observe the breadcrumb says Overview; `/logs` is not in the topbar title map.

**Why it happens**

- `Topbar.tsx:28-41` `TITLES` has no `/logs` entry.
- `LogsView.tsx:46-68` polls `/api/logs`.
- `server.py:1971-2026` reads `tauri_debug.log`/`tauri_debug.prev.log`; worker stderr is not part of that file.
- Paths are escaped without normalizing separators, producing `D:\\proiecte\\...`.

**User impact**

Users cannot diagnose failures from the UI; support has to ask for terminal output. The page gives false reassurance (“0 errors”) while the actual error is elsewhere.

**Fix**

1. Add `/logs` to `TITLES` and the correct breadcrumb.
2. Capture worker stdout/stderr into a structured log file (or ring buffer) tagged with run ID, and expose `?run_id=` filtering.
3. Add a **View run logs** action on failed runs.
4. Normalize paths for display; distinguish “no entries” from “source unavailable”.
5. Add severity/source filters that reflect the real sources (worker, API, Tauri, database).

---

### M-09 — Command palette “Hardware Telemetry” goes to a settings tab that does not exist

**Severity:** Medium  
**Area:** Command palette / navigation  
**Evidence:** `frontend/src/components/ui/CommandPalette.tsx:45` routes to `/settings?tab=hardware`; `SettingsView` never reads `tab`, so it lands at the top of Settings; a dedicated `/hardware` page exists.

**What is broken**

The command promises Hardware Telemetry but delivers the general Settings page. The query parameter is ignored rather than rejected, so the failure is silent.

**Reproduce**

1. Open the command palette (click the search box, since Ctrl+K is broken).
2. Search **Hardware Telemetry** and press Enter.
3. Observe `/settings?tab=hardware` and the top of Settings; no hardware content.

**Why it happens**

- The palette path is stale; `SettingsView` has no `useSearchParams` handling for `tab`.

**User impact**

Dead command; users cannot reach hardware telemetry from the palette, and stale query URLs look broken.

**Fix**

1. Change the command path to `/hardware`.
2. If tab deep links are intended, implement them in Settings and validate unknown tabs.
3. Add a test that every palette path resolves to a real page/tab.

---

### M-10 — Form controls lack programmatic labels; screen readers announce bare inputs

**Severity:** Medium  
**Area:** Accessibility  
**Evidence:** DOM scan on Training found 14 visible controls (13 numeric inputs + 1 checkbox) with no `aria-label`, `aria-labelledby`, or `<label for>`; Datasets' **Clean on import** checkbox has the same issue.

**What is broken**

Visual labels are adjacent text, not associated labels. A screen reader announces “spin button, 20” without the parameter name; the checkbox is announced without its purpose. This affects the primary training configuration form.

**Reproduce**

1. Open **Training**.
2. Run an accessibility/DOM scan or inspect the numeric inputs (Total Steps, AdamW LR, Muon LR, Grad Clip, Warmup, etc.).
3. None has `id` + `<label htmlFor>`/`aria-label`.
4. Repeat on Datasets → **Clean on import**.

**Why it happens**

- The inputs are composed as flex rows with `<span>`/`<div>` labels; no `htmlFor`/`id` or ARIA attributes.

**User impact**

Keyboard/screen-reader users cannot reliably identify or change parameters; WCAG 1.3.1/4.1.2 failures.

**Fix**

1. Give every input a stable `id` and a `<label htmlFor>`; keep the visual layout with CSS.
2. For composite controls, use `aria-labelledby`/`aria-describedby` for help/error text.
3. Add checkbox labels and `aria-checked` where custom controls are used.
4. Run axe or Playwright accessibility checks in CI for the main forms.

---

### M-11 — Runs tabs are local-only; refresh/back/forward and sidebar highlighting disagree with the URL

**Severity:** Medium  
**Area:** Runs / navigation state  
**Evidence:** by code inspection, `RunsView` keeps the active tab in local state; `/runs`, `/projects`, `/analytics` and `/checkpoints` do not encode the active tab, so a refresh returns to the route's `initialTab` and the sidebar still highlights the route rather than the visible tab. (`/logs` is a separate `LogsView`, not a Runs tab.)

**What is broken**

After switching from Experiments to Analytics (or Checkpoints) inside the Runs view, the URL does not change. Refreshing loses the selection; sharing/bookmarking the view is impossible; the sidebar and breadcrumb can describe a different tab than the content.

**Reproduce**

1. Open **Experiments** and switch to **Analytics**.
2. Observe the URL is still `/runs` (or `/projects`); the sidebar still highlights Experiments.
3. Refresh: the page returns to Experiments.

**Why it happens**

- `RunsView.tsx` uses local `activeTab` state seeded from `initialTab`; it does not call the router on tab change, and there is no `?tab=` read.

**User impact**

Navigation state is lost; deep links and back/forward are unreliable; users cannot bookmark a specific analysis view.

**Fix**

1. Treat the tab as a URL segment or query param (`/runs/analytics`, `/runs?tab=analytics`).
2. Derive `activeTab` from `useSearchParams`/route params and update with `router.replace`/`push`.
3. Highlight the active tab, not just the route, in the sidebar/breadcrumb.

---

### M-12 — Hyperparameter sweeps were unavailable in the packaged desktop app by design

**Severity:** Medium  
**Area:** Desktop feature parity  
**Evidence (at audit time):** SweepsPanel.tsx:23 set offline = isTauri() and lines 111-115 displayed “Hyperparameter sweeps need the local Python dashboard (port 8081). The desktop shell does not start it yet.”

**Status (post-audit): Fixed.** Hyperparameter sweeps now run natively in the desktop app. src-tauri/src/sweeps.rs expands the grid, starts one trial at a time through WorkerSupervisor, records validation loss from SQLite, applies early-stop pruning, persists state in sweeps/sweeps.json, and recovers interrupted sweeps on restart. The Tauri commands are list_sweeps, get_sweep, create_sweep, start_sweep, stop_sweep, and delete_sweep; api.ts routes them through invoke() when isTauri() is true. The panel now polls, creates, starts, stops, and deletes without the Python HTTP dashboard. This pass was verified with cargo check, compilation of the Rust unit tests, the frontend production build, and the Python sweep/unit suites; the packaged desktop app was not re-launched.

**What was broken**

A visible Training feature is disabled in the primary packaged distribution. Browser/dev builds can use it; Tauri users cannot. This was confirmed by code inspection, not by launching the packaged app in this session.

**Reproduce**

1. Build/run the Tauri desktop app.
2. Open **Training → Sweeps**.
3. The panel shows the “desktop shell does not start it yet” message and no controls.

**Why it happens**

- The desktop shell does not start/bundle the Python dashboard, and the frontend deliberately disables the feature when `isTauri()`.

**User impact**

Feature parity gap (at audit time); desktop users could not run sweeps even though the UI advertised them. Documentation did not make this clear.

**Original recommended fix**

1. Bundle/start the Python control plane as a Tauri sidecar, or expose sweeps through Rust commands. **Implemented:** native Rust sweep coordinator and Tauri commands.
2. Until then, hide the Sweeps tab in Tauri or link to clear setup instructions; do not show a disabled feature without context.
3. Add a desktop smoke test that asserts the intended feature set.

---

## 6. Low-severity findings

### L-01 — Dataset size is always blank due to a field-name mismatch; identifiers are clipped without a tooltip

**Severity:** Low  
**Area:** Datasets / table readability  
**Evidence:** `GET /api/datasets` returns `file_size_bytes: 64` for `q_repro`, but the details modal shows **Size: —**; dataset IDs are truncated under the name with no title/tooltip.

**What is broken**

The Size field never renders because the UI reads a field the API does not return (`size_mb` instead of `file_size_bytes`). A truthiness check would also hide a legitimate `0` size. Users with similarly named datasets cannot distinguish clipped IDs.

**Reproduce**

1. Open **Datasets** and inspect any dataset; note `Size: —`.
2. Compare with the API item's `file_size_bytes` (64 for `q_repro`).
3. Hover/truncate a long dataset ID: no full-value tooltip.

**Why it happens**

- `DatasetsView.tsx:821` reads `selectedDataset.size_mb`; the API field is `file_size_bytes`.
- The same expression uses a truthiness check (`size_mb ? ... : "—"`).
- The ID/name cells use `truncate` without a `title` attribute.

**User impact**

Minor confusion about whether a file is valid; harder dataset identification.

**Fix**

1. Use a `formatBytes` helper from `file_size_bytes` (fallback `size_mb`); render `0 B` when appropriate.
2. Add `title={dataset.id}` and consider a copy button for IDs.

---

### L-02 — Network Studio uses blocking native `alert`/`prompt` and clips its save-status badge

**Severity:** Low  
**Area:** Network Studio / feedback  
**Evidence:** save errors call `alert("Save error: ...")`; clone uses `prompt("Clone network as...")`; the save-status badge in the header is clipped by its container.

**What is broken**

Native browser dialogs break the app's visual language, block the editor, and cannot be styled or tested reliably. The save state is partially hidden, so users cannot read it.

**Reproduce**

1. Open **Network Studio** and trigger a save error (e.g., invalid name).
2. Observe the native alert.
3. Click **Clone**; observe the native prompt.
4. Look at the header save badge: text is cut off at narrow widths.

**Why it happens**

- `NetworkStudioView.tsx:1382` and `:1389` use `alert`/`prompt`.
- The badge container at `:1524-1528` lacks enough width/`shrink-0`/truncation handling.

**User impact**

Inconsistent, blocking feedback; harder automation; users may miss the save state.

**Fix**

1. Replace `alert` with an inline error banner/toast; replace `prompt` with a small dialog input.
2. Give the save badge a stable min-width or move it to a status row; add `title` for the full text.

---

## 7. What was verified as working

These are not excuses for the findings above; they are the baseline that should be preserved while fixing.

| Flow | Result |
| --- | --- |
| Backend offline at startup | Graceful degraded UI: yellow `STATUS LINK DEGRADED`, `API Error: 500`, `TELEMETRY UNAVAILABLE`, Retry, `OFFLINE` badges; no infinite spinners or crash (`screenshots/overview_offline.png`). |
| Dataset upload → clean → tokenize → inspect → delete | Worked end to end for a real JSONL; cleanup updated counts; delete required confirmation. |
| Dataset delete / training stop confirmations | Clear destructive-action dialogs with explicit labels. |
| Settings persistence | Changing VRAM budget persisted across navigation/reload. |
| Network Studio save/clone/deploy | Save worked; clone produced a copy; “Deploy to Training” navigated with the network ID, and the Training form's query handling was verified in code. |
| Evaluation generation | Prompt entered, generation completed, output and timing displayed. |
| Run charts/analytics | Charts rendered and run metrics loaded (after data existed). |
| Normal navigation | No uncaught exception, blank screen, or hard freeze during the tested routes. |
| Theme toggle | Switched correctly; only the hard-coded plugin cards broke (M-04). |

---

## 8. Reproduction matrix

| # | Flow | Result | Finding |
| --- | --- | --- | --- |
| 1 | Load dashboard / WebSocket telemetry | Pass | — |
| 2 | Start training in non-default workspace | **Fail** | C-01 |
| 3 | Start training with missing dataset file | **Fail silently** | H-01 |
| 4 | Stop a long-step run | **Data loss / phantom run** | C-02 |
| 5 | Open Projects vs Experiments | **Duplicate** | H-05 |
| 6 | Ctrl+K from any page | **No-op** | H-04 |
| 7 | Alerts bell after reload | **0 vs 46** | H-03 |
| 8 | Hardware page on CPU-only host | **Fabricated** | H-02 |
| 9 | Runs Started At column | **All —** | H-07 |
| 10 | Alert Timestamp column | **All —** | H-07 |
| 11 | Tokenizer inspector | **0 chars** | H-08 |
| 12 | CPU training performance | **~298 s/step, no warning** | H-06 |
| 13 | Status bar after stop | **Stale metrics** | M-01 |
| 14 | Dataset details modal keyboard/backdrop | **No close** | M-02 |
| 15 | Topbar alerts + workspace menus | **Overlap/stick** | M-03 |
| 16 | Light theme plugin cards | **Low contrast** | M-04 |
| 17 | Missing dataset file | **Listed/selectable** | M-05 |
| 18 | Export with 0 files | **Enabled, 404** | M-06 |
| 19 | Compare two runs | **Below fold, looks dead** | M-07 |
| 20 | Logs after a failed run | **No error** | M-08 |
| 21 | Palette → Hardware Telemetry | **Wrong destination** | M-09 |
| 22 | Training form screen reader | **Unlabeled inputs** | M-10 |
| 23 | Runs tabs + refresh | **State lost** | M-11 |
| 24 | Tauri sweeps | **Fixed — native Rust coordinator** | M-12 |
| 25 | Network Studio error/clone | **Native dialogs** | L-02 |
| 26 | Small dataset size | **—** | L-01 |

---

## 9. Recommended remediation order

### P0 — stop the bleeding (this week)

1. **C-01** dataset state/validation: placeholder + effective list + preflight + server-side validation.
2. **C-02** stop semantics: persist STOPPING, wait for graceful finalize or explicitly force with DB update, reconcile orphans at startup.
3. **H-01** failure reason: persist it, emit it, show it, link logs.
4. **H-07** timestamps: normalize run/alert fields at the API boundary.
5. **H-02** hardware truth: remove fake fallbacks and gate badges on capabilities.

### P1 — next iteration

1. **H-03/H-04/M-03** global chrome: seed alerts, global Ctrl+K, single-popover/outside-click behavior.
2. **H-05/M-11** navigation: remove or implement Projects; URL-sync Runs tabs.
3. **H-08/M-08** diagnostics: tokenizer contract, worker logs with run IDs, `/logs` title.
4. **M-01/M-02/M-06** consistency/a11y: clear metrics on terminal state, accessible modal, disable impossible actions.
5. **H-06** CPU onboarding: detect CPU, CPU-safe preset, ETA/warning, effective dtype.

### P2 — polish

- M-04 theme tokens, M-05 dataset integrity status, M-07 compare scroll, M-09 palette path, M-10 labels, L-01/L-02. (M-12 Tauri sweep parity is now implemented.)

### Regression tests to add

- Non-default workspace: dataset dropdown never holds a foreign preset; Start disabled when invalid.
- Start → stop mid-step → DB status/totals correct; restart → no RUNNING orphan.
- Failed run exposes a reason in the run payload and UI.
- HTTP/Tauri adapters produce identical `started_at`/`created_at` shapes.
- CPU-only hardware response renders no GPU/VRAM/power values and no green capability badges.
- Ctrl+K opens the palette; Escape/outside click closes popovers; dataset modal is a real dialog.
- Native sweeps: expanding 2×2 axes creates four queued trials; completing one trial starts the next; best validation loss is persisted as {index, run_id, val_loss}; a restart marks in-flight sweeps interrupted and leaves them restartable.

---

## 10. Evidence index

### Screenshots (relative to `audit/`)

| File | Shows |
| --- | --- |
| `screenshots/training_running.png` | Step 1 at 297.93 s/step, 1 tok/s, 04:57 elapsed |
| `screenshots/hardware_fake_cuda.png` | 0/6144 MB VRAM, 80 W, CUDA 12.8, green capability badges on a CPU-only host |
| `screenshots/projects_duplicate.png` | Projects breadcrumb with Experiments content, all STARTED AT blank, phantom active run |
| `screenshots/settings_alerts.png` | 46 alerts, every TIMESTAMP blank |
| `screenshots/topbar_dropdowns.png` | Alerts and workspace popovers open together, bell says 0 events |
| `screenshots/logs_page.png` | Logs page with Overview breadcrumb and startup-only entries |
| `screenshots/light_theme_plugins.png` | Light theme with hard-coded dark plugin cards |
| `screenshots/dataset_modal.png` | Dataset details modal with unlabeled close and no dialog semantics |
| `screenshots/models_export.png` | Saved models with FILES 0 and enabled export buttons |
| `screenshots/overview_offline.png` | Graceful backend-offline state (positive baseline) |

The 1584×905 images in the folder (`training.png`, `overview.png`, `datasets.png`, `checkpoints.png`, `evaluation.png`, `network_studio.png`, `settings.png`) are from an older UI and are **not** used as evidence for this audit. The 1280×800 images listed above are from the current Next.js build.

### API/database facts used above

- `GET /api/system/status` after stop: `{"state":"IDLE","run_id":null,...}` while `/api/runs` still returned `run_b90fa1ed48e5` with `"status":"RUNNING"`, `total_steps:0`, `total_tokens:0`.
- `GET /api/runs` item for the same run: `updated_at` unchanged from creation; `config.dataset_source = "tech_wiki_ro"`; `config.workspace_id = "cataai"`.
- `GET /api/alerts` sample: `{"id":46,"timestamp":1795640682.5292132,...}`; Settings table reads `created_at`.
- Hardware response: `cuda_available:false`, `backend_type:"cpu"`, `total_vram_mb:null`, `power_limit_watts:null`, `supported_precisions:["fp32"]`, `error:"Insufficient Permissions"`.
- Dataset manager: `tech_wiki_ro` preset injected only for workspace `default` (`src/datasets/manager.py:170-197`).

### Key code references

- `frontend/src/features/training/TrainingView.tsx:190,479-480,535,539,962`
- `frontend/src/features/training/TrainingView.tsx:288-307` (network/resume query handling)
- `src/worker/worker_manager.py:191-221` (stop + reaper)
- `src/worker/training_worker.py:1881-1914` (graceful stop/finalize)
- `frontend/src/services/api.ts:142-157` (run normalization split)
- `frontend/src/features/runs/RunsView.tsx:34-48,312-316`
- `frontend/src/features/settings/SettingsView.tsx:251-258`
- `frontend/src/features/hardware/HardwareView.tsx:25-42,185,201-223`
- `frontend/src/components/layout/Topbar.tsx:28-41,213-340`
- `frontend/src/components/ui/CommandPalette.tsx:45,63`
- `frontend/src/components/layout/StatusBar.tsx:15-20`
- `frontend/src/features/datasets/DatasetsView.tsx:771-772,795-838,821`
- `src/datasets/analyzer.py:203`
- `src/dashboard/server.py:92-118,1937-1968,1971-2026`
- `frontend/src/features/models/ModelsView.tsx:139-156`
- `frontend/src/features/training/SweepsPanel.tsx` (native polling and controls)
- `src-tauri/src/sweeps.rs` (native grid expansion, sequential coordinator, persistence)
- `src-tauri/src/database.rs` (run summary/latest metric/latest validation lookups)
- `frontend/src/services/api.ts` (Tauri sweep command adapter)

---

## 11. Limitations and honesty notes

- **Tauri packaged app was not launched.** The native sweep coordinator was compiled and its unit tests were compiled, but this environment could not execute the Tauri-linked Rust test binary (Windows loader entrypoint failure) and did not exercise the packaged desktop UI end-to-end. Findings reproduced in the web dashboard may behave differently in the desktop shell; the underlying API/DB bugs (C-01, C-02, H-01, H-07, H-08) are shared.
- **No GPU.** H-02/H-06 describe the CPU-only environment. The hard-coded fallbacks are still wrong on any machine that lacks a GPU or lacks permission to read NVML; a GPU machine should be tested separately.
- **One long run only.** The 297.93 s/step figure is the first step of the 48.5M model on this CPU; later steps may be faster. The conclusion is that the default is unusably slow without warning, not that every step has that exact duration.
- **Some test data is synthetic.** `q_repro` and `audit_sample` were created during the audit. `q_repro` is a stale record used to demonstrate M-05; it is not production data. `run_b90fa1ed48e5` is the stop test case and remains in the DB as evidence.
- **Prior audit docs exist.** `audit/FULL_AUDIT_REPORT.md` and related files contain earlier findings and “fixed” claims. This report is based on the current running build; where behavior contradicts a prior “fixed” claim, the live behavior wins. No prior report was edited.

---

*End of report.*