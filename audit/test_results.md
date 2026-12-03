# Test Results

All commands were executed in `D:\proiecte\CataAI Ultra` on Windows with the project's `.venv`.
"Not executed" items are listed explicitly at the end; nothing below is inferred.

## 0.1.3 release verification (2026-12-03)

| Check | Command | Result |
| --- | --- | --- |
| Frontend production build | `TAURI_BUILD=true npm run build` | succeeded; 19 static routes |
| Frontend lint | `npm run lint` | 0 errors, 11 pre-existing warnings |
| Windows NSIS installer | `tauri build --bundles nsis` | **NeuralFoundry_0.1.3_x64-setup.exe** (39,990,051 bytes); SHA-256 `aee50999a0f95ea7e6ec12f84abfd0202d4cbba56e7170a8b14752a1dd1c0214` |
| Updater signature | minisign verification against the public key in `tauri.conf.json` | signature valid; trusted comment contains `version:0.1.3` |
| Installer payload | `scripts/verify_installer.ps1` | `Installer payload OK` |
| Installed-app smoke test | silent NSIS install to `D:\Aplicatii\NeuralFoundry`, launch, open Settings | version `0.1.3`; **Application Updates** runs a native check; friendly message shown while no manifest is published |

**Not executed for 0.1.3:** a live update from 0.1.2, a clean-VM install, and the Rust test binaries (they fail to start on this host with `STATUS_ENTRYPOINT_NOT_FOUND`). The installed-app check is on the development machine.

## 0.1.2 release verification (2026-12-01)

| Check | Command | Result |
| --- | --- | --- |
| Python, full suite | `.venv\Scripts\python.exe -m pytest -q` | **434 passed**, 0 failed (432 + 2 Alpaca/SFT regression tests) |
| Frontend unit tests | `npm test` (Vitest) | **18 passed** in 7 files |
| Rust tests | `.\scripts\test_rust.ps1 --quiet` | **7 passed**, 0 failed (5 unit + 2 integration) |
| Frontend production build | `TAURI_BUILD=true npm run build` | succeeded; 19 static routes, including the web manifest |
| Windows NSIS installer | `tauri build --bundles nsis` | **NeuralFoundry_0.1.2_x64-setup.exe** (38,402,216 bytes); SHA-256 `f0fa422b11ddfaeea0410e5b945201a8bec7e792ae0ceda7e939d50d4a6c2622` |
| Installed-app smoke test | silent NSIS install to `%TEMP%`, launch with CDP | process stayed alive; page title `NeuralFoundry — Neural Research Workstation`; data resolved under `<install>\data`; staged `custom_loader.py` hash matched the workspace |
| Notification path | Tauri `test_notification` against the packaged runtime layout | Discord test returned `true` with an empty error list; helper used the supervisor-resolved Python, `PYTHONPATH`, data and checkpoint roots |
| Dataset regression | `pytest tests/unit/test_remediation_m2.py -q` | **6 passed**, covering upload-vs-preset precedence and top-level Alpaca JSON array masking |

**Not executed for 0.1.2:** a clean-VM install and a full training run on the packaged runtime. The installer was smoke-tested on the development machine.

## 1. Python unit suite

```
.venv\Scripts\python.exe -m pytest tests\unit -q -p no:cacheprovider
```

Result: **142 passed, 0 failed** (exit 0), run again after the final CORS/security change.
Includes the 8 new audit regression tests in `tests/unit/test_audit_regressions.py` (unsafe-pickle
refusal, plain tensor load, interval parsing, `final_loss` persistence, legacy-schema migration, dataset
preset resolution, orphan checkpoint cleanup, missing entry handling).

## 2. HTTP API suite

```
.venv\Scripts\python.exe -m pytest tests\test_api_endpoints.py -q -p no:cacheprovider
```

Result: **18 passed, 0 failed** (exit 0). This suite boots the real aiohttp `create_app()` and covers the
index, status, hardware, checkpoints, pipelines, scheduler curve, plus seven new security tests:
localhost origin reflected; foreign origin cannot POST (403); foreign origin GET has no CORS header;
foreign `Host` rejected (403); IPv6 loopback accepted; `Origin: null` gets no CORS header and cannot
POST (403).

Note: the suite creates temporary databases and loopback sockets, so on this host it must run outside
the file sandbox — a workspace-only run fails at collection with `unable to open database file`.

## 3. Remaining backend suites

```
.venv\Scripts\python.exe -m pytest tests\test_frontend_integration.py tests\test_network_studio.py tests\test_v2_features.py -q -p no:cacheprovider
```

Result: **58 passed, 0 failed** (exit 0). Covers the frontend/backend contract, Network Studio
validation and the v2 run-state machine.

Total Python tests executed in this audit: 142 + 18 + 58 = **218**.

## 4. Worker lifecycle integration (real training, real SQLite)

```
.venv\Scripts\python.exe tests\integration\audit_worker_lifecycle.py
```

Result: **18/18 checks passed**, three independent worker processes:

| Session | Scenario | Observed |
| --- | --- | --- |
| 1 | start, stream 4 steps, graceful stop | exit 0 in 7.9 s; `RUN_STOPPED`; row `STOPPED`; `final_loss` persisted; step matches last metric; exactly 1 resumable snapshot |
| 2 | resume from that snapshot | exit 0 in 9.8 s; first step > stop step; validation fired; run `COMPLETED` |
| 3 | resume from a truncated checkpoint | exit 0 in 6.9 s; `RUN_FAILED`; row `FAILED`; `CHECKPOINT_LOAD_FAILED` alert; **0** training steps executed |

Session 3 is the regression that matters most: before the fix the worker silently trained from random
weights and reported success.

## 5. Throughput benchmark

```
.venv\Scripts\python.exe tests\integration\audit_worker_benchmark.py 120
```

```
steps: 120 (warm 115) in 18.6s wall
step_time_ms: median 48.36  min 45.64  max 96.50
tokens_per_sec: median 10546.6  max 11175.0
tflops_estimate: median 0.119
vram_peak_gb: 0.11
final_loss: 0.1245
trainable_parameters: 1876736
```

A previous run produced 47.97 ms, 10,632.6 tokens/s, 0.120 TFLOPs, final loss 0.1157 — consistent within
~1 %. Details and caveats in `performance_audit.md`.

## 6. Frontend

```
cd frontend; npx tsc --noEmit --incremental false   → exit 0
cd frontend; npx next build                         → exit 0, 16 routes compiled/prerendered
```

No frontend test runner is configured (AUD-027), so type checking plus a production build are the
available automated gates. Both pass with the final code.

## 7. Desktop shell (Rust)

```
cargo check --offline   → Finished dev profile in 24.66s
cargo build --offline   → Finished dev profile in 17.66s, debug binary produced
cargo build --offline   → Finished dev profile in 7.48s (incremental, after the final stdin-lock fix)
```

Startup smoke test (production DB **copied** to a temp directory, `LLMMAKER_PROJECT_ROOT` pointed there):

```
[TRACE] Resolved project root: "\\?\C:\Users\Cata\AppData\Local\Temp\llmmaker-rust-smoke"
[TRACE] Initializing DatabaseManager at \\?\...\studio.db...
[TRACE] Recovered 12 stale run(s) from a previous session
[TRACE] WorkerSupervisor initialized: project_root=..., python_path="python", db_path=...
```

The seeded `RUNNING` row (`run_1795506751`) became `STOPPED`; the application stayed alive until
terminated. No user database was modified.

## 8. HTTP server smoke test (live process)

`dashboard.py --port 8123`, then:

| Endpoint | Result |
| --- | --- |
| `GET /api/system/status` | 200, `state=IDLE`, active network `general_causal_48m` |
| `GET /api/runs` | 200, `[]` |
| `GET /api/checkpoints` | 200, `[]` |
| `GET /api/networks` | 200, 3,666 bytes, presets listed |
| `GET /api/datasets` | 200, `[]` |
| `GET /api/dataset_info` | 200, `exists=true` for the legacy preset path |

The server was stopped afterwards; no runs, metrics or settings were written to the browser database.

Re-run after the final CORS/Host changes (port 8124): the same six endpoints returned 200 and
`/api/dataset_info` still reported `exists=True`, confirming the middleware does not block ordinary
same-origin/no-`Origin` requests.

## 9. Static checks

* `ast.parse` over all 11 modified Python files → `AST OK: 11 files`.
* No TypeScript errors; no Rust warnings that block the build.
* `git status` reviewed: only intended source/test/audit files plus build artifacts.

## 10. Coverage gaps (not executed)

| Gap | Why |
| --- | --- |
| Interactive GUI walkthrough | No display automation for the Tauri webview in this environment; UI was verified by type check, build and code tracing |
| Release `tauri build` / installer | Debug build + startup smoke covered; bundling/installer not built |
| 48.5 M-parameter benchmark on a real dataset | Time/scope; the 1.9 M smoke config validates plumbing, not GPU efficiency |
| Multi-GPU / cluster training | No multi-GPU hardware available |
| macOS/Linux | Windows-only environment |
| Frontend component/e2e tests | No test runner configured (documented as AUD-027) |

## 11. Pillar 1/2 verification (schema + data safety)

Re-run after replacing the duplicated DDL with shared migrations and adding
pre-migration backups:

* `pytest tests/unit -q -p no:cacheprovider` → **150 passed** (the 8 new tests are
  in `tests/unit/test_migrations.py`: legacy upgrade, backup contents/retention,
  idempotency, fresh DB, absolute default path, safe mode, refused migration
  without a backup, refusal of a database from a newer build).
* `pytest tests/test_api_endpoints.py tests/test_frontend_integration.py tests/test_network_studio.py tests/test_v2_features.py -q` → **76 passed**.
* `cargo build --offline` (after adding the `backup` feature) → exit 0 in 22.6 s.
* Desktop smoke on a legacy DB root (`LLMMAKER_PROJECT_ROOT`): app started,
  `schema_migrations` reached 3, `final_loss`/`workspace_id` added, `run_legacy`
  (step 99) preserved, `backups/studio-1795528248.db` created before migration,
  log showed migrations 1–3.
* Python `StudioDatabase` opened the same Rust-migrated file: version 3, run
  readable, no second backup.
* `python -m compileall -q src tests` → exit 0; `npx tsc --noEmit --incremental false` → exit 0.
* Newer-schema guard (desktop): a DB stamped version 99 made the app exit with
  `FATAL: database initialization failed: ... newer than this build supports (3)`
  instead of running against an unknown schema.
* `.github/workflows/ci.yml` parses (`yaml.safe_load`, jobs: python/frontend/
  desktop) but has **not** been executed on GitHub-hosted runners.

Total Python tests now: 150 unit + 76 API/backend = **226**.
---

## 2026-11-27 verification pass

Run on Windows with `.venv` (Python 3.14, torch 2.11.0+cu128). CUDA exists on this machine but was **not used**: all runs below are CPU or static. GPU training, DDP, WDDM, and NVML checks are deferred by request.

| Check | Command | Result |
| --- | --- | --- |
| Python, full suite (includes `tests/e2e`) | `pytest -o addopts="" -q` | **414 passed**, 0 failed (412 before + 3 new regression tests, minus 1 removed) |
| Python, full suite after Checkpoints "Save model" feature | `pytest tests -rN` | **418 passed**, 0 failed (414 + 4 new tests in `tests/unit/test_save_checkpoint_model.py`) |
| Python, full suite for 0.1.1 | `python -m pytest -q` | **432 passed**, 0 failed (427 + 5 storage/phase-checkpoint tests) |
| Save-model CLI end to end (temp data dir) | `python -m src.worker.model_ops save-model --mode best|current` | both runs wrote `*_full.pt`, `*_stripped.pt`, `.sha256` sidecars and `metadata.json`; steps 42 and 77 |
| Regression file after AUD-035 | `pytest tests/unit/test_audit_regressions.py` | 11 passed |
| Frontend typecheck | `npx tsc --noEmit` | exit 0 |
| Frontend unit tests | `npx vitest run` | **18 passed** (7 files), including NumberField commit/blur, Save Model and checkpoint bulk-action tests |
| Frontend production build | `TAURI_BUILD=true npm run build` | succeeded; 14 routes exported for the desktop bundle |
| Frontend lint | `npx eslint src` | 1 error (LogsView React Compiler skip, AUD-037), 324 warnings. Before this pass: 2 errors; the `api.ts` `module` error is fixed |
| Rust compile | `cargo check` (src-tauri) | finished, no errors |
| Windows NSIS installer | `tauri build --bundles nsis`, then `scripts/verify_installer.ps1` | **LLM Maker_0.1.1_x64-setup.exe** (37,875,655 bytes); installed and launched; SHA-256 `b4a76088eb3164dbf229f0b309bc58f444fc479993fe83ac8c0265b0dea82ab2`; published unsigned at `desktop-v0.1.1` and re-downloaded from GitHub with a matching hash |
| Installed-app smoke test (0.1.1) | silent NSIS install to `%TEMP%`, launch with CDP, Continue without runtime, open Training | bundled Python detected under `<install>\resources\python`; data/checkpoints resolved under the install; Runtime Setup gate rendered; shell and Training route loaded with no console errors |
| Rust tests | `scripts/test_rust.ps1` (`cargo test`) | **6 passed**, 0 failed: 5 unit tests (secrets, sweeps, checkpoint path normalization) + 1 integration test (`data_dir`). ENV-001 fixed: `scripts/test_rust.ps1` links the Common-Controls v6 manifest that test binaries lacked. |
| HTTP contract | static script, see `api_endpoint_inventory.md` | 0 frontend calls without a route |
| IPC contract | static script | 0 `invoke` names missing from `generate_handler!` |

**Not executed (deferred or blocked):** GPU training and resume on CUDA, DDP, WDDM and NVML telemetry, the Playwright e2e suite in `frontend/e2e`, and a clean-VM install. The 0.1.1 installer was smoke-tested on the development machine, not on a fresh Windows image.