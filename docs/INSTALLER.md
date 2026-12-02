# First-run installer design

This document describes how the portable setup becomes a downloadable Windows
installer. The detection and PyTorch installation engine exists in
`installer/`; packaging is implemented by `scripts/build_installer.ps1` and
verified by `scripts/verify_installer.ps1`. The first-run wizard is wired in
`src-tauri/src/commands.rs` and `frontend/src/components/onboarding/RuntimeSetupGate.tsx`.

**Shipped status:** an Authenticode-unsigned, per-user NSIS installer builds
locally from a pinned CPython archive and SHA-256. Starting with 0.1.3 the app
has a signed in-app updater; Authenticode signing remains optional and is skipped
when no certificate is configured.

## Decision: two phases, not one NSIS script

Do not install PyTorch from the NSIS installer. A CUDA wheel is 2–3 GB, the
installer would need admin rights and a network connection before the app ever
launches, and an interrupted download can leave a half-installed app that
cannot start its own repair UI.

Split the work:

1. **OS installer** — small, unsigned by default, per-user. Installs the Tauri executable,
   the static frontend, the Python sources and a pinned standalone CPython.
2. **First-run wizard** — runs inside the app. Detects the GPU, shows the
   selected CUDA runtime and download size, installs PyTorch into an
   app-managed virtual environment, verifies CUDA, then opens the workstation.

This keeps the download small, lets the app explain driver problems, and makes
the CUDA install resumable/retryable without reinstalling the application.

## Install layout

Per-user install (`currentUser`, no UAC):

```text
<install>\
  llm-maker.exe
  resources\
    app\src\...                Python worker sources
    app\installer\...          this package
    app\requirements.txt
    python\python.exe          pinned standalone CPython 3.11

  data\                        studio.db, models, datasets, uploads, caches
  checkpoints\                 training checkpoints (Settings can move this)
  logs\                        worker and Tauri startup logs
```

The shell prefers the installation folder so the app, models and checkpoints
stay together on the drive the user chose. If that folder is not writable
(for example a read-only `Program Files` install), it falls back to
`%LOCALAPPDATA%\LLMMaker` and surfaces a warning in Settings. Use
`LLMMAKER_DATA_DIR` and `LLMMAKER_CHECKPOINTS_DIR` to override the two roots
explicitly. WebView2 itself still uses its normal per-user cache on C:.

## Tauri configuration

Bundle the interpreter and Python sources as resources; keep the venv out of
the bundle.

```json
{
  "bundle": {
    "active": true,
    "targets": ["nsis"],
    "resources": [
      "resources/**/*"
    ],
    "windows": {
      "nsis": {
        "installMode": "currentUser"
      }
    }
  }
}
```

Before `tauri build`, stage everything under `src-tauri/resources/`:

```text
src-tauri/resources/
  app/src/...              Python worker sources
  app/installer/...        this package
  app/requirements.txt
  python/python.exe        pinned standalone CPython
```

`resources` paths in `tauri.conf.json` are relative to `src-tauri/`, so the
single `resources/**/*` entry keeps the layout intact and avoids Tauri's `_up_`
prefix for paths outside the config directory. Populate `resources/python` at
build time from a pinned `python-build-standalone` CPython archive
(install-only, x86_64). Verify the archive SHA-256 in the build script; do not
download it ad hoc on the user's machine. The standalone build includes `pip`,
which the wizard uses to create the venv.

## First-run sequence

1. Tauri starts and reads
   `%LOCALAPPDATA%\LLMMaker\runtime\runtime.json`.
2. If the manifest is missing or invalid, show the setup screen instead of the
   dashboard.
3. Setup invokes the bundled interpreter with the app's resource directory as
   the working directory (or `PYTHONPATH`), so `-m installer` resolves:

   ```text
   cd %LOCALAPPDATA%\NeuralFoundry\resources\app
   ..\python\python.exe -m installer plan --json
   ```

   The result includes GPU name, driver, compute capability, free disk and the
   selected channel. Show the channel, download size and CPU fallback before
   starting.
4. On confirmation, run the install with a pipe the UI can read:

   ```text
   ..\python\python.exe -m installer install \
     --venv %LOCALAPPDATA%\LLMMaker\runtime\venv \
     --requirements requirements.txt \
     --manifest %LOCALAPPDATA%\LLMMaker\runtime\runtime.json
   ```
5. Stream stdout/stderr to the setup screen. `installer` prints each pip
   command, so the UI can show the current stage (venv, torch, requirements,
   verify).
6. On success, `runtime.json` contains:

   ```json
   {
     "schema": 1,
     "venv": "C:\\Users\\...\\LLMMaker\\runtime\\venv",
     "python": "...\\Scripts\\python.exe",
     "plan": { "channel": "cu128", "index_url": "https://download.pytorch.org/whl/cu128" },
     "hardware": { "gpus": [{ "name": "NVIDIA GeForce RTX 3060", "driver_version": "621.24" }] },
     "torch": { "torch_version": "2.11.0+cu128", "cuda_available": true }
   }
   ```
7. Start the Python worker with `runtime.python`; do not search for a system
   Python.

### UI states

| State | UI |
| --- | --- |
| No manifest | Setup wizard, preflight check |
| Plan blocked | GPU name + required driver + link to NVIDIA; buttons `Retry` and `Install CPU build` |
| Installing | Stage list, last pip line, cancel |
| Verification failed | Log tail, `Retry CUDA`, `Switch to CPU` |
| Ready | Dashboard |
| Manifest exists, venv missing | Treat as broken; offer repair |

Cancel must terminate the whole pip process tree, then remove the staging
directory. Install into `runtime\staging-<id>` and rename to `py311` only after
verification, so a crash never leaves a half-valid runtime.

## Hardware matrix

The Python engine uses these NVIDIA driver floors (Windows / Linux):

| Channel | Windows | Linux |
| --- | --- | --- |
| `cu128` | 570.65 | 570.26 |
| `cu126` | 560.94 | 560.28 |
| `cu124` | 551.61 | 550.54 |
| `cu121` | 531.14 | 530.30 |
| `cu118` | 452.39 | 450.36 |

Blackwell (compute capability 10.0+, including RTX 50 series) requires
`cu128`. If the driver is older, block and ask for a driver update rather than
downloading a CPU wheel by surprise.

AMD on Windows has no PyTorch ROCm wheels; select CPU. macOS uses the default
PyPI wheel (MPS). The current product is Windows-first; do not advertise ROCm
until a Linux test target exists.

## Worker resolution

`src-tauri/src/worker.rs` resolves the interpreter in this order:

1. `LLMMAKER_PYTHON` (explicit override / tests).
2. `runtime.json` in the app data directory.
3. `<data>/runtime/venv`, then `<data>/runtime/python`.
4. `<install>/runtime/venv`, `<install>/runtime/python`, `<install>/python`
   and the bundled `<install>/resources/python`.
5. A repository `.venv`/`venv` in development mode.
6. `python.exe` on `PATH`, then the Windows `py -3.11`/`py -3` launcher.

The runtime probe launches the interpreter and checks for PyTorch, so the UI
distinguishes "Python not found" from "Python found, PyTorch missing" instead
of reporting a false first-launch failure. Pass the data and checkpoint roots
to the worker as environment variables so SQLite, checkpoints and logs follow
the user's chosen drive.

## Uninstall policy

The NSIS uninstaller removes the program files only. User data stays in
`<install>\data` and `<install>\checkpoints` (or the paths chosen in Settings),
so a reinstall keeps runs, datasets and models. Removing those directories is
an explicit manual reset; the app never deletes them on uninstall.

## Security and operations

- The installer is Authenticode-unsigned by default: publish its SHA-256 and
  document the SmartScreen warning. Sign both `llm-maker.exe` and the NSIS
  installer only if a certificate becomes available. This is independent of the
mandatory Tauri updater signature.
- Install per-user; the wizard needs no administrator rights.
- Download only from `https://download.pytorch.org/whl/<channel>` and PyPI over
  HTTPS. Do not accept an arbitrary index URL from the UI.
- Keep the pinned standalone Python archive and requirements hashes in the
  repository. The wizard installs a moving `torch` version today; for release,
  generate a lock file per channel and pass it to pip.
- Log the plan, pip exit code, and `torch.cuda.is_available()` result. Do not
  log secrets or the full environment.
- Provide an offline path: a ZIP with the CPU wheel and a prebuilt venv for
  air-gapped labs. Do not make the normal installer multi-gigabyte.

## Testing

Unit tests already cover driver thresholds, Blackwell blocking, CPU/macOS
fallback, CSV parsing and manifest round-trips. Before shipping:

- Windows 10 + GTX 10-series, Windows 11 + RTX 30/40/50, no-GPU VM.
- Driver one version below each floor: setup blocks with the right message.
- Interrupted download, disk full, proxy failure, and cancel mid-install.
- Re-run setup with an existing valid runtime and with a corrupted venv.
- Confirm the installed app starts with no system Python on `PATH`.
- Confirm uninstall removes `%LOCALAPPDATA%\NeuralFoundry` but keeps
  `%LOCALAPPDATA%\LLMMaker` (models, runs, runtime, logs).

## Implemented vs. release blockers

Implemented in this repository:

1. `scripts/build_installer.ps1` verifies a pinned CPython archive and stages
   `src-tauri/resources/python` and `src-tauri/resources/app`.
2. Tauri bundles those resources and passes the per-user data root to Python.
3. `RuntimeSetupGate` + `run_setup` stream installer output and cancel.
4. The worker re-reads `runtime.json` on every spawn, so setup needs no restart.
5. `scripts/verify_installer.ps1` checks the staged payload, and
   `.github/workflows/release.yml` builds/uploads the NSIS artifact, signs the
   updater package, writes `latest.json`, and publishes the release. Authenticode
signing is applied when certificate secrets are configured.
6. `scripts/build_installer.ps1` writes the bundle under
   `%LOCALAPPDATA%\LLMMaker\cargo-target\release\bundle\nsis` so Git for
   Windows' `windres` never sees a space in the target path. See
`docs/UPDATES.md` for the updater endpoint, release procedure, and key custody.

External prerequisites still required for a shipped build:

1. A pinned `python-build-standalone` URL + SHA-256 in repository variables.
2. The Tauri updater private key in `TAURI_SIGNING_PRIVATE_KEY` (required), plus
`TAURI_SIGNING_PRIVATE_KEY_PASSWORD` when encrypted. An Authenticode certificate
   and password are optional; without them the release workflow publishes an
   Authenticode-**unsigned** installer, which is the supported path for this
repository.
3. An end-to-end run on clean Windows 10/11 machines, including no-GPU and
   no-system-Python cases.
4. A per-channel requirements lock and the offline CPU-wheel ZIP.
5. A documented uninstall choice: keep or delete `%LOCALAPPDATA%\LLMMaker`.
6. Signing `llm-maker.exe` itself (the current workflow signs the NSIS bundle).