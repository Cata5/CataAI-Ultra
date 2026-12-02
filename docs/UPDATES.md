# In-app updates

NeuralFoundry 0.1.3 and newer include a manual, signed updater built on
`tauri-plugin-updater`. This document covers the trust model, release procedure,
and key custody. It does not describe Authenticode code signing, which is a
separate Windows trust signal.

## Behavior

- **Manual only.** The app contacts GitHub Releases only after the user presses
  **Settings → Application Updates → Check for updates**. There is no startup
  phone-home and no update telemetry.
- **Signed payloads.** The endpoint returns `latest.json`; the downloaded setup
  executable is verified against the minisign public key embedded in
  `src-tauri/tauri.conf.json` before the installer is launched.
- **Training guard.** Installation is blocked when the worker reports
  `STARTING`, `RUNNING`, `PAUSED`, or `STOPPING`. The check fails closed if the
  app cannot verify the worker state.
- **In-place Windows install.** The NSIS updater runs in `passive` mode, replaces
  the per-user installation, and restarts NeuralFoundry.
- **No automatic rollback.** Keep the previous installer and a backup of user
  data if a rollback may be needed.

## Bootstrap

0.1.2 and older do not contain the updater plugin. They cannot discover or
install 0.1.3 through the app. Install 0.1.3 manually once; every later release
can use the in-app flow.

## Endpoint and manifest

The endpoint is:

```text
https://github.com/Cata5/CataAI-Ultra/releases/latest/download/latest.json
```

`releases/latest` ignores draft and prerelease entries. The release containing
`latest.json` must be published and marked as the latest release.

The release workflow writes a manifest shaped like this:

```json
{
  "version": "0.1.3",
  "notes": "See the NeuralFoundry 0.1.3 release notes on GitHub.",
  "pub_date": "2026-01-01T00:00:00Z",
  "platforms": {
    "windows-x86_64": {
      "signature": "<contents of NeuralFoundry_0.1.3_x64-setup.exe.sig>",
      "url": "https://github.com/Cata5/CataAI-Ultra/releases/download/desktop-v0.1.3/NeuralFoundry_0.1.3_x64-setup.exe"
    }
  }
}
```

`sig` and `url` must refer to the same bytes. With
`bundle.createUpdaterArtifacts: true`, Tauri reuses the NSIS setup executable
and emits `NeuralFoundry_<version>_x64-setup.exe.sig`.

## Release procedure

1. Bump the version in `src-tauri/tauri.conf.json`, `src-tauri/Cargo.toml`, and
   `frontend/package.json` (use `npm version --prefix frontend` so its lockfile
   follows).
2. Add release notes to the GitHub release after the workflow publishes it, or
   update `notes` generation in `.github/workflows/release.yml`.
3. Ensure the repository variables `LLMMAKER_PYTHON_URL` and
   `LLMMAKER_PYTHON_SHA256` are set.
4. Ensure the repository secrets `TAURI_SIGNING_PRIVATE_KEY` and, when the key is
   encrypted, `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` are set.
5. Push a tag such as `desktop-v0.1.3`. The workflow triggers for `v*` and
   `desktop-v*`, builds the NSIS installer, Authenticode-signs it when the
   optional certificate secrets exist, re-signs the updater artifact afterward,
   writes `latest.json`, and publishes a non-draft GitHub release.
6. Verify the release is public, is marked **Latest**, and contains the `.exe`,
   `.exe.sig`, `.sha256`, and `latest.json` assets.

Re-signing after Authenticode is mandatory: Authenticode changes the executable
bytes, so the Tauri signature generated during the build would no longer match.
The workflow therefore runs `tauri signer sign --app-version <version>` after the
optional Authenticode step and then builds `latest.json` from the fresh `.sig`.
`requireSignedVersion` is enabled in `src-tauri/tauri.conf.json`, so a manifest
that pairs one version number with an installer signed for another is rejected.

## Key custody

The updater public key currently embedded in the app has minisign key ID
`2E64700E5A19B26B`. The private key used to produce it is stored outside this
repository at `%USERPROFILE%\.tauri\neuralfoundry-updater.key`; its password is
in `%USERPROFILE%\.tauri\neuralfoundry-updater.password.txt`. Both files are
ACL-restricted to the current Windows user.

- Back up the private key and password offline. Losing either means no future
  release can update existing installations; users would have to reinstall.
- Never commit the private key, password, `.env` file, or a decrypted copy.
- Never paste the private key into an issue, chat, build log, or workflow file.
- Rotating the key requires shipping a build with the new public key; users on
  the old key will not trust releases signed with the new one. Keep the old key
  until the new build is broadly installed.
- The public key is safe to commit and is already in `src-tauri/tauri.conf.json`.

## Local validation

Build with the key exposed only to the build process:

```powershell
$env:TAURI_SIGNING_PRIVATE_KEY = Get-Content "$env:USERPROFILE\.tauri\neuralfoundry-updater.key" -Raw
$env:TAURI_SIGNING_PRIVATE_KEY_PASSWORD = Get-Content "$env:USERPROFILE\.tauri\neuralfoundry-updater.password.txt" -Raw
$env:TAURI_BUILD = "true"
npm --prefix frontend run build
& .\frontend\node_modules\.bin\tauri.cmd build --bundles nsis
```

Check that the build produced both `*.exe` and `*.exe.sig` under
`%LOCALAPPDATA%\LLMMaker\cargo-target\release\bundle\nsis`. The app must be
installed from that build before **Check for updates** can exercise the native
plugin. A check against the current public release should report that no newer
version is available.

## Failure modes

- **404 / missing manifest:** no published release with `latest.json` exists yet.
- **Invalid signature:** the manifest signature does not match the downloaded
  bytes, or the app was built with a different public key. Do not bypass this.
- **Training active:** stop the run and retry. The app will not replace the
  worker underneath a live run.
- **Installer launches but app does not return:** the installer may have been
  blocked by SmartScreen or endpoint security. Run the downloaded setup
  executable manually and keep the previous installer for recovery.
- **Draft or prerelease:** `releases/latest` will not serve it. Publish the
  release as stable.
