export { REPO } from "@/lib/release";

export type ChangeKind = "Feature" | "Fix" | "Docs" | "Chore";

export type ChangeEntry = {
  date: string;
  title: string;
  summary: string;
  kind: ChangeKind;
  sha: string;
};

// Source: the public GitHub history. Release is the current main branch; the
// experimental list contains only commits that are not already on main.
const previousReleaseChanges: ChangeEntry[] = [
  {
    date: "2026-11-22",
    title: "Minimalist grayscale workstation",
    summary:
      "Replaced the sci-fi interface with the current grayscale design system and the frontend workstation shell.",
    kind: "Feature",
    sha: "1321051",
  },
  {
    date: "2026-11-22",
    title: "Backend stability fixes",
    summary:
      "Corrected backend issues found while wiring the workstation screens to the Python services.",
    kind: "Fix",
    sha: "ba3be13",
  },
  {
    date: "2026-11-21",
    title: "Evaluation laboratory and Network Studio",
    summary:
      "Added the evaluation and architecture-canvas views plus the Python server routes behind them.",
    kind: "Feature",
    sha: "317f51c",
  },
  {
    date: "2026-11-20",
    title: "Streaming, schedule floor, curation and webhooks",
    summary:
      "Added streamed token output, an LR decay floor, dataset curation, and Discord/Telegram webhook alerts.",
    kind: "Feature",
    sha: "1eb5c64",
  },
  {
    date: "2026-11-18",
    title: "FlashAttention-2 kernel",
    summary: "Integrated the FlashAttention-2 path to speed up training on supported GPUs.",
    kind: "Feature",
    sha: "8eb2f55",
  },
  {
    date: "2026-11-17",
    title: "Exact clone URL",
    summary: "Updated the README with the canonical GitHub remote URL.",
    kind: "Docs",
    sha: "b060a6c",
  },
  {
    date: "2026-11-17",
    title: "Launcher encoding cleanup",
    summary: "Cleaned encoding in the PowerShell launcher script.",
    kind: "Chore",
    sha: "d495d20",
  },
  {
    date: "2026-11-17",
    title: "Packaging and cross-platform launchers",
    summary:
      "Packaged the app with setup scripts, requirements, README instructions and platform launchers.",
    kind: "Feature",
    sha: "aff37d4",
  },
  {
    date: "2026-11-17",
    title: "Runs, checkpoints and model registry",
    summary:
      "Added run and checkpoint management views, the model registry, and dataset helper scripts.",
    kind: "Feature",
    sha: "e63ee5e",
  },
  {
    date: "2026-11-16",
    title: "Explicit LM and classification heads",
    summary:
      "Added LM Head and Classification Head palette entries with a dedicated Embed / Head category.",
    kind: "Feature",
    sha: "62cd3fd",
  },
  {
    date: "2026-11-16",
    title: "Studio load, edit, save and switch",
    summary:
      "Enabled full loading, editing, saving and switching of custom model definitions in Network Studio.",
    kind: "Feature",
    sha: "46b9727",
  },
  {
    date: "2026-11-16",
    title: "Premium interface redesign",
    summary:
      "Introduced the earlier sci-fi-inspired neural research interface. Superseded by the grayscale redesign.",
    kind: "Feature",
    sha: "3fb2bc0",
  },
  {
    date: "2026-11-16",
    title: "Architecture presets and scratch flow",
    summary:
      "Added famous architecture presets, a custom scratch flow, and empty-canvas actions.",
    kind: "Feature",
    sha: "16cd91e",
  },
  {
    date: "2026-11-16",
    title: "Universal ML platform",
    summary:
      "Generalized the product from a single model line into the broader LLM Maker platform.",
    kind: "Feature",
    sha: "42ad2cc",
  },
  {
    date: "2026-11-16",
    title: "Backend modules and Next.js application",
    summary:
      "Landed the initial backend source modules, audit reports, and the Next.js frontend application.",
    kind: "Feature",
    sha: "136b223",
  },
  {
    date: "2026-11-15",
    title: "Initial CataAI Ultra framework",
    summary:
      "Started the project with the training web UI, Network Studio and telemetry guards.",
    kind: "Feature",
    sha: "1556586",
  },
];

const mergedExperimentalChanges: ChangeEntry[] = [
  {
    date: "2026-11-25",
    title: "Runtime-verified GGUF and unsigned Windows installer",
    summary:
      "Loaded and generated from Q8_0, F16 and F32 exports in llama.cpp b12723, fixed GGUF token and norm metadata, and built a tested unsigned per-user NSIS installer with bundled CPython.",
    kind: "Feature",
    sha: "d9cb19b",
  },
  {
    date: "2026-11-25",
    title: "CI, Playwright and GGUF architecture options",
    summary:
      "Added the CI/CD pipeline, Playwright end-to-end coverage, GGUF export architecture options and the remaining frontend UI components.",
    kind: "Feature",
    sha: "543a59a",
  },
  {
    date: "2026-11-24",
    title: "Desktop workstation and installer pipeline",
    summary:
      "Added the Rust/Tauri workstation, the training engine and the first Windows installer pipeline.",
    kind: "Feature",
    sha: "9722b77",
  },
  {
    date: "2026-11-24",
    title: "Installer automation and migration safety",
    summary:
      "Added automated installer workflows, database migration safety and CI checks.",
    kind: "Feature",
    sha: "00dd012",
  },
  {
    date: "2026-11-24",
    title: "Webpage deployment workflow",
    summary:
      "Added the GitHub Actions workflow that publishes the static website.",
    kind: "Chore",
    sha: "7ac4066",
  },
  {
    date: "2026-11-24",
    title: "Dashboard logging and hardware monitoring",
    summary:
      "Added dashboard and backend infrastructure for logs, training controls and hardware telemetry.",
    kind: "Feature",
    sha: "62ceec1",
  },
  {
    date: "2026-11-23",
    title: "Tauri desktop shell",
    summary:
      "Added the Rust/Tauri command layer, the shared SQLite database layer, and the desktop views.",
    kind: "Feature",
    sha: "9ebdeb8",
  },
  {
    date: "2026-11-23",
    title: "Desktop workstation documentation",
    summary:
      "Updated the README with the desktop workstation feature tour and UI screenshots.",
    kind: "Docs",
    sha: "8d2c846",
  },
  {
    date: "2026-11-23",
    title: "Training adapters and frontend API surface",
    summary:
      "Added frontend views, the API service, the dataset validator, custom loaders, and DPO/GRPO/ORPO/SimPO adapters.",
    kind: "Feature",
    sha: "25be612",
  },
  {
    date: "2026-11-22",
    title: "Enterprise pillars",
    summary:
      "Added foundation-model loading, multi-GPU support, PEFT/LoRA, and OpenAI-compatible serving.",
    kind: "Feature",
    sha: "b6ee185",
  },
];

// The 0.1.4 release ships from experimental. Move release entries into the
// experimental list only when the branches diverge again.
export const releaseChanges: ChangeEntry[] = [
{
date: "2026-12-03",
title: "0.1.4 removes the remaining legacy identity and adds a parameter budget planner",
summary:
"The app is now architecture-agnostic: every legacy module, file, checkpoint and tokenizer reference is gone, and the General Causal LM template presents as a neutral Causal LM. Network Studio can solve for a target parameter count while keeping the selected architecture fixed. MQA always stays at one KV head, and pinned local-conv, QK-norm and tied-embedding settings are preserved. The signed in-app updater remains mandatory; 0.1.3 installs update in place.",
kind: "Feature",
sha: "b43a213",
},
  {
    date: "2026-12-03",
    title: "0.1.3 adds signed in-app updates and NeuralFoundry branding",
    summary:
      "Published the NeuralFoundry desktop identity and a manual Settings update flow: the app checks GitHub only when asked, downloads the signed NSIS package, verifies its Tauri minisign signature, refuses installs during an active training run, then launches the installer and restarts. Added version-bound signatures, SHA-256 and latest.json publishing, Apache-2.0 license metadata and the updater operations guide.",
    kind: "Feature",
    sha: "baf69ad",
  },
  {
    date: "2026-12-01",
    title: "0.1.2 fixes setup notifications and Alpaca SFT loading",
    summary:
      "The notification test now runs through the same bundled interpreter and import root as training, so a fresh PC no longer fails with 'No module named src'. Windows setup finds the venv interpreter under Scripts/python.exe. Uploaded datasets take precedence over built-in ids, which fixes Alpaca SFT runs that were mistaken for the missing alpaca_ro preset. Top-level Alpaca .json arrays are parsed as instruction data with prompt masking instead of raw pretraining text, and dataset scans stay inside the managed data root so pre-0.1.1 folders no longer appear in the picker.",
    kind: "Fix",
    sha: "3096264",
  },
  {
    date: "2026-12-01",
    title: "0.1.1 fixes first-launch detection and portable storage",
    summary:
      "The shell now finds the bundled Python and distinguishes a missing interpreter from missing PyTorch, so the first launch no longer reports a false negative. Writable state defaults to <install>/data with checkpoints in <install>/checkpoints, and Settings can move checkpoints to another drive. Checkpoints keep best_<phase>.pt and final_<phase>.pt anchors, startup has a painted splash and recovery screen, new warnings chime in-app, dataset imports can be cleaned or tokenized up front, and numeric fields no longer clamp while typing.",
    kind: "Fix",
    sha: "a7815d3",
  },
  {
    date: "2026-12-01",
    title: "0.1.0 unsigned Windows installer published",
    summary:
      "Published the per-user NSIS installer on GitHub Releases with a SHA-256 and installation notes. The build bundles CPython, targets Windows 10/11 x64 and remains unsigned until a certificate is configured.",
    kind: "Feature",
    sha: "579a3aa",
  },
  {
    date: "2026-12-01",
    title: "Save Model packages real checkpoints; Rust tests run",
    summary:
      "The Save Model dialog now names the newest checkpoint on disk instead of implying live training state, and Vitest drives both modes plus the failure path. Rust test binaries link the Common-Controls manifest through scripts/test_rust.ps1, so the 6 Rust tests run; the audit ledger closes AUD-022 and AUD-039.",
    kind: "Fix",
    sha: "f56140c",
  },
  ...mergedExperimentalChanges,
  ...previousReleaseChanges,
];

export const experimentalChanges: ChangeEntry[] = [
  {
    date: "2026-12-09",
    title: "0.1.52 Experimental: FIFO Training Queue, CausalLM KV cache, and Tauri Academy bridge",
    summary:
      "Replaced direct training launch with a FIFO multi-stage Training Queue configured from TrainingView and started/monitored from Overview. Added per-layer KV caching to CausalLM, fixed DPO/SimPO/ORPO/GRPO -100 gather masking, added FP16 GradScaler + gradient checkpointing, and wired the persistent stdio Academy GPT-2 bridge for desktop.",
    kind: "Feature",
    sha: "a92aedb",
  },
  {
    date: "2026-12-09",
    title: "0.1.5 Experimental: Dedicated GPT-2 Small Academy runtime & installer bundling",
    summary:
      "Added a dedicated FP16 GPT-2 Small (124M) inference & instrumentation runtime with automatic CUDA unload on training start, and updated the installer to pre-cache GPT-2 Small offline.",
    kind: "Feature",
    sha: "9d7433d",
  },
  {
    date: "2026-12-08",
    title: "Registry-backed blueprint guide and presets",
    summary:
      "Built the Network Studio blueprint guide and architecture presets directly from the 103-component registry.",
    kind: "Feature",
    sha: "7fc4011",
  },
  {
    date: "2026-12-06",
    title: "103-component catalog, composed blocks, and NeuralFoundry Academy",
    summary:
      "Introduced the 103-component registry, composed architecture blocks, and the interactive Transformer Explainer Academy.",
    kind: "Feature",
    sha: "eda49cb",
  },
];

export function formatChangeDate(value: string): string {
  const [year, month, day] = value.split("-");
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const index = Number(month) - 1;
  if (!year || !months[index] || !day) return value;
  return `${months[index]} ${Number(day)}, ${year}`;
}
