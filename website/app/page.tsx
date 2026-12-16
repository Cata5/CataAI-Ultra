import type { ReactNode } from "react";
import { SiteRail } from "@/components/SiteRail";
import ZoomableScreenshot from "@/components/ZoomableScreenshot";
import {
  RELEASE_SIZE_LABEL,
  RELEASE_URL,
  RELEASE_VERSION,
  REPO,
} from "@/lib/release";

const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

const ledger = [
  { severity: "Critical", found: 4, fixed: 4, open: 0, accepted: 0 },
  { severity: "High", found: 14, fixed: 14, open: 0, accepted: 0 },
  { severity: "Medium", found: 11, fixed: 10, open: 1, accepted: 0 },
  { severity: "Low", found: 10, fixed: 8, open: 2, accepted: 0 },
];

const phases = [
  {
    name: "Adoptable",
    status: "In progress",
    body: "A clean Windows laptop, an NVIDIA driver, a download, a training run — no terminal.",
    shipped: "Bootstrap script, CI, one shared schema, portable data root, setup wizard, bundled-Python staging, a tested unsigned NSIS installer, the published 0.1.4 release and signed in-app updates.",
    open: "Clean-machine install proof, update rollback and optional code signing.",
  },
  {
    name: "Trustworthy",
    status: "Done",
    body: "Losing power mid-run costs at most the current step, and the app explains what happened.",
    shipped: "Pre-migration backups, safe mode, newer-schema refusal, validated checkpoints, encrypted secrets, integrity checks and versioned workspace archives.",
    open: "Offsite backup.",
  },
  {
    name: "Capable",
    status: "Next",
    body: "Scale past a single consumer GPU without pretending the plumbing is the product.",
    shipped: "Single-GPU and DataParallel training, real DDP, one-click checkpoint resume that starts training directly and continues the original run and full SQLite chart history, phase-relative LR schedules and epoch budgets so SFT gets its own full warmup/decay window and budget, a single best checkpoint plus the rolling window configured in Settings with one protected anchor per completed phase so pretrain survives SFT, evaluation hooks, plugin API, GGUF export verified in llama.cpp, hyperparameter sweeps, bulk checkpoint selection and deletion, format-aware dataset cleaning that repairs mojibake and removes standalone or field-level NaN values, vectorized MinHash deduplication and quality audits, and live upload, cleaning, tokenization and audit progress that survives tab changes.",
    open: "Ollama import verification, desktop-owned sweep orchestration, larger dataset pipelines, a reproducible evaluation harness and hardware-validated cluster runs.",
  },
  {
    name: "Standard",
    status: "Ongoing",
    body: "Third parties ship plugins and run it in production without asking the maintainer.",
    shipped: "Audit artifacts, versioned schema, documented failure modes, plugin manifests.",
    open: "Release cadence, governance, compatibility policy, community support.",
  },
];

function SectionHead({ id, title, children }: { id: string; title: string; children: ReactNode }) {
  return (
    <div className="section-head">
      <h2 id={id}>{title}</h2>
      <p>{children}</p>
    </div>
  );
}

export default function Home() {
  return (
    <div className="shell">
      <SiteRail page="home" />

      <main>
        <section id="top" className="hero wrap">
          <div className="hero-copy">
            <p className="kicker">Desktop training workstation</p>
            <h1>Training software you can inspect.</h1>
            <p className="lede">
              NeuralFoundry builds small language models on your own hardware — one GPU or a
              cluster: a visual architecture editor, a real training loop with validation
              and checkpoints, and telemetry you can trace back to the code.
            </p>
            <div className="actions">
              <a className="button" href={RELEASE_URL}>Download {RELEASE_VERSION} for Windows</a>
              <a className="text-link" href={`${basePath}/guide/`}>Read the user guide</a>
              <a className="text-link" href={REPO}>View repository</a>
              <a className="text-link" href="#audit">Read the audit</a>
            </div>
            <p className="release-line">
              Windows 10/11 x64 · unsigned · {RELEASE_SIZE_LABEL} · per-user install, no admin
              rights
            </p>
            <dl className="hero-facts">
              <div><b>100</b>desktop commands</div>
              <div><b>123</b>HTTP routes</div>
              <div><b>102</b>typed API methods</div>
              <div><b>15</b>workstation pages</div>
            </dl>
          </div>

          <figure className="receipt" aria-label="Benchmark receipt for a 120-step smoke run">
            <div className="receipt-head"><span>RUN RECEIPT</span><span>No. 120</span></div>
            <p className="receipt-title">1.9M-parameter smoke run</p>
            <p className="receipt-sub">RTX 3060 Laptop · 120 steps · bf16 autocast</p>
            <div className="receipt-row"><span>median step</span><span>48.36 ms</span></div>
            <div className="receipt-row"><span>throughput</span><span>10,546.6 tok/s</span></div>
            <div className="receipt-row"><span>compute</span><span>0.119 TFLOPs</span></div>
            <div className="receipt-row"><span>VRAM</span><span>0.11 GB</span></div>
            <div className="receipt-row"><span>final loss</span><span>0.1245</span></div>
            <div className="receipt-row"><span>parameters</span><span>1,876,736</span></div>
            <div className="receipt-foot">
              <span>2026-11-24</span>
              <span className="stamp">REPRODUCIBLE</span>
            </div>
          </figure>
        </section>

        <section id="overview" className="wrap">
          <SectionHead id="overview-title" title="A workstation, not a wrapper.">
            Most local training UIs hide the loop behind a form. NeuralFoundry exposes the
            parts that matter: architecture, schedule, checkpoint state, and the metrics
            the engine actually emitted.
          </SectionHead>

          <ol className="flow">
            <li>
              <span className="step">01</span>
              <h3>Interface</h3>
              <p>Next.js 16 and React 19. 15 pages, 102 typed API methods, Dark Graphite &amp; Clean White themes.</p>
            </li>
            <li>
              <span className="step">02</span>
              <h3>Shell</h3>
              <p>Rust and Tauri 2 supervise the worker: 100 commands, JSON-lines IPC, process-tree kill.</p>
            </li>
            <li>
              <span className="step">03</span>
              <h3>Engine</h3>
              <p>Python and PyTorch. 123 HTTP routes, FIFO multi-stage queue, KV cache, Muon &amp; AdamW.</p>
            </li>
            <li>
              <span className="step">04</span>
              <h3>State</h3>
              <p>SQLite in WAL mode. Versioned schema, pre-migration backups, resumable optimizer state.</p>
            </li>
          </ol>
        </section>

        <section id="audit" className="wrap">
          <SectionHead id="audit-title" title="Audited before it was polished.">
            Every route, command and worker event was traced, then the critical defects were
            fixed and re-tested. The audit is public in the repository, including what is
            still broken.
          </SectionHead>

          <div className="score">
            <b>7.5</b>
            <span>overall health score, out of 10, from the audit report</span>
          </div>

          <table className="ledger">
            <caption>39 findings across four severity classes: 36 fixed, 3 open.</caption>
            <thead>
              <tr><th scope="col">Severity</th><th scope="col">Found</th><th scope="col">Fixed</th><th scope="col">Open</th><th scope="col">Accepted</th></tr>
            </thead>
            <tbody>
              {ledger.map((row) => (
                <tr key={row.severity}>
                  <th scope="row">{row.severity}</th>
                  <td className="num">{row.found}</td>
                  <td className="num">{row.fixed}</td>
                  <td className={row.open ? "num open" : "num"}>{row.open}</td>
                  <td className="num">{row.accepted}</td>
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr><td>Total</td><td className="num">39</td><td className="num">36</td><td className="num">3</td><td className="num">0</td></tr>
            </tfoot>
          </table>

          <div className="audit-notes">
            <div className="note">
              <strong>What was critical</strong>
              Unsafe checkpoint deserialization, an 800 ms process kill, a stop snapshot that
              captured the wrong state, and resume that silently fell back to random weights.
            </div>
            <div className="note">
              <strong>What stays open</strong>
              Open: the Playwright flows for the three core journeys (AUD-027); 18 Vitest
              component and view tests now cover the Save Model dialog, the runs view and the
              shared UI. Open, low: the desktop status reports no alert count (AUD-036), and
              the React Compiler skips one logs view (AUD-037). GGUF exports were load- and
              generation-tested in llama.cpp b12723 for Q8_0, F16 and F32 in an earlier pass;
              tokenizer metadata remains approximate, and Ollama is unverified because it is
              not installed. The published 0.1.4 installer is unsigned, so SmartScreen warns
              until a certificate is configured.
            </div>
            <div className="note">
              <strong>How it was checked</strong>
              434 Python tests on CPU, 18 Vitest tests, 7 Rust tests through
              <code>scripts/test_rust.ps1</code>, a TypeScript check, a production build of the
              desktop frontend (19 routes) and an installer payload check. The published
              installer was downloaded again from GitHub Releases and its SHA-256 matched. The
              GGUF llama.cpp smoke test is from an earlier pass; GPU runs were not repeated in
              the latest pass.
            </div>
            <div className="note">
              <strong>Since the audit</strong>
              One versioned schema shared by Rust and Python, pre-migration backups with
              retention, safe mode, encrypted notification secrets, startup integrity checks,
              versioned workspace archives, downgrade refusal, a bootstrap script and CI.
              Portable data paths, real DDP, the setup wizard, GGUF export verified in
              llama.cpp, hyperparameter sweeps, dataset quality audits, the plugin API, the
              Save Model package exporter, component tests and the unsigned 0.1.4 Windows
              release landed after the audit was written. The Playwright flow specs exist but
              were not re-run in the latest pass.
            </div>
          </div>
        </section>

        <section id="roadmap" className="wrap">
          <SectionHead id="roadmap-title" title="From working to standard.">
            The gap between a promising prototype and software a stranger can trust is
            distribution and data safety first, capability second.
          </SectionHead>

          <div className="roadmap">
            {phases.map((phase, index) => (
              <div className="phase" key={phase.name}>
                <div className="phase-num">{String(index + 1).padStart(2, "0")}</div>
                <div>
                  <h3>{phase.name}</h3>
                  <span className="status">{phase.status}</span>
                </div>
                <p>
                  {phase.body} <span className="shipped">Shipped: {phase.shipped}</span> Open: {phase.open}
                </p>
              </div>
            ))}
          </div>
        </section>

        <section id="screens" className="wrap">
          <SectionHead id="screens-title" title="The surface area is the product.">
            Training controller and visual architecture editor, captured from the running
            desktop build.
          </SectionHead>

          <div className="shots">
            <ZoomableScreenshot
              src={`${basePath}/screenshots/overview.png`}
              alt="Workstation Overview with FIFO Multi-Stage Training Queue, GPU telemetry, and Dark Graphite UI"
              width={1920}
              height={1080}
            >
              Overview — FIFO multi-stage training queue, live telemetry, and consolidated workspace header.
            </ZoomableScreenshot>
            <div className="shots-pair">
              <ZoomableScreenshot
                src={`${basePath}/screenshots/overview_light.png`}
                alt="Clean White theme on NeuralFoundry Overview"
                width={1920}
                height={1080}
              >
                Clean White theme — warm stone canvas with crisp cards and emerald accents.
              </ZoomableScreenshot>
              <ZoomableScreenshot
                src={`${basePath}/screenshots/academy.png`}
                alt="NeuralFoundry Academy interactive Transformer walkthrough with GPT-2 Small and SmolLM2-135M lessons"
                width={1920}
                height={1080}
              >
                Academy — interactive forward-pass walkthrough for Classic GPT-2 Small and Modern Decoder (SmolLM2-135M).
              </ZoomableScreenshot>
            </div>
            <div className="shots-pair">
              <ZoomableScreenshot
                src={`${basePath}/screenshots/network_studio.png`}
                alt="Network Studio canvas with transformer blocks, parameter counts and a model inspector"
                width={1920}
                height={1080}
              >
                Network Studio — architecture canvas with 103 registry components and parameter accounting.
              </ZoomableScreenshot>
              <ZoomableScreenshot
                src={`${basePath}/screenshots/training.png`}
                alt="Training controller with FIFO queue builder, optimizer, and schedule panels"
                width={1920}
                height={1080}
              >
                Training — schedule, Muon/AdamW optimizers, batch geometry, and FIFO queue staging.
              </ZoomableScreenshot>
            </div>
          </div>
        </section>

        <footer className="footer wrap">
          <div>
            <div className="footer-brand">
              <img
                src={`${basePath}/branding/neuralfoundry-64.png`}
                alt=""
                width={24}
                height={24}
              />
              <span>NeuralFoundry</span>
            </div>
            <p>
              NeuralFoundry is experimental software. It trains real models on consumer hardware
              and keeps its failures visible. The repository contains the audit, the known
              issues and the verification evidence.
            </p>
            <p className="mono">
              <span>audit/FULL_AUDIT_REPORT.md</span>
              <span>audit/known_issues.md</span>
              <span>audit/pillar_1_2_status.md</span>
            </p>
          </div>
          <div className="footer-actions">
            <a className="button" href={RELEASE_URL}>Download {RELEASE_VERSION}</a>
            <a className="text-link" href={REPO}>View repository</a>
          </div>
        </footer>
      </main>
    </div>
  );
}