# Transformer Explainer → NeuralFoundry Academy — Reference Audit & Component Map

**Repository:** `D:\proiecte\CataAI Ultra` (NeuralFoundry)
**Audit date:** 2026-12-06
**Scope:** Phase 1 of the Academy rebuild — reverse-engineer the reference implementation and map it onto NeuralFoundry's stack.
**Primary reference:** `poloclub/transformer-explainer` @ `main` (MIT, Polo Club of Data Science, Georgia Tech)
**Secondary reference:** `crazynomad/transformer-explainer-zh` @ `main` (studied for model-switching only)

## Evidence standard

| Class | How produced |
|---|---|
| **S** | Static read of reference source at the exact `file:line` cited. |
| **N** | Static read of NeuralFoundry source at the cited `file:line`. |
| **X** | Not executed. State explicitly what was *not* verified. |

No browser automation was run. The reference app was **not** started (its build requires `npm install` of a SvelteKit tree and a 600 MB ONNX blob); findings are from source, which is sufficient for a port. Nothing below is inferred from screenshots or the README.

---

## 1. Hard finding: the frameworks do not match

| | Reference | NeuralFoundry |
|---|---|---|
| Framework | Svelte 5 / SvelteKit 2 (`package.json` devDeps) | Next.js 16.4.6 / React 19.3 (`frontend/package.json`) |
| State | Svelte stores (`src/store/index.ts`) | React hooks / TanStack Query |
| Build | Vite + `adapter-static` | Next static export for Tauri |

**Consequence:** `.svelte` components cannot be imported. The UI must be **ported to React/TSX**, not reused. What *is* directly reusable is the framework-agnostic material:

| Reusable as-is | Why |
|---|---|
| `gsap` 3.x + `Flip` plugin (MIT) | Framework-agnostic. |
| `d3`, `d3-sankey`, `d3-interpolate` (ISC) | Framework-agnostic. |
| `src/utils/animation.ts` (S, 650 lines) | Pure DOM selectors + GSAP timelines; no Svelte except store `get/set`. |
| `src/constants/gradient.ts` (S, 114 lines) | Plain object → can be a TS module. |
| `Sankey.svelte` path generators (S) | `pathMap`, `defaultPathGenerator`, `pathAdjustor` are pure math on `DOMRect`. |

Everything else is markup + Svelte reactivity and must be rewritten.

---

## 2. Reference architecture map

### 2.1 Page composition (`src/routes/+page.svelte`, S:183–234)

A single full-viewport figure:

```
.main-section
 ├─ .dim / .dim-partial  (overlay shown when a block is expanded)
 ├─ .sankey              (absolutely positioned SVG layer, z-index below nodes)
 │    └─ <Sankey/>
 └─ .nodes
      └─ .steps  (CSS grid: auto 3.5fr 0.5fr 0.5fr)
           ├─ <Embedding/>          col 1  (auto)
           ├─ .blocks               col 2  (3.5fr) — the current Transformer block
           │    ├─ .block-steps.main (grid: 0.5fr 2fr 1fr) → <QKV/> <Attention/> <Mlp/>
           │    └─ .block-steps.next (second copy used only during the layer transition)
           ├─ <SubsequentBlocks/>   col 3  (0.5fr) — "N more identical blocks"
           └─ <LinearSoftmax/>      col 4  (0.5fr) — logits → probabilities
```

The visualization is **not** a node graph editor. It is a fixed horizontal left-to-right flow of labelled columns; the "Sankey" is an SVG overlay that draws ribbons between DOM nodes measured with `getBoundingClientRect()`.

### 2.2 Coordinate system

- `--vector-height` is computed from viewport height and token count (`+page.svelte`, S:168–180) so each token row fits without scrolling. This is the core of the "everything fits" feel.
- All flow paths are recomputed from live `DOMRect`s on `ResizeObserver` (`Sankey.svelte`, S:638–665) — paths track layout changes, which is why expansion never leaves stale connectors.

### 2.3 Expansion model (`src/store/index.ts`, S:69–70)

One global `expandedBlock = { id: string | null }` with ids `embedding | qkv | attention | mlp | softmax`. Each component watches it:

- On mismatch → collapse; on match → expand (`Embedding.svelte`, S:39–46).
- Expansion is a **GSAP `Flip`** layout animation: capture state → change DOM → `Flip.from` (`Embedding.svelte`, S:86–105). This is what makes the compact column morph into the detail view without a jump.
- Outside-click collapses (`Embedding.svelte`, S:68–78).
- Expanding a block sets `.dim` overlays so the rest of the diagram fades evenly (`+page.svelte`, S:188–201, 524–579).

Expansion is also the **textbook trigger**: expanding a block calls `textPages.find(id).complete()` so the lesson panel advances to the matching lesson (`Embedding.svelte`, S:54; `Sankey.svelte`, S:130). This is the "education synchronized with visualization" mechanism — it is event-driven, not scroll-driven.

### 2.4 Layer navigation (`BlockTransition.svelte`, S:144–161)

`blockIdx` is the current layer; `blockIdxTemp` is the pending one. Forward/backward runs an 800 ms CSS-animation sequence that collapses `.block-steps.main` and expands `.block-steps.next` on the X axis (`+page.svelte`, S:300–364) — a horizontal "carriage return" between identical blocks. Only the *current* block's internals are rendered; the rest are summarized by `<SubsequentBlocks/>` ("N more identical Transformer Blocks"). This is exactly the compact navigator the brief asks for on large models.

---

## 3. Animation system (the part that must be ported faithfully)

### 3.1 Flow animation (`src/utils/animation.ts`, S:72–590)

`showFlowAnimation(tokenLength, isNextTokenOnly)` builds one GSAP timeline that walks the pipeline in order. Per stage it:

1. Fades in the stage's vector cells (`.fromTo opacity 0→1`, staggered for the last token only).
2. Animates the connecting ribbon's **SVG gradient stops** from `offset 0%→100%` while swapping `stop-color`, producing a "packet travelling along the ribbon" effect (`generateGradientAnimation`, S:14–60). Two stops are animated per ribbon (start `0%→50%`, end `50%→100%`) so the wave appears to enter at one end and exit at the other.
3. For the attention stage, draws key/query paths by animating `stroke-dashoffset` (`S:298–369`), then pops the attention matrix circles in with a `stagger` of `duration / tokens²`.

Stage order (S:90–586): embedding → (if not first block) embedding→block path → QKV weights → QKV vectors → per-head Q/K/V paths → attention matrix → value→out → concat → MLP in → MLP up → activation → MLP down → (last block? final path : "N blocks" bounce) → final output → logit path → probabilities.

This is the single most important artifact to port: it is a **data-driven "packet" that visits every operation in causal order**, which is why it reads as computation rather than decoration.

### 3.2 Semantic color system (`src/constants/gradient.ts`, S:1–114)

Gradients are named by *meaning*, not by colour of the endpoint:

| Gradient id | Meaning |
|---|---|
| `gray-blue`, `gray-white-blue` | embedding → block input |
| `gray-blue` / `transparent-blue` | residual entering QKV |
| `blue-blue`, `blue-blue2` | **Query** |
| `red-red`, `red-red2` | **Key** |
| `green-green`, `green-green2` | **Value** |
| `red-purple`, `blue-purple` | Q/K → attention score |
| `green-purple`, `transparent-purple2` | value → attention output |
| `purple-purple`, `transparent-purple` | attention out → concat |
| `purple-indigo` | MLP up |
| `indigo-blue` | MLP down |
| `blue-white-blue` | "N more blocks" bounce |
| `blue-gray` | final → logits |

The brief's required Q=blue / K=red / V=green / out=purple scheme is exactly this; it must be ported as-is (adapted to NeuralFoundry tokens, not replaced by a new theme).

### 3.3 Residual line (`Sankey.svelte`, S:674–704; `animation.ts`, S:592–650)

Residual connections are dashed SVG lines drawn between `[data-click="residual-start"]` and `[data-click="residual-end"]` anchors, animated with a looping `strokeDashoffset` march when a residual popover is open. They are **not** structural ribbons (which would clutter the Sankey).

### 3.4 Micro-interactions

- Matrix cell hover highlights row + column and dims the rest (`AttentionMatrix.svelte`, S:42 reads the selected head's tensor; hover state in store `hoveredMatrixCell`, S:108).
- Vector canvases are `<canvas>` bars, one coloured line per displayed dimension, colour = d3 interpolator over the value (`common/VectorCanvas.svelte`, S:25–45). Cheap, GPU-light, and the brief's "use Canvas for vector/matrix rendering" requirement.
- `prefers-reduced-motion` is **not** handled in the reference (X — searched, none found). NeuralFoundry must add it.

---

## 4. Data pipeline in the reference

`src/utils/data.ts` (S):

- `runModel()` → tokenize (`@xenova/transformers`) → `session.run()` on ONNX → read `linear_output` (logits) + a fixed `targetTensors` list.
- `targetTensors` = every `block_{i}_attn_head_{j}_attn{,_scaled,_masked,_softmax,_dropout}` for all layers × heads (S:337–351). **Only attention tensors are visualised**; embeddings/QKV/MLP are approximated from logits/probabilities or left illustrative.
- Sampling (`getProbabilities`, S:170–299) re-derives probabilities client-side from the raw logits' top-50 for whatever temperature/top-k/top-p the user sets — so slider changes do **not** re-run the model, only re-softmax the cached logits. NeuralFoundry must mirror this (it is correct and cheap).

**Critical honesty issue for the port:** the reference ships five cached GPT-2 forward passes (`src/constants/examples/ex0..ex4.js`, S) and renders them whenever the ONNX model is not yet loaded (`+page.svelte`, S:104–114). It does not label them as demo data. NeuralFoundry's brief forbids this ("Never present guided demo data as output from a user's custom model"). The port must gate them behind an explicit "Guided demo" mode.

NeuralFoundry's current `attentionMath.ts` (N:100–154) computes attention with **seeded pseudo-random projection weights** (`hashString` → `projectionWeights`, N:117–119). It is internally consistent and deterministic, but it is a *synthetic* model, not the user's weights — so it is "architecture exploration" data, and must be labelled as such, not as live output.

---

## 5. NeuralFoundry integration points

| Need | Existing in NeuralFoundry | Gap |
|---|---|---|
| Architecture metadata (layers, heads, GQA grouping, MLP kind, pos-encoding) | `frontend/src/features/academy/architecture.ts` normalizes the registry (`normalizeArchitecture`, N:124) incl. `headGroupMap` (N:77) | Ready. |
| Real attention for one layer/head | `POST /api/evaluation/attention` → `InferenceEngine.attention_map` (`server.py`:1416, `inference.py`:196) | Desktop: raw `fetch`, **no Tauri IPC** → fails with the static-export `<!DOCTYPE` error (same class as the Block Library bug fixed this session). |
| Real logits / probabilities | `POST /api/evaluation/generate` (`server.py`:1447) | Same desktop gap; no "return top-50 logits for a fixed prompt" shape. |
| Every intermediate tensor (embeddings, QKV, MLP, layer outputs) | — | **Missing.** No endpoint dumps per-stage activations. Needs a new instrumented forward pass. |
| Tokenizer | `POST /api/tokenizer/inspect` (dataset manager) | Not a prompt tokenizer for the Academy; `useTokenizedText` falls back to whitespace split. |
| D3 Sankey | — | Not a dependency. Needs `d3` + `d3-sankey`. |
| GSAP | — | Not a dependency (there is `framer-motion`, which cannot do the gradient-stop / dashoffset choreography). Needs `gsap`. |

### 5.1 Instrumentation design (Phase 5 prerequisite)

The existing `capture_attention` flag on `CausalSelfAttention` (`src/model/architecture.py`:265–280) is the precedent. A general version uses `torch.nn.Module.register_forward_hook` on the named submodules (`embed_tokens`, each `layers[i].attn.q_proj/k_proj/v_proj`, `layers[i].mlp.*`, final norm, `lm_head`) and returns only the tensors for the **selected** layer/head/token row — never the full activation set. For `GenericModularNetwork` (`src/networks/factory.py`) the same hooks apply per component module.

---

## 6. Component mapping (Svelte → React)

| Reference | Lines | Port strategy | NeuralFoundry target |
|---|---|---|---|
| `+page.svelte` layout | 610 | Rewrite grid in TSX + CSS module | `AcademyView` shell (existing) |
| `Sankey.svelte` | 721 | Port `pathMap` + generators verbatim; replace store reads with props | new `AcademyFlow.tsx` |
| `animation.ts` | 650 | Port near-verbatim; `get(store)` → refs; add reduced-motion guard | new `academyFlowAnimation.ts` |
| `gradient.ts` | 114 | Direct TS port, colours from NF tokens | new `gradient.ts` |
| `Embedding.svelte` | 404 | Flip expand/collapse → React `useLayoutEffect` + `Flip.from` | `AcademyEmbedding.tsx` |
| `QKV.svelte` | 181 | Rewrite markup; Q/K/V sub-vector split by head | `AcademyQKV.tsx` |
| `Attention.svelte` | 245 | Rewrite; expand bounding + head block | `AcademyAttention.tsx` |
| `HeadStack.svelte` | 385 | Rewrite; GSAP stack of head cards | `AcademyHeadStack.tsx` |
| `AttentionMatrix.svelte` | 597 | Canvas matrix + hover row/col + raw→masked→softmax transition | `AcademyAttentionMatrix.tsx` |
| `Mlp.svelte` | 193 | Rewrite; **parameterise activation** (GELU / SwiGLU / GeGLU / ReGLU) | `AcademyMlp.tsx` |
| `SubsequentBlocks.svelte` | 145 | Rewrite (compact "N more blocks") | `AcademyBlocks.tsx` |
| `LinearSoftmax.svelte` | 599 | Flip expand; probability bars re-derived from logits | `AcademySoftmax.tsx` |
| `ProbabilityBars.svelte` | 163 | Rewrite; animate bar transitions | `AcademyProbabilityBars.tsx` |
| `BlockTransition.svelte` | 270 | Reuse CSS keyframes; React state machine | `AcademyBlockTransition.tsx` |
| `textbook/*` | 1,401 | Port lesson model; event-driven sync from expansions | `AcademyTextbook.tsx` |
| `common/VectorCanvas.svelte` | 81 | Direct canvas port | `AcademyVectorCanvas.tsx` |
| `common/MatrixSvg` / `Matrix` | 447 | Port for expanded attention detail | `AcademyMatrix.tsx` |
| `InputForm` + `Temperature` + `Sampling` | 590 | Port controls | into Academy header |
| Popovers (12 files) | ~1,800 | **Defer** — weight popovers are lower priority than the flow | later phases |

Estimated port size: **~6,000–7,000 lines of TSX/TS**, spread over 6–10 sessions. This is not a single-turn change.

---

## 7. Dynamic-architecture deltas vs the reference (where NF must go beyond)

The reference is hard-wired to GPT-2: 12 layers, 12 heads, one MLP (GELU), learned positional embeddings, contiguous per-token rows. NeuralFoundry must generalise:

1. **Head count from `arch.nQ` / `arch.nKv`.** For GQA/MQA the HeadStack must show query heads *sharing* a KV head (`headGroupMap`, N:77–82) — never the GPT-2 one-KV-per-query diagram.
2. **MLP shape from `arch.activation`.** 2-matrix GELU vs 3-matrix SwiGLU/GeGLU (gate) — different widths and one extra edge in the Sankey (`architecture.ts`, N:202–206 already encodes the split).
3. **Positional encoding.** Learned table vs RoPE (no learned params; rotation applied to Q/K) vs sinusoidal. The reference's position popover assumes learned.
4. **Layer count from `arch.nLayers`**, not a fixed 12; the block-transition and "N more" labels read it.
5. **Family gates.** `mlp`/`cnn`/`unknown` families have no attention at all — the diagram must collapse to a feed-forward path or say "not visualisable", not draw an empty attention column.
6. **Legacy `CausalLM` route** (LocalConv + SwiGLU + RoPE + QK-norm, `architecture.ts`, N:144) has no equivalent in the reference and must be drawn honestly.

---

## 8. Licensing

Reference is **MIT** (`LICENSE`: "Copyright (c) 2022 Polo Club of Data Science"). Reuse requires preserving that notice. `THIRD_PARTY_NOTICES.md` does not currently exist in NeuralFoundry (X — absent) and must be added listing: `transformer-explainer` (MIT), `gsap` (MIT, note the standard-licence Free/no-charge terms for `Flip`), `d3`/`d3-sankey` (ISC), `katex` (MIT) if formulas are ported.

---

## 9. What was NOT verified

- The reference was **not** run (no `npm install`, no ONNX session) — its runtime behaviour is inferred from source, which is adequate for a port but is labelled **S**, not **R**.
- NeuralFoundry's live attention endpoint was **not** exercised against a real checkpoint in this audit.
- No screenshots were taken of either app; the brief's side-by-side visual validation is a later deliverable and requires both apps running.
