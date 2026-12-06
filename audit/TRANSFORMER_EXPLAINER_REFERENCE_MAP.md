# Transformer Explainer — reverse-engineered reference map (Phase 1)

Audience: whoever maintains `frontend/src/features/academy/explainer/`. This document is the
input to that module: it explains how the original [Transformer Explainer](https://poloclub.github.io/transformer-explainer/)
builds its visualisation and animations, question by question, with file:line citations into the
cloned source. It is not a screenshot description — every claim below was read out of the code.

## 0. What was inspected

| Source | Location | Commit |
| --- | --- | --- |
| Official app (SvelteKit, GPT-2 via ONNX Runtime Web) | `tmp/refs/te` (`git clone https://github.com/poloclub/transformer-explainer`) | see `tmp/refs/te/.git` (`git -C tmp/refs/te log -1`) |
| Chinese fork (same architecture, localised copy) | read on GitHub (`https://github.com/crazynomad/transformer-explainer-zh`); not cloned locally | `main` |
| License | `tmp/refs/te/LICENSE` — MIT, "Copyright (c) 2022 Polo Club of Data Science" | — |

Files that matter (all under `tmp/refs/te/src`):

- `routes/+page.svelte` — the page grid that positions every column.
- `components/Sankey.svelte` — the ribbon (flow) layer, drawn in SVG on top of the layout.
- `components/Embedding.svelte`, `QKV.svelte`, `Attention.svelte`, `AttentionMatrix.svelte`, `HeadStack.svelte`, `Mlp.svelte`, `SubsequentBlocks.svelte`, `LinearSoftmax.svelte`, `ProbabilityBars.svelte`, `BlockTransition.svelte`, `InputForm.svelte`, `Sampling.svelte`, `Temperature.svelte`.
- `components/common/VectorCanvas.svelte`, `MatrixSvg.svelte`, `Matrix.svelte` — the drawing primitives.
- `components/Operation.svelte`, `OperationGroup.svelte` — the hoverable operation stacks (activation, dropout, layer norm, residual).
- `components/textbook/*`, `utils/textbook.ts`, `utils/textbookPages.ts` — the teaching panel and its hooks into the diagram.
- `utils/data.ts` (model run + sampling), `utils/animation.ts` (GSAP timelines), `store/index.ts` (all writable state), `constants/` (examples, opacity, gradient specs).

## 1. Which components make up the visualisation?

The app is a **single forward pass drawn as a horizontal assembly line**. The page is not a set of
cards: it is four columns whose inner content changes with the selected layer and the selected
attention head.

| Component | Renders | Driven by |
| --- | --- | --- |
| `InputForm` (`InputForm.svelte:140-220`) | editable prompt, example dropdown, Generate button, loading dots, predicted-token chip | `isModelRunning`, `isFetchingModel`, `selectedExampleIdx`, `predictedToken` |
| `Embedding` (`Embedding.svelte`) | one canvas per token (`VectorCanvas`) showing the embedding vector; expandable detail with token part / positional part / sum | `tokens`, `modelData.embedding`, `isEmbeddingExpanded` |
| `OperationGroup` (`OperationGroup.svelte`) | vertically stacked, hoverable operations per token (activation, dropout, layernorm, residual-start, residual-end) | `hoveredOperation`, `textbookCurrentPageId` |
| `QKV` (`QKV.svelte`) | three vector columns Q, K, V with their projection matrices | `attentionHeadIdx`, `modelData[qkv_layer]` |
| `Attention` (`Attention.svelte`) | container that holds `AttentionMatrix` + `HeadStack`; collapsed shows one result vector | `attentionHeadIdx`, `isAttentionExpanded` |
| `AttentionMatrix` (`AttentionMatrix.svelte`) | three stacked matrices per head (raw scores → masked → softmax), drawn as SVG rects with `<MatrixSvg>` | `hoveredMatrixCell`, `modelData[attn*]` |
| `HeadStack` (`HeadStack.svelte`) | stacked head previews with prev/next paging (“Head 3 of 12”) | `attentionHeadIdx`, `attentionHeadIdxTemp` |
| `Mlp` (`Mlp.svelte`) | input vector → hidden layer (4×) → output vector, plus the two weight popovers | `modelData[mlp*]` |
| `SubsequentBlocks` (`SubsequentBlocks.svelte`) | “N more identical blocks”, indicates that layer 12 of 12 is the last | `blockIdx`, `modelMeta.layer_num` |
| `BlockTransition` (`BlockTransition.svelte`) | the carousel that moves between layers (prev/next buttons + drag concept) | `blockIdxTemp`, `isOnBlockTransition` |
| `LinearSoftmax` (`LinearSoftmax.svelte`) | logits vector → expanded probability bars with token labels | `softmax` vector, `selectedSampling`, `isSoftmaxExpanded` |
| `ProbabilityBars` (`ProbabilityBars.svelte`) | D3 `scaleLinear` bars with transitioned width and percentage labels | `predictedToken`, model probabilities |
| `Sampling`, `Temperature` | top-k / top-p selector, temperature slider | `sampling`, `temperature` stores |
| `Sankey` (`Sankey.svelte`) | every ribbon between columns plus the animated gradient that “flows” | `modelData` presence, `isOnBlockTransition`, `tokens.length` |
| `Textbook` + `TextbookCard` + `TextbookNavigation` | the teaching panel on the right | `textbookCurrentPage`, `textbookCurrentPageId`, `isTextbookOpen` |

Drawing primitives:

- `common/VectorCanvas.svelte` — the vector renderer. It draws **one 1 px horizontal line per dimension** inside a per-token band, recoloured with `d3.interpolate(theme.colors[key][100], theme.colors[key][400])`. When no `data` prop is passed it fills the vector with `Math.random()` — the demo therefore shows plausible-looking but *fabricated* vectors for layers whose tensors were not exported. **NeuralFoundry deliberately does not copy that behaviour** (see §9).
- `common/MatrixSvg.svelte` / `Matrix.svelte` — SVG rect grids for attention matrices and projection matrices, with `g-row-*`/`g-col-*` classes used by the Sankey selectors and by hover highlighting.

## 2. How are the components positioned?

Positioning is pure CSS grid on the page root (`+page.svelte`, `.steps`):

```
.steps { display: grid; grid-template-columns: auto 3.5fr 0.5fr 0.5fr }   /* Embedding | Blocks | SubsequentBlocks | Softmax */
.block-steps.main, .block-steps.next { grid-template-columns: 0.5fr 2fr 1fr }  /* QKV | Attention | MLP */
```

So the horizontal order is: **input/embedding → (Q·K·V → attention → MLP) → subsequent blocks → logits/softmax**,
and the `Blocks` column itself is a three-column sub-grid. `.block-steps.next` is an identical
off-screen copy used only during the layer transition.

Vertical rhythm is centralised in CSS custom properties (`--vector-height`, `--title-height`,
`--content-height`). The per-token vector height is computed, not fixed:

```
vectorHeight = clamp( (vizHeight - titleHeight - gaps) / tokens / maxVectorScale, minVectorHeight, maxVectorHeight )
minVectorHeight = 12, maxVectorHeight = 30, rootRem = 16   (store/index.ts)
```

which is why a long prompt yields thin, dense vector bands and a short prompt yields fat ones.

Layering: `Sankey.svelte` renders **two** SVG layers — `#back` with `z-index: heads - 1` and
`.sankey-top` with `z-index: heads` — so ribbons pass behind the attention matrix and in front of
the head stack. `.sankey-top` carries the ribbons that must stay legible (Q→attention, K→attention,
attention→out).

## 3. How does data flow between components?

There is no component-to-component prop wiring. Everything goes through the Svelte store
(`store/index.ts`) and every component subscribes to the slices it needs:

```
prompt ──► runModel() ──► onnxruntime-web session ──► tensors
                                     │
                        getData() / getProbabilities()        (utils/data.ts)
                                     │
                modelData, predictedToken, tokenIds, tokens   (writable stores)
                                     │
      Embedding, QKV, Attention, Matrix, MLP, SubsequentBlocks, LinearSoftmax, Sankey
```

Relevant store fields (`store/index.ts:1-90`): `tokens`, `tokenIds`, `modelData`, `predictedToken`,
`blockIdx` / `blockIdxTemp`, `attentionHeadIdx`, `isOnBlockTransition`, `isOnAnimation`,
`isModelRunning`, `isFetchingModel`, `expandedBlock{id}`, `isExpandOrCollapseRunning`, `highlightedToken`,
`highlightedHead`, `hoveredMatrixCell`, `weightPopover`, `tooltip`, `temperature`, `sampling`,
`textbookCurrentPage`, `textbookCurrentPageId`, `isTextbookOpen`.

For each layer the app keeps **five attention tensors per head** (`utils/data.ts`, `targetTensors`):
`attn`, `attn_scaled`, `attn_masked`, `attn_softmax`, `attn_dropout`; the matrix component
switches between them rather than recomputing. `modelMetaMap.gpt2 = { layer_num: 12, attention_head_num: 12, dimension: 768, chunkTotal: 63 }`.

`Sankey.svelte` does not receive data either: it reads `modelData` to know which nodes exist, then
measures the DOM (`getBoundingClientRect` of selectors such as `.block-steps.main .qkv .column.out .vector`)
inside a `ResizeObserver`, and joins paths with d3. Curve strength is derived from the viewport:
`curveFactor = floor(width / 1000) || 1`, `defaultCurveOffset = 40 * (curveFactor - 1) + 80`.

## 4. How do expand/collapse interactions work?

Four independent expansions, all built on the same recipe: **capture → change state → Flip.from**,
with a store flag (`isExpandOrCollapseRunning`) so other systems can wait.

1. **Embedding** (`Embedding.svelte:87-98`, `:128-138`): `Flip.getState('.embedding .token-column')`, set
   `isEmbeddingExpanded`, then `Flip.from(state, { duration: 0.5, ease: 'power2.inOut' })`. The detail
   rows fade in after 0.5 s. Clicking outside collapses it (document `click` listener).
2. **Attention** (`AttentionMatrix.svelte:106-234`): an explicit GSAP timeline, not Flip — the
   collapsed result vector fades out, the Q/K columns unroll via `strokeDashoffset` with a stagger of
   `QKDuration / tokens.length`, each dot scales in, then the mask matrix grows from `width: 0, x: -w` to
   full width, then the softmax matrix does the same. Collapse is the mirror timeline; both set
   `isExpandOrCollapseRunning`.
3. **Softmax / probabilities** (`LinearSoftmax.svelte:89-156`): `Flip.getState('.softmax .softmax-detail.expandable')`
   plus `gsap.set('.steps', { justifyContent: ... })` so the page re-flows from left-aligned to
   right-aligned; bars are **redrawn in the Flip `onComplete`** because their geometry changed.
4. **Layer transition** (`BlockTransition.svelte:30-101`): `blockIdxTemp` subscription decides the
   direction; the component adds `.animate-forward` / `.animate-backward` to `.steps .blocks`, sets
   `isOnBlockTransition`, swaps `blockIdx` after `tick()`, and removes the class after 800 ms
   (matches the `collapse`/`expand`/`width-collapse` keyframes in `+page.svelte`). Wrap-around cases
   (last→first, first→last) are special-cased so the carousel always moves one step.

## 5. How is animation coordinated?

- **One animation slot.** `showFlowAnimation()` (`utils/animation.ts:72`) first calls
  `completeCurrentAnimation()` (`:66`), which is `tl.progress(1)` — the previous timeline is forced to its
  end state instead of being interrupted mid-way. Every user action that changes the model input
  (`InputForm.svelte:61`) calls the same helper.
- **The flow is a gradient sweep.** For each token, the timeline animates the two `<stop>` elements of
  every ribbon gradient (`offset` 0 → 0.5 → 1 and colours grey→colour), in groups named after the path
  families (`gray-white-blue`, `gray-blue`, `transparent-blue`, `transparent-purple`, …). Step duration
  is `0.02` s per token step, so a 6-token prompt takes ~0.12 s per pass and the “current” travel is
  readable. Resetting the stops is what makes a repeat run look identical.
- **Residual lines** (`drawResidualLine()` at `animation.ts:592`) are drawn with `stroke-dasharray`/
  `strokeDashoffset` on demand (`OperationGroup.svelte:23` imports it), i.e. they only appear while a
  residual operation is hovered.
- **Expand/collapse timelines** are separate (`expandTl`, `collapseTl` in `AttentionMatrix`) and are
  reset with `.progress(1)` before starting the opposite direction.
- **Hover highlights** are CSS transitions keyed off store state (`highlightedToken`, `hoveredMatrixCell`),
  not GSAP — cheap, and they survive re-renders.
- **D3** is used only for scales/joins (`Sankey` path join, `ProbabilityBars` `scaleLinear` +
  `.transition()`), never for timelines.

## 6. How do interaction events map to visualisation updates?

| Event | Store written | Visual result |
| --- | --- | --- |
| hover token column / operation | `highlightedToken`, `hoveredOperation` | that token's band and its connections light up across all columns (`Operation.svelte`, `OperationGroup.svelte`) |
| hover matrix cell | `hoveredMatrixCell` | cell outline + its row and column highlighted; `AttentionWeightPopover` opens with the numeric weight |
| click a head in the stack | `attentionHeadIdxTemp` → `attentionHeadIdx` | every matrix and Q/K/V column re-renders for that head |
| click prev/next layer | `blockIdxTemp` | `BlockTransition` carousel animation, then `blockIdx` swap, then Sankey recompute |
| click a vector/matrix | `weightPopover` (id) | `WeightPopovers` card showing the learned matrix behind it |
| change temperature / sampling | `temperature`, `sampling` | `getProbabilities()` re-derives the bars client-side, no re-run |
| click Generate | `isModelRunning` | inputs disabled, `LoadingDots`, then flow animation |
| open textbook page | `textbookCurrentPageId` | page's `on()` hook highlights the matching diagram parts (§8) |

Interactions are gated while an animation is running: `InputForm.svelte:136` disables the selector
when `expandedBlock.id !== null`, a weight popover is open, or the model is running; `BlockTransition.svelte:194,200`
disables the layer buttons while `isOnAnimation || isOnBlockTransition`.

## 7. How does model output reach the UI?

1. `@xenova/transformers` loads the tokenizer; the prompt is tokenised with `getTokenization()`.
2. `runModel()` (`utils/data.ts`) creates an `onnxruntime-web` `InferenceSession` for the selected
   model (distilgpt2 / gpt2 / gpt2-medium / gpt2-large / gpt2-xl) and runs it with the exported
   `targetTensors`, so the session returns not just logits but every attention tensor.
3. `getData()` builds `modelData`, chunked (`chunkTotal: 63`) to keep the UI responsive.
4. `getProbabilities()` takes the **top 50 logits**, divides by `temperature`, applies the top-k mask,
   softmaxes, applies the top-p cumulative cut, renormalises, then `randomChoice` picks the sampled token;
   `formatTokenForDisplay()` strips `Ġ`/spaces for labels.
5. `predictedToken` is written to the store; `InputForm` appends it to the prompt plus a `▮` caret,
   `ProbabilityBars` renders the distribution, `LinearSoftmax` shows the raw logit vector.
6. Failure path: if the ONNX fetch fails the model switcher lets the user pick another example, and
   `fakeRunWithCachedData()` replays a bundled `constants/examples/ex0.js` (~1.6 MB: prompt, tokens,
   token ids, logits, attention tensors) so the teaching tour still works offline.

## 8. How does the educational panel stay in sync?

The textbook is not a passive description — it is **another controller for the diagram**.
Each page in `utils/textbookPages.ts` is `{ id, title, content, on(), out(), complete? }`; navigating
calls `out()` on the old page and `on()` on the new one. Examples:

- `transformer-architecture`: highlights `.step.embedding`, `.step.softmax`, `.transformer-bounding` and
  grows the bounding box to the full diagram height (`applyTransformerBoundingHeight`).
- `embedding` / `token-embedding` / `positional-encoding`: expand the embedding column and clear
  `expandedBlock` when leaving the page.
- `qkv`, `multi-head`, `masked-self-attention`, `output-concatenation`, `output-logit`, `output-probabilities`:
  set `expandedBlock`, `highlightedHead` and `hoveredMatrixCell` so the diagram shows exactly the tensor
  the text is talking about.
- `temperature`, `sampling`: only act when the page id matches, and delay by `isExpandOrCollapseRunning ? 500 : 0`
  ms so they do not fight a Flip that is still running.
- Highlighting is implemented by `utils/textbook.ts` helpers (`highlightElements`, `applyTransformerBoundingHeight`,
  `highlightAttentionPath`) that add classes and drawing overlays; `Embedding.svelte:159` and
  `LinearSoftmax.svelte:196` react to the page id from inside the components.

Two-way: hovering a component teaches the panel (`OperationGroup` maps an operation type to a page id via
`typeToPageIdMap` and navigates the textbook), and the panel teaches the component.

## 9. What NeuralFoundry can and cannot reproduce

Reproduced in `frontend/src/features/academy/explainer/` (see `audit/TRANSFORMER_EXPLAINER_INTEGRATION.md`):
the four-column assembly line, ribbon layer with animated gradients, per-token vector bands, Q/K/V colour
language, head grouping, matrix hover row/column, expand/collapse via GSAP Flip, layer carousel,
probability bars with temperature/top-k/top-p, and a textbook panel whose pages drive the diagram.

Deliberately different, because the reference's approach would violate NeuralFoundry's rules:

| Reference behaviour | NeuralFoundry behaviour |
| --- | --- |
| `VectorCanvas` falls back to `Math.random()` vectors | every vector comes from a real forward pass or the panel says “run the model” |
| attention tensors are exported by the ONNX graph | fused `scaled_dot_product_attention` has no weights, so they are recomputed from q/k/v and **verified** against the block output (`max_abs_diff` ≤ 1e-4) |
| GPT-2 BPE vocabulary and 12 heads | NeuralFoundry's 12,288-token BPE and whatever the selected network has (MHA / MQA / GQA, sliding window) |
| a single pre-attention norm + 4× MLP is assumed | the actual norm placement, conv branch, residual scale and FFN (GELU / SwiGLU / GeGLU) of the selected block are read from the module |

## 10. Reference file index

```
tmp/refs/te/src/routes/+page.svelte              grid, columns, keyframes, textbook mount
tmp/refs/te/src/store/index.ts                    every writable + model meta + layout constants
tmp/refs/te/src/utils/data.ts                     runModel, getData, getProbabilities, sampling
tmp/refs/te/src/utils/animation.ts                showFlowAnimation, completeCurrentAnimation, drawResidualLine
tmp/refs/te/src/utils/textbook.ts                 highlight helpers
tmp/refs/te/src/utils/textbookPages.ts            pages + on/out hooks (the sync contract)
tmp/refs/te/src/components/Sankey.svelte          ribbon specs, gradients, ResizeObserver re-layout
tmp/refs/te/src/components/AttentionMatrix.svelte expansion timeline, matrix switching
tmp/refs/te/src/components/Embedding.svelte       Flip expand/collapse
tmp/refs/te/src/components/LinearSoftmax.svelte   Flip expand + bar redraw onComplete
tmp/refs/te/src/components/BlockTransition.svelte layer carousel animation
tmp/refs/te/src/components/ProbabilityBars.svelte D3 scaleLinear bars
tmp/refs/te/src/components/HeadStack.svelte       head paging
tmp/refs/te/src/constants/examples/ex0.js         cached tensor bundle used offline
```

## 11. The reference was actually run locally

Reading the source answers most questions; running it answers the rest (font metrics, ribbon geometry, what the
article does while the diagram animates). It was therefore started on this machine.

```powershell
# clone
git clone https://github.com/poloclub/transformer-explainer tmp/refs/te
cd tmp/refs/te

# the pinned toolchain does not install cleanly (vite 5 vs @sveltejs/vite-plugin-svelte 6 peer)
npm install --legacy-peer-deps
npm install -D vite@^7 --legacy-peer-deps
npx svelte-kit sync

# scss still cannot resolve `@import 'src/styles/variables.scss'` without load paths
# (local-only edit to vite.config.ts: scss.options.loadPaths = ['.', 'src'])
npm run dev -- --port 5183 --host 127.0.0.1
```

Served at `http://127.0.0.1:5183`. Two failures had to be fixed first, both recorded here because they change how
the app behaves: without `svelte-kit sync` the dev server crashed in `hot-update.js`, and without the scss
`loadPaths` option every SSR request returned HTTP 500. Once both were fixed the page hydrated, fetched the GPT-2
ONNX model from the CDN and drew the live diagram; the console showed only WebGPU adapter warnings.

Evidence:

- `audit/screenshots/transformer-explainer/reference-desktop.png` — full-page capture at 1440 px width: the hydrated
  diagram plus the whole article below it.
- `audit/screenshots/transformer-explainer/reference-mobile.png` — 390x844, the same page on a phone viewport.
- `frontend/tmp/nf_audit/shots/reference-console.log` — the browser console captured during those runs.

What running it added to this map: the diagram is a fixed-height strip (`auto 3.5fr 0.5fr 0.5fr`) whose vector
bands shrink with the token count instead of scrolling; the textbook is a *second column of the same page* on wide
screens and a long article below the diagram on narrow ones; and the expand/collapse animations are pinned to
0.5 s `power2.inOut` regardless of distance, which is what the NeuralFoundry implementation copies.