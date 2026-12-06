# Transformer Explainer to NeuralFoundry Academy: integration record

This is the implementation half of the work whose research half is `audit/TRANSFORMER_EXPLAINER_REFERENCE_MAP.md`.
It records what was built, which reference component each piece mirrors, which animations exist, how real model
execution is wired, and, explicitly, what is not supported.

Everything shown in the UI comes from a PyTorch forward pass on this machine. There is no mock data path, no
random vector fallback and no hard-coded probability table anywhere in the feature.

## 1. Where the feature lives

| Piece | Path |
| --- | --- |
| UI module | `frontend/src/features/academy/explainer/` |
| Column components | `.../explainer/components/` |
| Ribbon (Sankey) layer | `.../explainer/flow/` |
| API client | `.../explainer/explainerApi.ts` |
| Sampling maths (client-side) | `.../explainer/sampling.ts` |
| Textbook pages | `.../explainer/textbook.ts` |
| Styles | `.../explainer/explainer.module.css` |
| Backend instrumentation | `src/networks/explainer.py` |
| Backend endpoints | `src/dashboard/server.py` (`/api/explainer/*`) |
| Python tests | `tests/test_explainer.py`, `tests/test_explainer_api.py` |
| UI tests | `frontend/src/features/academy/explainer/*.test.*` |

The tab is registered in `AcademyView.tsx` as `Explainer` and lazily imported with `next/dynamic`, so the
diagram code is not in the initial Academy bundle.

## 2. Reference to NeuralFoundry component map

| Reference (Svelte) | NeuralFoundry (React) | Behaviour kept | Behaviour changed |
| --- | --- | --- | --- |
| `+page.svelte` grid `.steps` | `ExplainerWorkbench.tsx` + `.body/.columns` | horizontal assembly line, active/dimmed columns | 7 stages instead of 4 groups; textbook is a bottom panel until 1560 px |
| `InputForm.svelte` | `ExplainerWorkbench` prompt card | prompt, example chips, Generate, temperature/top-k/top-p | examples feed the NF tokenizer, not the GPT-2 one; status strip shows the verification number |
| `Embedding.svelte` + `VectorCanvas` | `EmbeddingColumn.tsx` + `VectorCanvas.tsx` | per-token vector bands, Flip expand/collapse | vectors are real tensors (the reference falls back to `Math.random()`); bands resize to their card |
| `OperationGroup.svelte` | `NormColumn.tsx` + stage descriptions | norm / conv / residual explained inline | no hover-popover stack; explanations live in the textbook panel and the stage summary |
| `QKV.svelte` | `QkvColumn.tsx` | three colour-coded columns (Q blue, K red, V green) | K/V show shared grouped heads, with `n_heads`/`n_kv_heads`/`group_size` from the real module |
| `Attention.svelte` + `HeadStack.svelte` | `AttentionColumn.tsx` | head selector, head grouping | grouping is by KV head (GQA/MQA visible), not a fixed 12-head GPT-2 stack |
| `AttentionMatrix.svelte` + `MatrixSvg` | `AttentionMatrix.tsx` | matrix views (Q.K^T, scaled, masked, softmax), hover row/column, row-weight readout | Canvas instead of SVG rects; cell size adapts to the column so long prompts are not clipped; masked cells outlined |
| `Mlp.svelte` | `MlpColumn.tsx` | input, hidden, output | gate/up branches for SwiGLU/GeGLU, expanded hidden layer for GELU/ReLU, formula taken from the real module |
| `SubsequentBlocks.svelte` | `LayerRail.tsx` + stage 11 | layer navigation, next-block stage | every layer of the real stack is clickable (`n_layers` from the registry) |
| `BlockTransition.svelte` | `ExplainerWorkbench` layer timeline | collapse, swap, expand carousel | GSAP timeline on the column container, cancelled on reduced motion |
| `LinearSoftmax.svelte` + `ProbabilityBars.svelte` | `OutputColumn.tsx` | sampled token, top-k bars, percentages | bars animate with GSAP stagger; probabilities computed from the payload logits with the same temperature, top-k, softmax, top-p order |
| `Sankey.svelte` | `flow/FlowSankey.tsx` | ribbon layer behind the columns, animated gradient sweep, dashed residual arcs | geometric anchors measured with `ResizeObserver`; ribbons are thinner, clamped bands |
| `textbook/*` + `utils/textbookPages.ts` | `TextbookPanel.tsx` + `textbook.ts` | one page per concept, what-to-look-at hooks | pages emphasise columns through `pageId` instead of DOM selectors |
| `store/index.ts` | `useExplainer.ts` | single source of state | React state hook, no global writables |
| `utils/data.ts` (`getProbabilities`) | `sampling.ts` | top-50, divide by T, top-k, softmax, top-p, renormalise | identical ordering, unit-tested |

## 3. The twelve stages

`stages.ts` defines the tour; each stage names the columns it touches, the matrix view it wants, the MLP part it
focuses and the textbook page it opens.

1. Tokens | 2. Embedding | 3. Pre-norm | 4. Q-K-V | 5. Scores | 6. Scale and mask | 7. Softmax | 8. Value blend |
9. Residual | 10. MLP | 11. Next block | 12. Logits.

Stage selection dims unrelated columns, highlights the active one and updates the summary strip below the
diagram. The tour can autoplay (4.2 s per stage, 2.2 s under reduced motion).

## 4. Animation map

| # | Animation | Implementation | Reduced motion |
| --- | --- | --- | --- |
| 1 | Token to embedding to block flow | `FlowSankey`: GSAP timeline animating each ribbon's `stop offset` and opacity, staggered per ribbon; dashed residuals animate `strokeDashoffset` | timelines skipped, opacity set directly |
| 2 | Embedding expand / collapse | `EmbeddingColumn`: `Flip.getState` on the token cards, state change, `Flip.from` 0.5 s `power2.inOut` | `duration: 0` |
| 3 | Layer transition | `ExplainerWorkbench`: `gsap.timeline()` fades the column container to 0.15, shifts x by 14 px, swaps the layer, returns | early return, instant swap |
| 4 | Probability bars | `OutputColumn`: `gsap.fromTo` on `[data-bar]`, `scaleY` 0.2 to 1, stagger 0.04 s, re-run whenever the distribution changes | skipped |
| 5 | Matrix hover trace | `AttentionMatrix`: canvas readout plus `labelActive` classes on the hovered row and column, row-weight bars | pure state, still works |
| 6 | Head switch | `AttentionColumn`: head buttons re-render the matrices and Q/K/V bands; hover state resets | instant |
| 7 | Stage change | `StageRail` to `stage` prop; columns transition `border-color` and `background` over 180 ms | transitions disabled by the media query |
| 8 | Textbook page change | `TextbookPanel` re-renders with the page's `look` list; the diagram emphasises the matching columns | instant |

GSAP drives the timelines (1, 3, 4) and GSAP Flip drives (2). D3 is not a runtime dependency of this module: the
reference uses D3 for path joins and scales, but a plain SVG join and CSS widths cover the same ground here and
keep the bundle smaller. Animation is never the only carrier of information: every animated state is also readable
as text.

## 5. Execution and the model adapter

### 5.1 Endpoints

| Endpoint | Payload | Returns |
| --- | --- | --- |
| `GET /api/explainer/catalog` | none | `architectures[]` (id, label, params, tokenizer), `default_model` |
| `POST /api/explainer/forward` | `{prompt, network_id?, layer_index, head_index, max_tokens, vector_dims}` | the full explainer payload (below) |
| `POST /api/explainer/architecture` | `{network_id?}` | `describe_model()` only, no forward pass, no activations |
| `GET /api/explainer/vocabulary` | none | decoded token strings for the active tokenizer (cached) |

Forward payload, per layer: `input`, `output`, `norm1`, `conv`, `residual_after_attention`, `attention{q,k,v,scores,
scaled,masked,probabilities}`, `mlp{input,gate,up,expanded,output,formula,kind}`, `verification{attention_max_abs_diff,
mlp_max_abs_diff, block_max_abs_diff, tolerance, ok}`, plus `embeddings`, `logits` and `data_source`.

### 5.2 What the adapter reads from the model instead of from a template

| Property | Source | Consequence in the UI |
| --- | --- | --- |
| attention kind (MHA / MQA / GQA) | `n_heads`, `n_kv_heads` of the block | K and V bands labelled as shared, head groups by KV head, `group_size` shown |
| mask kind | causal or sliding-window wiring of the module | masked cells outlined in the matrix, stage 6 explains the window |
| norm placement | `pre_norm` flag | pre-norm or post-norm note in the Norm column |
| residual scale | module attribute | caption reads `residual x0.1768` |
| FFN kind | gate/up modules present, activation class | gate and up panels for SwiGLU/GeGLU, single hidden panel for GELU/ReLU, formula string |
| positional encoding | `pos_encoding` plus `rope_note` | embedding panel says `rope` and explains that RoPE rotates Q and K instead of adding a vector |
| local convolution | module presence | conv panel, or an honest note when the branch returned exactly zero |
| tokenizer | the model's own tokenizer | prompts are tokenised with the 12,288-entry NF BPE, never GPT-2's |

### 5.3 Verification instead of trust

`GroupedQueryAttention` uses `F.scaled_dot_product_attention`, which never materialises attention weights. The
explainer therefore recomputes `q.k^T / sqrt(d)`, the mask and the softmax from the captured q/k/v, replays the
value blend and the MLP, and compares the result with the block's actual output. If the replay disagrees by more
than `1e-4`, the payload reports `ok: false` and the UI prints the number in the status strip instead of hiding it.

Observed on the bundled network (`Causal LM 48.5M Baseline`, 16 layers, GQA 8 query / 2 KV heads, RoPE, local
conv): `attention_max_abs_diff 5e-09`, `mlp_max_abs_diff 0.0`, `block_max_abs_diff 7e-09`, `ok: true`.

## 6. Modes

| Mode | What runs | Banner |
| --- | --- | --- |
| Live model | one forward pass per prompt, layer or head change | `LIVE WEIGHTS` |
| Architecture | `describe_model()` only | `Architecture only`, no activations exist so no vectors are drawn |
| Guided demo | the same real forward pass, then the 12-stage tour autoplays | `Guided demo, real forward pass` |

The demo mode is labelled on purpose: there is no path where a demo shows numbers that did not come from the
model. If the registry holds no token transformer, the tab shows its guard state instead of an empty diagram.

## 7. Textbook panel

`textbook.ts` holds 13 pages: tokens, embedding, positional encoding, pre-norm, Q-K-V, grouped heads, scores,
masking, softmax, value blend, residual, MLP variants, logits and sampling. Each page has `lead`, `body[]`,
`look[]` (what to look at in the diagram) and a `caution` where the visualisation could mislead, for example that
a fused attention kernel has no weights until they are recomputed.

Pages are reachable from the stage tour, from each column's `?` button and from the panel pager. The panel never
invents numbers: it quotes fields of the payload.

## 8. Licensing

Transformer Explainer is MIT licensed (Georgia Tech, 2024). NeuralFoundry reimplements its interaction model in
React and does not copy Svelte source files, assets or CSS. Attribution and the full MIT text are in
`THIRD_PARTY_NOTICES.md`; the Chinese fork (`crazynomad/transformer-explainer-zh`) was consulted for the localised
wording of the textbook pages only and carries the same licence.

## 9. Screenshots

All in `audit/screenshots/transformer-explainer/`, captured with Playwright against the running app at
`http://localhost:3123/academy#explainer` and the reference app at `http://127.0.0.1:5183`.

| File | Shows |
| --- | --- |
| `reference-desktop.png`, `reference-mobile.png` | the original Transformer Explainer running locally, the side-by-side baseline |
| `nf-explainer-desktop-idle.png` | the tab before a run |
| `nf-explainer-desktop-tokens.png` | stage 1 after a real forward pass |
| `nf-explainer-desktop-attention.png` | stage 5 with a hovered matrix cell, row trace and row-weight list |
| `nf-explainer-desktop-mlp.png` | stage 10, MLP branch panels |
| `nf-explainer-desktop-softmax.png` | stage 7, probability distribution |
| `nf-explainer-desktop-demo.png` | guided demo badge and autoplay |
| `nf-explainer-desktop-architecture.png` | architecture mode |
| `nf-explainer-mobile.png`, `nf-explainer-mobile-diagram.png` | 390x844 viewport, stacked columns |

## 10. Tests

| Suite | Command | Result |
| --- | --- | --- |
| Backend explainer | `.venv\Scripts\python.exe -m pytest tests\test_explainer.py tests\test_explainer_api.py -q` | 26 passed |
| Frontend explainer | `npx vitest run src/features/academy/explainer` | 24 passed |
| Types | `npx tsc --noEmit` | clean |

Covered on the backend: GQA grouping and payload verification, causal mask, sliding window, positional encodings,
FFN variants (GELU, SwiGLU, GeGLU), local-conv replay semantics, token budget and vector sampling, logits over the
whole vocabulary, rejection of non-transformer networks, `describe_model` matching the built network, the
vocabulary endpoint, and device placement of the replay tensors on CUDA.

Covered on the frontend: sampling order and top-p renormalisation, prompt submission, head and layer re-runs,
stage navigation, matrix view switching, the RoPE explanation, guided-demo labelling, the GQA head grouping, and the
removal of stale activations when architecture mode is opened.

## 11. Performance

- Matrices are Canvas, not DOM: a 24x24 attention matrix is 576 cells that would otherwise re-flow on hover.
- The heatmap pitch adapts to the column width, so nothing scrolls sideways and no corner is clipped.
- Vector bands are one Canvas per panel; the cost is one draw call per panel, not per dimension.
- The tab is `next/dynamic`-imported, so the diagram, GSAP and the API client load only when it is opened.
- The vocabulary is decoded once server-side and cached for the session on the client.
- A forward pass takes roughly 1.5 s on the 48.5M network; layer and head changes re-run the same endpoint.

## 12. Limitations and unsupported cases

1. Fused attention kernels: if a block exposes neither weights nor recomputable q/k/v, the explainer reports
   `ok: false` instead of drawing invented weights.
2. Dense-feature networks without token embeddings are rejected with an explicit message; the tab falls back to its
   guard state.
3. Non-token architectures are not visualised at all, since there is no attention to show.
4. Cross-attention is detected by the adapter but the diagram draws self-attention columns only; a split
   encoder/decoder view is not implemented.
5. Sliding-window masks are drawn and explained, but the window is a mask outline rather than a sliding band.
6. The softmax column shows the sampled token plus top-k; the reference's expandable 50-row table is not
   reproduced because the bars already carry the distribution at this column width.
7. The textbook is 13 pages, not the reference's full article; deeper material stays in the Walkthrough tab.
8. No ONNX path: live execution uses the local PyTorch pipeline only.
9. The bundled 48.5M network is untrained, so probabilities are near-degenerate (`</eos>` around 99 percent). The
   UI says `untrained weights` rather than pretending otherwise.
10. Vector panels show at most 64 evenly sampled dimensions and are labelled `sampled`.
11. Ribbons are clamped to 26 px bands, a deliberate departure from the reference's proportional widths.
12. Below 720 px the columns stack and the ribbon layer is hidden; the stage strip carries the flow instead.

## 13. Reference behaviour deliberately not copied

| Reference | Why not |
| --- | --- |
| `VectorCanvas` random default | fabricated numbers are the one thing this feature must never show |
| `mock_data.ts` and the offline cached tour | it would present a cached GPT-2 run as if it were the local model |
| GPT-2 tokenizer and the 12-head assumption | the vocabulary and head layout differ per network |
| One DOM node per matrix cell | does not scale to long prompts |
| Svelte component source | reimplemented in React; only the interaction design is reused, under MIT attribution |
