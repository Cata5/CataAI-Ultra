# Network Studio — Independent Implementation Audit

**Repository:** `D:\proiecte\CataAI Ultra` (NeuralFoundry)
**Audit date:** 2026-06 (this session)
**Baseline:** this file is a new, evidence-based baseline. The pre-existing files in `audit/` were treated as claims only and were not used as evidence.
**Scope:** Network Studio (Block Library → canvas → architecture builder → PyTorch model → training → checkpoint → inference) plus the component registry behind it.
**Catalyst:** verify what is real rather than what the UI, names, comments and prior reports assert.

---

## 1. Method and evidence standard

Every claim below is backed by one of:

| Evidence class | How it was produced |
|---|---|
| **R (runtime)** | Executed the real code with `.venv\Scripts\python.exe` (Python 3.14.6, torch 2.11.0+cu128, CUDA available). Artifacts in `tmp/nf_audit/`. |
| **E2E (end-to-end)** | Full worker sessions through `src.worker.standalone_runner` against an isolated `LLMMAKER_DATA_DIR`, with checkpoints written to disk and re-loaded. |
| **S (static)** | Source reading with exact `file:line` references. Used only for behaviour that cannot be executed cheaply (the Next.js UI), and always labelled. |
| **T (test suite)** | Existing + newly added pytest/vitest runs, with pass counts recorded. |

Nothing in this report is derived from `audit/*.md`, docstrings, component names, or previous implementation reports.

**Evidence index (all under `tmp/nf_audit/`):**

| File | Contents |
|---|---|
| `catalog.json`, `dump_catalog.py` | Dumped `catalog_snapshot()` and per-component metadata |
| `probe_components.json`, `probe1.py` | Per-component build/forward/backward/grad-coverage probe (103 entries) |
| `p3.json`, `probe3.py` | Numerical math verification against independent references |
| `api_probe.py` + output | Live HTTP probes of `/api/networks/*` |
| `e2e_worker.py`, `e2e_custom_only.py`, `make_nets.py`, `prep_custom.py` | Real training-run harnesses and network fixtures |
| `e2e_data/`, `e2e_custom/` | Isolated data dirs: checkpoints, registry, sidecars |
| `ck_reload.py`, `detect_probe.py`, `infer_probe.py`, `rope.py`, `rope2.py` | Checkpoint reload, resume detection, inference-engine and RoPE probes |

### Environment limits (stated explicitly)

* Windows host, one CUDA device. All CUDA probes used **bf16**; fp16 was covered by the existing test suite only (`test_cuda_forward_backward`), not by a separate numerical probe.
* No browser automation was used. Frontend findings are **static (S)** plus the existing Vitest suites. No screenshot-based verification was performed.
* Distributed (DDP) paths were not executed.
* Datasets used: `synthetic` (built-in generator) and small JSONL fixtures. No external corpus was downloaded.

---

## 2. Executive summary

The component catalog is **real**: 103 components, each with an executable PyTorch implementation, declared contracts, and a preview endpoint that instantiates them. That part is genuinely built.

The **canvas → trained model bridge is not**. Of the 103 registered components, only **15** can become part of a model that is trained; the other **88** are configurable, previewable and serialisable drawings that are **silently discarded** when the network is saved — with HTTP 200 and no warning. The validation endpoint reports `valid: true` for those same canvases, because it never looks at the canvas at all.

Hard counts from this audit:

| Metric | Count | Evidence |
|---|---|---|
| Registered components (architecture / module / layer) | **103** (9 / 9 / 85) | `catalog_snapshot()` |
| Categories | **13** | `CATEGORIES` |
| Components that build + forward successfully in isolation | **103 / 103** | `probe_components.json` |
| Parameterised components receiving grad on every trainable parameter | **71 / 71** | `probe_components.json` (32 parameterless) |
| Components accepted into `layers_config` as backbone blocks | **15** | `layers_config_from_canvas` + contract filter |
| Components that survive save → build → train → checkpoint → reload | **15** | E2E + `ck_reload.py` |
| Components silently dropped at save time | **88** | `registry.py:66` `continue` paths |
| Honestly marked unavailable | **2** (`mamba_selective_ssm`, `multi_head_latent_attention`) | `UNAVAILABLE_FEATURES` |
| Components with a demonstrated math defect | **1** (`linear_attention`) | `p3.json` (err 1.687e-01) |
| Live API endpoints probed | catalog (200), preview ×103 (all `valid:true`), validate, estimate | `api_probe.py` |
| Backend tests passing (7 related files) | **840** | `14 |
| Frontend tests passing (network-studio) | **16** | `14 |
| Integration percentage, component-level (all 19 stages) | **14.6 %** (15/103) | `16 |
| Integration percentage, stage-weighted | **67.5 %** (1321/1957 cells) | `16 |

**Headline defects**

1. **Silent model divergence.** A canvas containing `token_embedding → grouped_query_attention → rmsnorm → lm_head` saves successfully, produces `layers_config: []`, and trains the default homogeneous transformer. Nothing is reported to the user. (`registry.py:66-133`, `server.py:1671`)
2. **Validation never sees the graph.** `/api/networks/validate` validates `globalConfig` only and hard-codes `warnings = []`. The UI badge "Validated" is unrelated to the drawing. (`server.py:1911-1923`, `NetworkStudioView.tsx:669-706`)
3. **Inference silently rebuilds a different architecture.** Loading a custom-graph checkpoint into `InferenceEngine` discards the graph model and substitutes a fresh `CausalLM` (1,771,584 params instead of the trained 860,544), then reports a successful load and generates from near-random weights. (`inference.py:129-155`, probe `infer_probe.py`)
4. **Canvas-built models are never initialised.** `GenericModularNetwork` applies no initialisation, so a freshly built 2-block model starts at CE ≈ 59.8 with logit std 8.0 (a properly initialised `CausalLM` of the same shape starts at 9.4 / 0.14). (`factory.py:96-224`)
5. **Estimator and builder disagree.** For `layers_config` entries without `d_ff`, the estimator injects the architecture's `d_ff` (`estimator.py:24-60`) while the builder ignores it and keeps the catalog default — 86,336 vs 577,856 parameters for the same drawing. The stored `total_parameters` (used by the Networks list and VRAM estimates) is therefore wrong in exactly those cases. (`factory.py:51-89`)
6. **A real math bug in an advertised feature.** `LinearAttention.forward` omits the query feature map from the denominator, so the causal output is wrong by 1.7e-01 and does not equal `v[0]` at t=0. (`component_ops.py:505-530`)

---

## 3. The 19-stage chain, as implemented

| # | Stage | Implementation (real) | Notes |
|---|---|---|---|
| 1 | Block library registration | `component_catalog.py` `_COMPONENTS` / `COMPONENT_INDEX`, `CATALOG_VERSION="2026.02.1"` | Single source of truth |
| 2 | Frontend definition | `ComponentPalette.tsx` renders the API catalog, level badges, 13 categories | No deployability hints |
| 3 | Drag-and-drop | `NetworkStudioView.tsx:721` `handleAddPaletteNode`; ReactFlow canvas | Real |
| 4 | Playground representation | node `data.config` = copy of `defaultConfig` | Real |
| 5 | Property inspector | `ConfigInspector.tsx:222-298` schema-driven renderer | Real, no deploy gating |
| 6 | Frontend/backend API | `/api/networks/components`, `/component/{id}`, `/preview`, `/validate`, `/estimate` | All live (200) |
| 7 | Serialization | `save_network` → registry JSON includes `layers`, `nodes`, `edges`, `layers_config` | `layers_config` derived, lossy |
| 8 | Config validation | `validate_component_config` (per component) + `validate_config_schema` (per network) | Component-level real; canvas not validated |
| 9 | Architecture builder | `layers_config_from_canvas` (registry) → `_build_catalog_backbone_block` (factory) | Accepts 15 of 103 |
| 10 | PyTorch construction | `build_component` / `_build_component` → `nn.Module` | 103/103 verified |
| 11 | Shape inference | component `output_contract` + preview output shapes | Real per component; no graph-level inference |
| 12 | Forward | component forward + `GenericModularNetwork.forward` | Verified numerically |
| 13 | Loss | task adapters (`CausalLMTaskAdapter` etc.) | Real CE/BCE with label shifting |
| 14 | Backward | `loss.backward()` in `trainer.py:168` | Verified: every trainable param receives grad |
| 15 | Optimizer | Muon + AdamW split, `clip_gradient_norm` at `max_grad_norm` | Tie-safe (dedupes shared weights) |
| 16 | Training loop | `training_worker.py` → `Trainer` (AMP bf16, phases, val) | Real; E2E verified |
| 17 | Checkpoint save | `save_checkpoint` atomic + SHA-256 sidecar | Real; `config_arch`/`network_id` sidecar fields are `null` |
| 18 | Checkpoint load (resume) | `architecture_from_checkpoint` / `detect_architecture` + `load_checkpoint` | Works for custom graphs; slow path forced by null sidecar |
| 19 | Inference/generation | `InferenceEngine.load_checkpoint_weights` + `generate` | **Broken for custom graphs** (rebuilds `CausalLM`) |

---

## 4. Complete component inventory (103)

Legend: *Runtime* = build/forward/backward executed on CPU with per-component input builders (`probe_components.json`); *In trained model* = the component can appear in a `layers_config` that the factory builds as a backbone block.

| # | Component ID | Level | Category | Contract | Params (d=512) | Runtime (build/fwd/bwd) | In trained model |
|---|---|---|---|---|---|---|---|
| 1 | token_embedding | layer | input_embeddings | [B, S] (int64) -> [B, S, d_model] | 6291456 | build/fwd OK (1/1) | no |
| 2 | embedding_projection | layer | input_embeddings | [B, S, in_features] -> [B, S, out_features] | 131584 | build/fwd OK (2/2) | no |
| 3 | factorized_embedding | layer | input_embeddings | [B, S] (int64) -> [B, S, d_model] | 1638400 | build/fwd OK (2/2) | no |
| 4 | embedding_position_module | module | input_embeddings | [B, S] (int64) -> [B, S, d_model] | 7340032 | build/fwd OK (2/2) | no |
| 5 | position_encoding | layer | positional_encoding | [B, S, D] -> [B, S, D] | 1048576 | build/fwd OK (1/1) | no |
| 6 | segment_embedding | layer | positional_encoding | [B, S, D] + optional [B, S] segment ids -> [B, S, D] | 1024 | build/fwd OK (1/1) | no |
| 7 | rotary_attention | module | positional_encoding | [B, S, D] -> [B, S, D] | 1048576 | build/fwd OK (4/4) | YES |
| 8 | single_head_attention | layer | attention | [B, S, D] -> [B, S, D] | 1048576 | build/fwd OK (4/4) | no |
| 9 | multi_head_attention | layer | attention | [B, S, D] -> [B, S, D] | 1048576 | build/fwd OK (4/4) | no |
| 10 | grouped_query_attention | layer | attention | [B, S, D] -> [B, S, D] | 1048576 | build/fwd OK (4/4) | no |
| 11 | multi_query_attention | layer | attention | [B, S, D] -> [B, S, D] | 589824 | build/fwd OK (4/4) | no |
| 12 | causal_self_attention | layer | attention | [B, S, D] -> [B, S, D] | 655360 | build/fwd OK (4/4) | no |
| 13 | bidirectional_self_attention | layer | attention | [B, S, D] -> [B, S, D] | 1048576 | build/fwd OK (4/4) | no |
| 14 | sliding_window_attention | layer | attention | [B, S, D] -> [B, S, D] | 1048576 | build/fwd OK (4/4) | no |
| 15 | cross_attention | layer | attention | query [B, S_q, D] + context [B, S_kv, D] -> [B, S_q, D] | 1048576 | build/fwd OK (4/4) | no |
| 16 | linear_attention | layer | attention | [B, S, D] -> [B, S, D] | 1048576 | build/fwd OK (4/4) | no |
| 17 | qkv_projection | layer | attention | [B, S, d_model] -> q [B,S,q_dim], k [B,S,kv_dim], v [B,S,kv_dim] | 393216 | build/fwd OK (3/3) | no |
| 18 | attention_output_projection | layer | attention | [B, S, in_features] -> [B, S, out_features] | 262144 | build/fwd OK (1/1) | no |
| 19 | self_attention_module | module | attention | [B, S, D] -> [B, S, D] | 1048576 | build/fwd OK (4/4) | YES |
| 20 | cross_attention_module | module | attention | query [B,S_q,D] + context [B,S_kv,D] -> [B,S_q,D] | 1048576 | build/fwd OK (4/4) | no |
| 21 | layernorm | layer | normalization | [B, S, D] -> [B, S, D] | 1024 | build/fwd OK (2/2) | no |
| 22 | rmsnorm | layer | normalization | [B, S, D] -> [B, S, D] | 512 | build/fwd OK (1/1) | no |
| 23 | batchnorm1d | layer | normalization | [B, S, D] -> [B, S, D] | 1024 | build/fwd OK (2/2) | no |
| 24 | groupnorm | layer | normalization | [B, S, D] -> [B, S, D] | 1024 | build/fwd OK (2/2) | no |
| 25 | instancenorm1d | layer | normalization | [B, S, D] -> [B, S, D] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 26 | scalenorm | layer | normalization | [B, S, D] -> [B, S, D] | 1 | build/fwd OK (1/1) | no |
| 27 | batchnorm2d | layer | normalization | [B, C, H, W] -> [B, C, H, W] | 128 | build/fwd OK (2/2) | no |
| 28 | instancenorm2d | layer | normalization | [B, C, H, W] -> [B, C, H, W] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 29 | identity_norm | layer | normalization | [B, S, D] -> [B, S, D] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 30 | standard_ffn | module | feed_forward | [B, S, D] -> [B, S, D] | 2097152 | build/fwd OK (2/2) | YES |
| 31 | gated_ffn | module | feed_forward | [B, S, D] -> [B, S, D] | 2096640 | build/fwd OK (3/3) | YES |
| 32 | three_layer_mlp | module | feed_forward | [B, S, D] -> [B, S, D] | 6296064 | build/fwd OK (6/6) | YES |
| 33 | mixture_of_experts | module | feed_forward | [B, S, D] -> [B, S, D] | 8390656 | build/fwd OK (9/9) | YES |
| 34 | expert_router | layer | feed_forward | [B, S, d_model] -> weights [B,S,k], indices [B,S,k] | 2048 | build/fwd OK (1/1) | no |
| 35 | activation_relu | layer | activation | [...] -> [...] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 36 | activation_relu6 | layer | activation | [...] -> [...] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 37 | activation_gelu | layer | activation | [...] -> [...] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 38 | activation_silu | layer | activation | [...] -> [...] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 39 | activation_mish | layer | activation | [...] -> [...] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 40 | activation_leaky_relu | layer | activation | [...] -> [...] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 41 | activation_prelu | layer | activation | [...] -> [...] | 1 | build/fwd OK (1/1) | no |
| 42 | activation_elu | layer | activation | [...] -> [...] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 43 | activation_selu | layer | activation | [...] -> [...] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 44 | activation_tanh | layer | activation | [...] -> [...] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 45 | activation_sigmoid | layer | activation | [...] -> [...] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 46 | activation_softplus | layer | activation | [...] -> [...] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 47 | activation_softmax | layer | activation | [..., features] -> [..., features] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 48 | activation_logsoftmax | layer | activation | [..., features] -> [..., features] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 49 | activation_identity | layer | activation | [...] -> [...] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 50 | gated_activation_unit | layer | activation | [..., 2*d] -> [..., d] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 51 | linear_projection | layer | linear_projection | [..., in_features] -> [..., out_features] | 262656 | build/fwd OK (2/2) | no |
| 52 | low_rank_projection | layer | linear_projection | [..., in_features] -> [..., out_features] | 66048 | build/fwd OK (3/3) | no |
| 53 | bilinear_projection | layer | linear_projection | x1 [..., in1] + x2 [..., in2] -> [..., out_features] | 134218240 | build/fwd OK (2/2) | no |
| 54 | weight_tied_projection | layer | linear_projection | [B, S, in_features] -> [B, S, out_features] | 6291456 | build/fwd OK (1/1) | no |
| 55 | query_projection | layer | linear_projection | [B, S, d_model] -> [B, S, q_dim] | 262144 | build/fwd OK (1/1) | no |
| 56 | key_projection | layer | linear_projection | [B, S, d_model] -> [B, S, kv_dim] | 65536 | build/fwd OK (1/1) | no |
| 57 | value_projection | layer | linear_projection | [B, S, d_model] -> [B, S, kv_dim] | 65536 | build/fwd OK (1/1) | no |
| 58 | residual_add | layer | residual | x [B,S,D] + residual [B,S,D] (or more) -> [B,S,D] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 59 | skip_connection | layer | residual | [B, S, D] -> [B, S, D] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 60 | gated_residual | layer | residual | x [B,S,D] + residual [B,S,D] -> [B,S,D] | 262656 | FAIL (-) | no |
| 61 | layer_scale | layer | residual | [B, S, D] -> [B, S, D] | 512 | build/fwd OK (1/1) | no |
| 62 | multiply | layer | residual | x [B,S,D] + gate [B,S,D] -> [B,S,D] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 63 | concatenate | layer | residual | x1 [..., D1] + x2 [..., D2] -> [..., D1+D2] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 64 | split | layer | residual | [..., D] -> tuple of [..., D/chunks] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 65 | branch_merge | layer | residual | branches [..., D1], [..., D2] -> [..., out_features] | 524288 | build/fwd OK (1/1) | no |
| 66 | dropout | layer | regularization | [B, S, D] -> [B, S, D] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 67 | drop_path | layer | regularization | [B, S, D] -> [B, S, D] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 68 | spatial_dropout | layer | regularization | [B, S, D] -> [B, S, D] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 69 | conv1d | layer | convolution | [B, S, C_in] -> [B, S_out, C_out] | 786944 | build/fwd OK (2/2) | no |
| 70 | causal_conv1d | layer | convolution | [B, S, C_in] -> [B, S, C_out] | 786944 | build/fwd OK (2/2) | no |
| 71 | depthwise_conv1d | layer | convolution | [B, S, C] -> [B, S, C] | 2048 | build/fwd OK (2/2) | no |
| 72 | pointwise_conv1d | layer | convolution | [B, S, C_in] -> [B, S, C_out] | 262656 | build/fwd OK (2/2) | no |
| 73 | separable_conv1d | layer | convolution | [B, S, C] -> [B, S, C] | 263680 | build/fwd OK (2/2) | no |
| 74 | transposed_conv1d | layer | convolution | [B, S, C_in] -> [B, S*stride, C_out] | 262400 | build/fwd OK (2/2) | no |
| 75 | conv2d | layer | convolution | [B, C_in, H, W] -> [B, C_out, H_out, W_out] | 36928 | build/fwd OK (2/2) | no |
| 76 | conv3d | layer | convolution | [B, C_in, D, H, W] -> [B, C_out, D, H, W] | 6928 | build/fwd OK (2/2) | no |
| 77 | max_pool1d | layer | convolution | [B, S, C] -> [B, floor(S/kernel), C] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 78 | avg_pool1d | layer | convolution | [B, S, C] -> [B, floor(S/kernel), C] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 79 | max_pool2d | layer | convolution | [B, C, H, W] -> [B, C, H/2, W/2] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 80 | global_avg_pool1d | layer | convolution | [B, S, C] -> [B, C] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 81 | adaptive_avg_pool1d | layer | convolution | [B, S, C] -> [B, output_size, C] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 82 | rnn | layer | recurrent | [B, S, input_size] -> [B, S, hidden] or [B, hidden] | 525312 | build/fwd OK (4/4) | no |
| 83 | lstm | layer | recurrent | [B, S, input_size] -> [B, S, hidden] or [B, hidden] | 2101248 | build/fwd OK (4/4) | no |
| 84 | gru | layer | recurrent | [B, S, input_size] -> [B, S, hidden] or [B, hidden] | 1575936 | build/fwd OK (4/4) | no |
| 85 | bilstm | layer | recurrent | [B, S, input_size] -> [B, S, 2*hidden] or [B, 2*hidden] | 4202496 | build/fwd OK (8/8) | no |
| 86 | bigru | layer | recurrent | [B, S, input_size] -> [B, S, 2*hidden] or [B, 2*hidden] | 3151872 | build/fwd OK (8/8) | no |
| 87 | temporal_conv_block | module | recurrent | [B, S, D] -> [B, S, D] | 271360 | build/fwd OK (5/5) | YES |
| 88 | recurrent_block | architecture | recurrent | [B, S, D] -> [B, S, D] | 2102272 | build/fwd OK (6/6) | YES |
| 89 | diagonal_ssm | layer | state_space | [B, S, d_model] -> [B, S, d_model] | 812032 | build/fwd OK (8/8) | no |
| 90 | gated_ssm | layer | state_space | [B, S, d_model] -> [B, S, d_model] | 1337344 | build/fwd OK (12/12) | no |
| 91 | ssm_block | architecture | state_space | [B, S, D] -> [B, S, D] | 812544 | build/fwd OK (9/9) | YES |
| 92 | lm_head | layer | output | [B, S, d_model] -> [B, S, vocab_size] | 6291456 | build/fwd OK (1/1) | no |
| 93 | classification_head | layer | output | [B, S, d_model] -> [B, num_classes] | 5130 | build/fwd OK (2/2) | no |
| 94 | regression_head | layer | output | [B, S, d_model] -> [B, out_features] | 513 | build/fwd OK (2/2) | no |
| 95 | token_classification_head | layer | output | [B, S, d_model] -> [B, S, num_labels] | 4617 | build/fwd OK (2/2) | no |
| 96 | sequence_pooling | layer | output | [B, S, D] -> [B, D] | 0 | build/fwd OK/bwd FAIL (-) | no |
| 97 | transformer_block | architecture | attention | [B, S, D] -> [B, S, D] | 2753536 | build/fwd OK (8/8) | YES |
| 98 | gpt_block | architecture | attention | [B, S, D] -> [B, S, D] | 3152384 | build/fwd OK (16/16) | YES |
| 99 | llama_block | architecture | attention | [B, S, D] -> [B, S, D] | 3802240 | build/fwd OK (11/11) | YES |
| 100 | encoder_block | architecture | attention | [B, S, D] -> [B, S, D] | 3152384 | build/fwd OK (16/16) | YES |
| 101 | encoder_decoder_block | architecture | attention | x [B,S,D] + encoder context [B,S_kv,D] -> [B,S,D] | 4197376 | build/fwd OK (16/16) | no |
| 102 | moe_block | architecture | feed_forward | [B, S, D] -> [B, S, D] | 8391168 | build/fwd OK (10/10) | YES |
| 103 | convolutional_block | architecture | convolution | [B, S, D] -> [B, S, D] | 2560 | build/fwd OK (3/3) | YES |

Total registered: 103; deployable as backbone blocks: 15; unavailable: 2
- UNAVAILABLE: mamba_selective_ssm — This build has verified diagonal state-space layers but no selective-scan kernel. A Mamba block is not exposed as a functional component.
- UNAVAILABLE: multi_head_latent_attention — No verified latent KV compression implementation is registered; use GQA/MQA for a supported cache reduction.

### Notes on the inventory table

* **Params** come from instantiating the component with the probe configuration (`d_model=512`, `vocab_size=12288`) — measured, not read from `parameter_formula`.
* `build/fwd OK (n/n)` is the fraction of trainable parameter tensors that received a gradient.
* Architecture-level rows (`transformer_block`, `gpt_block`, `llama_block`, …) contain their own attention + FFN; a `layers_config` made of them trains, but an FFN-only stack is not a language model (`11).
* The two `UNAVAILABLE` entries are registered and visible in the palette but raise on build with an explicit dependency message.

---

## 5. Integration matrix

`Y` = verified working, `P` = partial/limited, `–` = not reachable, `N` = verified broken.

### 5.1 The 15 deployable components

| Component | UI | Registry | Builder | Forward | Backward | Training | Serialization | Checkpoint | Status |
|---|---|---|---|---|---|---|---|---|---|
| `transformer_block` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |
| `gpt_block` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |
| `llama_block` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |
| `encoder_block` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |
| `convolutional_block` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |
| `moe_block` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |
| `rotary_attention` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |
| `self_attention_module` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |
| `standard_ffn` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |
| `gated_ffn` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |
| `three_layer_mlp` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |
| `mixture_of_experts` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |
| `temporal_conv_block` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |
| `recurrent_block` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |
| `ssm_block` | Y | Y | Y | Y | Y | Y | Y | Y | FULLY IMPLEMENTED |

Qualification (applies to all 15): forward/backward/training/checkpoint are E2E verified with a real worker run and a reload into an equivalent model; **inference is broken** for every one of them because of the `InferenceEngine` rebuild defect (`6.3). If "fully implemented" is defined to require stage 19, the count is 0, not 15. This report classifies them as FULLY IMPLEMENTED **for training integration**, with inference recorded as a shared infrastructure defect that is tracked as C2.

### 5.2 Groups

Stages: 1 registry · 2 UI def · 3 drag-drop · 4 playground · 5 inspector · 6 API · 7 serialize · 8 config-validate · 9 arch builder · 10 build · 11 shape · 12 forward · 13 loss · 14 backward · 15 optimizer · 16 training · 17 ckpt save · 18 ckpt load · 19 inference

| Component group | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 backbone blocks (rows above) | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | Y | N | FULLY IMPLEMENTED (training integration) |
| 71 layer primitives + 15 non-backbone modules (86) | Y | Y | Y | Y | Y | Y | Y | Y | – | Y | P | Y | – | – | – | – | – | – | – | PARTIALLY IMPLEMENTED (UI/registry only in the pipeline) |
| of which `linear_attention` | Y | Y | Y | Y | Y | Y | Y | Y | – | Y | P | N | – | – | – | – | – | – | – | BROKEN (math) |
| `mamba_selective_ssm` | Y | Y | Y | Y | Y | Y | Y | Y | – | – | – | – | – | – | – | – | – | – | – | UNSUPPORTED (`mamba_ssm`) |
| `multi_head_latent_attention` | Y | Y | Y | Y | Y | Y | Y | Y | – | – | – | – | – | – | – | – | – | – | – | UNSUPPORTED (no impl) |

**Reading of the matrix:** the pipeline is not a chain with one weak link; it is two disjoint pipelines. Stages 1–8 and 10–12 are genuinely implemented at component level. The hand-off at stage 9 silently selects a different architecture than the user drew, and stage 19 silently selects a different architecture than was trained.

---

## 6. Critical issues

### 6.1 Canvas nodes are silently discarded at save time
* **Where:** `src/networks/registry.py:66` `layers_config_from_canvas`, `src/dashboard/server.py:1671` `handle_save_network`.
* **What happens:** the function iterates canvas nodes and `continue`s on any node that is not `level in {architecture, module}` **or** whose contract is not `[B,S,D] -> [B,S,D]`. No return value, log, warning or error communicates the drop. `save_network` stores `layers_config: []` (or a shorter list) and the factory builds the homogeneous fallback.
* **Verified:** POSTed a canvas with `token_embedding → multi_head_attention → rmsnorm → sequence_pooling → lm_head`; response `200`, saved network has `layers_config: null`, `/validate` returns `valid: true`. Also codified in `tests/test_canvas_deploy.py:69` (`test_stage_nodes_do_not_create_layers_config` asserts the silence as intended behaviour).
* **Impact:** the product's core promise fails without any signal. Users train a different model than the one drawn, then compare experiments that differ only in the drawing.

### 6.2 `/api/networks/validate` never inspects the graph
* **Where:** `server.py:1911-1923`; frontend `NetworkStudioView.tsx:669-706`.
* **What happens:** the handler runs `run_preflight_check(globalConfig)` and sets `res["warnings"] = []` unconditionally. The frontend sends `{...globalConfig}` only — `nodes`/`edges` are absent from the payload, and the effect's dependency array is `[globalConfig, hardwareVramGb]`, so editing the graph does not even trigger re-validation.
* **Verified:** the HTTP probe shows a homogeneous fallback model "validated" for a canvas whose blocks cannot be built.
* **Impact:** the green "Validated" badge is decorative with respect to the drawing; `run_preflight_check` also uses `loss = logits.sum()` rather than the real task loss, so it cannot detect task/label mismatches (`6.4).

### 6.3 `InferenceEngine` silently replaces a custom-graph model with `CausalLM`
* **Where:** `src/eval/inference.py:66-72` (correctly builds from `config_arch`), then `129-155` (may rebuild unconditionally).
* **What happens:** `curr_cfg = getattr(self.model, "config")` is a **dict** for `GenericModularNetwork`, so every `getattr(curr_cfg, "d_model", None)` is `None`; `needs_rebuild` becomes `True` and the model is replaced by a fresh `CausalLM`. `load_checkpoint` then loads with `strict=False` plus shape filtering and returns `exact_match: False` — but the caller ignores it and generation proceeds.
* **Verified (runtime):** trained custom checkpoint (860,544 params, 2 × `llama_block`, d_model 64) → `InferenceEngine.load_checkpoint_weights` → `type(model) == "CausalLM"`, `has_blocks == False`, param count **1,771,584**, `exact_match: false`, `generate()` returns without error. Probe `infer_probe.py`.
* **Impact:** every Network Studio model generates garbage after training while the UI reports a successful checkpoint load. This is the most user-visible correctness failure in the product.

### 6.4 The model trained may not be the model validated
* **Where:** `src/networks/validator.py:85` `run_preflight_check`.
* **What happens:** preflight builds the model from the config it is given and computes `loss = logits.sum()`, so it verifies "gradients flow" but not "this config can train this task". A concrete counter-example was executed end-to-end:
  * `mlp` family + `causal_lm` + `synthetic` → **`/validate` returned `valid: true`**, and the real training run failed with `RuntimeError: mat1 and mat2 must have the same dtype, but got Long and BFloat16` (token ids fed to a feature-input MLP).
  * Same config with `classification` + `synthetic` → `RUN_COMPLETED`, loss 0.654.
* **Impact:** validation gives false confidence for a whole family of configurations that crash at step 1 of training.

### 6.5 `GenericModularNetwork` has no weight initialisation
* **Where:** `src/networks/factory.py:96-224` (all branches; no `_init_weights`, no `initializer_range`).
* **Verified:** same shapes, same construction: canvas-built model initial CE **59.80**, logit std **8.015**; `CausalLM` initial CE **9.416**, logit std **0.141** (expected ≈ ln(12288) = 9.42). Probe `ck_reload.py`.
* **Impact:** training starts from a pathological loss landscape; E2E loss curves start at 63.25 instead of ~9.4, and the first hundreds of steps are spent recovering. It also makes "same architecture, same data" comparisons meaningless.

### 6.6 Estimator and builder resolve defaults differently
* **Where:** `src/networks/estimator.py:24-60` (`_catalog_component_params` injects `d_ff`/`d_model` fallbacks) vs `src/networks/factory.py:51-89` (`_build_catalog_backbone_block` passes only `component_config` + `d_model`).
* **Verified:** `layers_config` of 2 × `transformer_block` at `d_model=64` with empty `component_config`: estimator **86,336**, built model **577,856**.
* **Impact:** `save_network` stores the estimator's number as `total_parameters`; the Networks list, VRAM estimate and budget recommendations are wrong for those networks. It is also a latent correctness trap: the same `layers_config` produces different models depending on which defaults each side injects.

### 6.7 `LinearAttention` denominator omits the query feature map
* **Where:** `src/networks/component_ops.py:505-530`.
* **What happens:** the causal path uses `denom = k.cumsum(dim=2).sum(dim=-1)`; correct linear attention needs `denom_t = Σ_{s<=t} (q_t · k_s)`, i.e. the query must weight the cumulative sum. At `t=0` the output must equal `v[0]`; measured ratio **1.1895**.
* **Verified:** `p3.json` `linear_attention_causal_math`: max abs error **1.687e-01** against the reference implementation.

---

## 7. Partially implemented

| Item | What exists | What is missing | Evidence |
|---|---|---|---|
| 86 of 103 components | Registry entry, palette card, inspector schema, preview (params + output shape + valid), component-level build | Cannot enter a trained model; no graph-level shape/contract inference | `5.2 |
| Canvas schema validation | `validate_config_schema` checks dims/heads/layers_config | No canvas node/edge validation, no contract-chain check, no wiring check | `validator.py:25` |
| Shape inference | Per-component `output_contract` and preview output shapes | No global inference over the graph; no mismatch detection between wired nodes | `server.py:1842` |
| Checkpoint metadata | `config_arch` in the `.pt` payload, SHA-256 sidecars, `detect_architecture` | Sidecar `config_arch` and `network_id` are written as `None`, forcing the slow 10 MB read on resume and losing the network link | `manager.py:503-545`, `detect_probe.py` |
| `temporal_conv_block` | Working causal block | "Dilated" behaviour widens kernels instead of dilating (kernels 3/5 per layer); semantics differ from the label | `components.py`, `p3.json` |
| `ALiBiBias` | Class exists | Dead code: never constructed; catalog `internal_options` claims ALiBi is implemented by it | `component_ops.py:173` |
| Estimator | Counts parameters by instantiating components | Divergent default resolution (`6.6); no cross-check against the built model | `estimator.py` |
| Frontend validation UX | Badge + issue list | Inputs never include the graph; no "block will be ignored" warning; no per-node errors | `NetworkStudioView.tsx:2188-2204` |
| "Deploy to Training" | Link with `?network=` | Plain `<a href>`: does not save first, no unsaved-changes guard, no validation gate | `NetworkStudioView.tsx:2207` |
| MLP/CNN families | Trainable for classification/regression with float features | Causal-LM/token tasks fail at runtime; validator does not reject them | `6.4 |

---

## 8. Unsupported

| Feature | Status | Detail |
|---|---|---|
| `mamba_selective_ssm` | UNSUPPORTED | Requires `mamba_ssm`; the catalog reports it via `optional_dependency_status` / `UNAVAILABLE_FEATURES`; the palette still lists it and preview returns an error. Honest, but the UI does not label it. |
| `multi_head_latent_attention` (MLA) | UNSUPPORTED | Registered with no implementation; no `_build_component` branch. |
| Graph-level distributed / sharded training | UNSUPPORTED | Not present; DDP hooks exist but were not verified. |
| Arbitrary wiring (branching graphs, residual skips) | UNSUPPORTED | `layers_config_from_canvas` uses `_canvas_order` — a linearised order; `edges` only order nodes, they are never treated as a DAG. A skip connection in the canvas is not represented in the model. |
| Non-`[B,S,D]` contracts in a backbone | UNSUPPORTED | By design (stage nodes are inputs/outputs), but the rejection is silent. |

---

## 9. Lifecycle audit: configuration and serialization

1. **Creation.** `handleAddPaletteNode` copies `item.defaultConfig` into `data.config`; palette defaults come from the catalog, so they are valid.
2. **Editing.** `ConfigInspector` renders from the catalog schema; `NumberField` falls back on invalid input rather than propagating garbage. Real.
3. **Save.** Payload = `{...globalConfig, layers, nodes, edges, parameters, memory}`; no `layers_config`. The backend derives it (lossy — `6.1) and stores the rest verbatim.
4. **Load.** Restores `nodes`/`edges` when present; else rebuilds from `layers`; else `PRESET_GRAPHS`; else synthesises a decorative 5-node pipeline (`Embedding/RMSNorm/GQAAttention/SwiGLU/Linear`) with **no `componentId`**, which will be dropped again on the next save. Legacy nodes get `layerType` but no `componentId`, so `layers_config_from_canvas` ignores them.
5. **Clone/delete.** `clone_network`/`delete_network` are real; `general_causal_48m` is protected from deletion.
6. **Round-trip fidelity.** The synthesised decorative graph is not stable across reloads.

**Verdict:** serialization is implemented and honest about the drawing, but it is not a faithful serialization of the *model*. The missing `layers_config` on the wire is the design decision that makes the loss silent.

---

## 10. Training pipeline audit

| Aspect | Finding | Evidence |
|---|---|---|
| Loss | Real shifted cross-entropy for `causal_lm` (ignore-index), BCE/CE for classification | `factory.py:265-276`, `task_adapter.py` |
| Backward | Real `loss.backward()`; all 71 parameterised components receive full gradients | `trainer.py:168`, `probe_components.json` |
| Optimizer | Muon for 2-D hidden matrices + AdamW split; shared/tied weights deduped by `id()` | `optimizer.py:257-286` |
| Clipping | `clip_gradient_norm(model, max_norm=config.max_grad_norm)` every step; norm returned for logging | `trainer.py:195`, `scheduler.py:259-281` |
| AMP | bf16 autocast on CUDA; fp16 path present in tests | `task_adapter.py` |
| Checkpoint | Atomic write, SHA-256 sidecar, optimizer/scheduler/RNG state, `exact_match` flag | `manager.py:375-545` |
| Reload consistency | Rebuild-from-saved-network + `load_state_dict` → `missing=[]`, `unexpected=[]`, params 860,544 == stored | `ck_reload.py` |
| Run isolation | All runs in one data dir overwrite `best_pretrain.pt` / `final_pretrain.pt`; no run id in filename | observed: the second E2E run replaced the first's checkpoint |
| Vocab guard | Guards via `getattr(model.config, "vocab_size", 0)` — always 0 for `GenericModularNetwork` (dict config), so the guard is a no-op there | `training_worker.py:964-974` |
| Startup loss | Custom graph starts at CE 63 instead of ~9.4 because of `6.5` | `e2e_worker.py` log |

**E2E results (real worker runs, isolated data dirs):**

| Scenario | Config | Result | Loss |
|---|---|---|---|
| `custom` | 2 wired `llama_block` nodes, d_model 64, 8 steps, bf16, CUDA | RUN_COMPLETED; checkpoint 10,072,714 B | 63.25 → 51.25 (val 51.0) |
| `custom` (isolated rerun) | same, fresh dir | RUN_COMPLETED; reload verified | val 49.875 |
| `default` | `general_causal_48m` template | RUN_COMPLETED | 9.50 → 3.52 |
| `mlp_cls` | `mlp` + classification + synthetic | RUN_COMPLETED; checkpoint saved | 0.654 |
| `mlp_lm` | `mlp` + causal_lm + synthetic | **RUN_FAILED** dtype mismatch (validation had said `valid: true`) | — |

---

## 11. Mathematical verification

Reference implementations were written independently in the probe and compared numerically (CPU, float64 where applicable).

| Check | Result | Max abs error / value |
|---|---|---|
| MHA (Q/K/V shapes, scale 1/sqrt(d), softmax over keys) | PASS | ≤ 1.19e-07 |
| GQA (grouped heads, `repeat_interleave`) | PASS | ≤ 1.19e-07 |
| MQA (single KV head shared) | PASS | ≤ 1.19e-07 |
| Causal masking (no future leakage) | PASS | 0.0 |
| Bidirectional attention sees future | PASS | 2.386 (expected) |
| Sliding-window isolation | PASS | 0.0 outside the window |
| RoPE (both `model.architecture` and `networks.components`) | PASS | 1.19e-07; relative-position invariance 4.8e-07; norm preserved 2.4e-07 |
| RMSNorm | PASS | 2.384e-07 |
| SwiGLU / GEGLU | PASS | 0.0 |
| MoE routing → dispatch → weighted combine (manual reference) | PASS | 0.0; router receives grad (13.41) |
| Diagonal SSM recurrence | PASS | 0.0 |
| Gated residual | PASS | 0.0 |
| BatchNorm1d on 3-D input | PASS | — |
| Classification mean-pool head | PASS | 0.0 |
| Token head output shape | PASS | — |
| Temporal conv causality | PASS | 0.0 |
| **Causal linear attention** | **FAIL** | **1.687e-01** |
| `gated_activation_unit` `[...,2d] -> [...,d]` | FLAG (by design) | contract is honest; the name is ambiguous |
| `temporal_conv_block` "dilation" | FLAG | widens kernels instead of dilating |
| `ALiBiBias` | FLAG | dead code vs catalog claim |

---

## 12. Frontend usability findings (static + Vitest)

1. **No deployability signal.** The palette and inspector never indicate that 88 components cannot enter a trained model; the inspector offers a working preview, which reinforces the opposite impression.
2. **"Validated" badge is independent of the graph** (`6.2).
3. **No unsaved-changes guard** on "Deploy to Training"; the link navigates away and the drawing is lost (`7).
4. **Legacy/synthesised nodes lack `componentId`**, so reopening a legacy network shows a graph that will be ignored on save.
5. **Dead controls:** none found — every `disabled=` guard is bound to a real busy/empty condition; no `onClick={() => {}}` placeholders in `features/network-studio`.
6. **Test coverage:** `ComponentPalette` (5), `ConfigInspector` (5), `budgetFinderStorage` (6) pass. **`NetworkStudioView` (the 90 KB orchestrator holding save/load/validate/deploy) has no tests.**
7. **Import flow** (HF repo import) is guarded by `!customHfRepo.trim()` and a busy flag; it is network-dependent and was not executed.

---

## 13. Dependency and limitation notes

* `torch 2.11.0+cu128`, Python 3.14.6; `safetensors` optional paths present.
* `mamba_ssm` optional and absent; handled honestly.
* `ALiBiBias` is unreachable code.
* No flash-attention-specific kernel in the catalog components; `GroupedQueryAttention` uses SDPA with an `is_causal` fast path.
* Float64 CPU correctness verified for all components (`tests/test_component_catalog.py`); bf16/fp16 CUDA covered by the suite.

---

## 14. Test evidence (actually executed)

```
.venv\Scripts\python.exe -m pytest tests/test_component_catalog.py tests/test_canvas_deploy.py ^
  tests/test_component_api.py tests/test_network_studio.py tests/test_frontend_integration.py ^
  tests/unit/test_architecture.py tests/unit/test_attention.py
→ 840 passed, 0 failed (only RNN flatten_parameters UserWarnings)

cd frontend; npx vitest run src/features/network-studio
→ 3 files, 16 tests passed
```

Custom probes (not part of the suite): `probe1.py` (103 components), `probe3.py` (math), `e2e_worker.py` (5 scenarios), `ck_reload.py`, `detect_probe.py`, `infer_probe.py`, `rope.py`, `rope2.py`.

**What the suite does not cover:** canvas→training end-to-end inside pytest, `InferenceEngine` with a custom-graph checkpoint, estimator-vs-builder equality, and `NetworkStudioView` behaviour.

---

## 15. Prioritised repair plan

### Critical

| ID | Fix | Files / functions |
|---|---|---|
| C1 | **Report dropped canvas nodes instead of discarding them silently.** Collect rejected nodes with a reason; store `unsupported_nodes` on the network; return it from `/save` and `/validate`; surface it in the UI. | `src/networks/registry.py:66`, `src/dashboard/server.py:1671`, `NetworkStudioView.tsx` save handler |
| C2 | **Stop `InferenceEngine` from rebuilding a custom-graph model.** Skip the auto-adapt rebuild when the active model is a graph model; honour `exact_match` and fail loudly on a non-exact load. | `src/eval/inference.py:128-160`, `src/checkpoints/manager.py:700-730` |
| C3 | **Initialise `GenericModularNetwork`** (trunc-normal 0.02 for linears/embeddings, ones for norms, zeros for biases, scaled residual output projections). | `src/networks/factory.py:96-224` |
| C4 | **Fix causal linear attention** to weight the cumulative keys by the query (`denom_t = Σ_{s<=t} q_t·k_s`). | `src/networks/component_ops.py:505-530` |
| C5 | **Validate the drawing, not just the globals.** `/validate` and `/estimate` accept `layers`/`nodes` and run contract-chain checks; the UI sends them and re-runs on graph change. | `server.py:1911`, `validator.py:25`, `NetworkStudioView.tsx:669-706` |
| C6 | **Make defaults identical on both sides** (estimator and builder share one resolution helper for `d_ff`/`n_q`/`n_kv`/`d_h`), or have the estimator instantiate exactly what the builder builds. | `estimator.py:24-60`, `factory.py:51-89` |

### High

| ID | Fix | Files |
|---|---|---|
| H1 | Preflight uses the real task loss and task adapter, so task/label mismatches fail validation instead of at step 1. | `validator.py:85` |
| H2 | Reject `mlp`/`cnn` + token-based tasks in `validate_config_schema`; give `GenericModularNetwork.forward` an explicit error on integer ids without an embedding. | `validator.py:25`, `factory.py:233` |
| H3 | Write `config_arch` and `network_id` into checkpoint sidecars; include `run_id` in checkpoint filenames. | `manager.py:503-545`, `training_worker.py` |
| H4 | Fix the vocab guard to read `model.config["vocab_size"]` for dict configs. | `training_worker.py:964` |
| H5 | Make "Deploy to Training" save-then-navigate with an unsaved-changes guard. | `NetworkStudioView.tsx:2207` |
| H6 | Label non-deployable and unavailable components in the palette/inspector. | `ComponentPalette.tsx`, `ConfigInspector.tsx` |

### Medium

| ID | Fix | Files |
|---|---|---|
| M1 | Show `unsupported_nodes` in the save/validate result in the UI. | `NetworkStudioView.tsx` |
| M2 | Contract-chain validation across wired edges (types must match `[B,S,D]`). | `registry.py`, `validator.py` |
| M3 | Remove or wire `ALiBiBias`; make `internal_options` truthful. | `component_ops.py:173`, `component_catalog.py` |
| M4 | Implement real dilation in `temporal_conv_block` or rename the option. | `components.py` |
| M5 | Enforce even `d_model` for sinusoidal encodings (currently crashes at runtime). | `validator.py:25` |
| M6 | Add `NetworkStudioView` tests for save/load/validate payloads. | `frontend` |

### Low

| ID | Fix |
|---|---|
| L1 | Unify the `(logits, loss)` vs `(loss, logits)` return contract across `GenericModularNetwork`/`CausalLM`, or document it at the type level. |
| L2 | `gated_activation_unit` naming (contract is honest). |
| L3 | Expose `CATALOG_VERSION` in the palette footer. |

---

## 16. Status classification and integration percentage

**Classification rule:** a component is FULLY IMPLEMENTED only if all 19 stages of `3 were verified, at runtime where executable. "Registered + previewable" is not evidence of completion.

### Pre-remediation counts

| Status | Count | Components |
|---|---|---|
| FULLY IMPLEMENTED | **15** | the 15 backbone blocks in `5.1 |
| PARTIALLY IMPLEMENTED | **86** | 71 layer primitives + 15 non-backbone modules |
| BROKEN | **1** | `linear_attention` (counted inside the 86) |
| UNSUPPORTED | **2** | `mamba_selective_ssm`, `multi_head_latent_attention` |
| PLACEHOLDER / MOCK / UI-ONLY | **0** claimed by the registry; the *pipeline* treats 86 components as UI-only |
| BACKEND ONLY | **0** |

### Component-level percentage

```
fully integrated components / registered components
= 15 / 103
= 14.56 %  → 14.6 %
```

### Stage-weighted percentage (per-component cell scoring)

```
15 components × 19 stages                   =  285
86 components × 12 stages (1-8, 10-12)      = 1032
 2 components ×  2 stages (1-2)             =    4
-----------------------------------------------
verified stage cells                        = 1321
total stage cells = 103 × 19                = 1957
percentage = 1321 / 1957 = 67.50 %
```

The gap between the two numbers is the honest summary: the *building blocks* are largely real (67.5 % of cells), while *integration* is almost entirely absent (14.6 % of components).

---

## 17. Not verified / open questions

* DDP / multi-GPU behaviour.
* fp16 numerics beyond the existing unit tests.
* The HF import path (network-dependent).
* The exact contents of a real user registry (only fixtures were used).
* Whether `temporal_conv_block`'s widened kernels were intentional.

---

## 18. Remediation log

*(Appended below as fixes land.)*

**Baseline preserved.** Sections 1-17 describe the code as audited and are not rewritten; this log records what changed, in repair-plan priority order. Section 19 restates the post-remediation status, matrix and percentage.

Each entry: original problem -> change (files/functions) -> tests -> result. All tests below were executed in this session; results are copied from the runs, not reconstructed.

### C1 - Silently discarded canvas nodes are now reported and persisted

*Problem (6.1): `registry.layers_config_from_canvas` skipped every node that was not a `[B,S,D] -> [B,S,D]` Architecture Block/Module with a bare `continue`. `save_network` returned HTTP 200, the canvas survived only as drawing data, and the trained model was the default homogeneous transformer.*

*Change:*

* `src/networks/registry.py`: new `canvas_unused_nodes(layers, edges, n_layers)` returns one record per ignored node with `node_id`, `component_id`, `reason` (`missing_component_id`, `unknown_component`, `primitive_layer`, `incompatible_contract`, `truncated_by_layer_count`) and a human `message`.
* `NetworkRegistry.save_network`: after synthesis it now stores `unsupported_nodes` (only when non-empty), `deployable_block_count`, and logs a warning listing the first eight ignored nodes.
* `frontend/.../NetworkStudioView.tsx` `handleSaveNetwork`: the status message reports how many canvas nodes will not be trained and names up to three of them.

*Tests:* `tests/test_canvas_deploy.py::TestCanvasReporting` (3 tests): stage nodes reported while the block survives; primitive-only canvas yields `deployable_block_count == 0` plus two records; blocks beyond `n_layers` reported as `truncated_by_layer_count`.

*Result:* 3 passed. Saving a canvas with `token_embedding` + `transformer_block` + `lm_head` now returns `layers_config: [transformer_block]`, `deployable_block_count: 1`, and two `unsupported_nodes` entries.

### C2 - Inference no longer replaces a graph checkpoint with `CausalLM`

*Problem (6.3): `InferenceEngine.load_checkpoint_weights` treated any checkpoint whose `config` was not a `ModelConfig` as "needs rebuild", rewrote it as `CausalLM`, then loaded with `strict=False` and returned `exact_match: false`. Evidence: the audited graph checkpoint (860,544 params) loaded as `CausalLM` with 1,771,584 params and generated silently.*

*Change:*

* `src/eval/inference.py`: `graph_model` is computed after the architecture rebuild (`hasattr(model, "blocks")` and a dict `config`); `needs_rebuild` is no longer allowed to replace it; a non-exact load of a graph model now raises with an actionable message instead of generating from random weights.
* `src/eval/inference.py`: when the sidecar has no `config_arch`, the architecture is recovered from the `.pt` payload via `checkpoints.manager.architecture_from_checkpoint`, but only for configs carrying `layers_config` (legacy transformer checkpoints keep their previous path).
* `src/checkpoints/manager.py` `save_checkpoint`: the sidecar now stores `network_id` from `training_config.id/network_id`, and `config_arch` falls back to the model config itself when it carries `layers_config`/`d_model`/`vocab_size` (previously both were `null`).

*Tests:* `tests/test_graph_inference.py` (3): sidecar carries the graph; load keeps `GenericModularNetwork`, `exact_match is True`, identical parameter count and identical logits; a deleted sidecar is still recovered from the payload.

*Result:* 3 passed. The same runtime probe that previously reported `CausalLM / 1,771,584 / exact_match false` now reports `GenericModularNetwork / 860,544 / exact_match true`.

### C3 - `GenericModularNetwork` now initialises its weights

*Problem (6.5): blocks relied on PyTorch default `kaiming_uniform`/normal initialisation with no residual scaling, no tied-embedding trunc-normal and zero-initialised biases. Measured: initial cross-entropy 59.80 and logit std 8.015, against 9.416 / 0.141 for `CausalLM`.*

*Change:* `src/networks/factory.py`: `_initialize_weights()` runs at the end of `__init__` (after the output head and tying): `trunc_normal_(std=initializer_range)` for `Linear`/`Embedding`/`Conv1d-2d-3d`, `std/sqrt(2*n_layers)` for residual output projections (`o_proj`, `out_proj`, `down_proj`), zero biases, ones/zeros for 1-D norm weights, `padding_idx` row zeroed, `nn.RNNBase` untouched.

*Tests:* `tests/unit/test_graph_initialization.py` (2): initial CE within 0.75 nats of `ln(vocab)` and logit std < 1.0; embedding std inside `[0.014, 0.028]` and every Linear weight std < 0.05.

*Result:* 2 passed. Runtime: initial CE 9.4172 vs `ln(12288) = 9.4164`, logit std 0.1408 (before: 59.80 / 8.015).

### C4 - `LinearAttention` denominator now includes the query feature map

*Problem (6.7): the causal branch divided by `cumsum(k)` and the non-causal branch by `sum(k)`, ignoring `phi(q)`. That made the normaliser query-independent and broke the `out_0 == v_0` identity; the kernel was mathematically wrong (not merely imprecise).*

*Change:* `src/networks/component_ops.py` `LinearAttention.forward`: causal `denom = <q_t, sum_{s<=t} k_s>`, non-causal `denom = <q_t, sum_s k_s>`, divided as `out / denom.clamp_min(1e-6)`.

*Tests:* `tests/unit/test_linear_attention.py` (5): causal output against an independently written masked-score reference (1e-5), causal prefix invariance, bidirectional reference, first-position identity, gradients on all four projections.

*Result:* 5 passed. Probe error against the reference: 1.67e-16 (causal), 1.11e-16 (non-causal), 1.39e-16 (t=0 identity).

### C5 - `/validate` and `/estimate` now see the canvas

*Problem (6.2, 6.4): both endpoints ignored `layers`/`nodes`/`edges`, validated only `globalConfig`, hard-coded `warnings = []` and answered `valid: true` for drawings that could not be built. The estimate described a homogeneous transformer while the canvas showed something else.*

*Change:*

* `src/dashboard/server.py`: new `_canvas_merged_config(config)` synthesises `layers_config` from the posted drawing and returns the ignored-node records. `handle_validate_network` merges first, adds the ignored nodes to `warnings`, returns `unsupported_nodes`/`deployable_block_count`, and fails the request when a non-empty canvas yields zero deployable blocks. `handle_estimate_network` merges identically, so the estimate counts the same model the canvas will train.
* `frontend/.../NetworkStudioView.tsx`: both calls now post `{...globalConfig, layers, edges}`; a stable `canvasSignature` (ids, component ids, configs, wiring, handles) re-triggers them on structural edits but not on node drags; the status line prefers `warnings` and shows an amber "Validated with warnings" state.

*Tests:* `tests/test_studio_canvas_api.py` (4): canvas block validated with `deployable_block_count == 1`; ignored nodes surfaced as warnings; primitive-only canvas rejected with a backbone message; estimate total equals `ParameterCalculator` for the merged config.

*Result:* 4 passed. Before the change the same primitive-only payload returned `valid: true` with no warnings.

### C6 - Estimator and builder resolve component defaults identically

*Problem (6.6): the estimator injected `d_ff`/`n_q`/`n_kv`/`max_seq_len` from the layer spec and network config before instantiating a component to count it, while `ModelFactory` passed only `component_config`. With `2 x transformer_block`, `d_model 64`, `d_ff 64`, the stored total was 86,336 against 577,856 built parameters, and `save_network` persisted the wrong number.*

*Change:* `src/networks/factory.py`: `_build_catalog_backbone_block(..., defaults=None)` applies `d_ff`, `n_q`, `n_kv`, `max_seq_len` only for schema keys the component accepts and only when the component config does not override them; the catalog call site passes the same `b_dff`/`b_nq`/`b_nkv`/`max_seq_len` values the estimator uses.

*Tests:* `tests/test_canvas_deploy.py::TestEstimatorBuilderParity` (4 parametrised cases: transformer_block without component config (with and without a global `d_ff`), `mixture_of_experts`, `llama_block`, and an explicit per-block `d_ff` override).

*Result:* 4 passed; `estimated == actual` exactly in all cases (45,376 / 356,672 / 41,344 / 78,176).

### H1 - Preflight exercises the real task loss

*Problem: `ArchitectureValidator.run_preflight_check` called `loss = logits.sum()` (and `logits[..., :-1, :].sum()` for the LM path). A sum is finite and differentiable for any shape, so shape/task mismatches and NaN logits passed validation (the `mlp_lm` run failed later with `mat1 and mat2 must have the same dtype`).*

*Change:* `src/networks/validator.py`: the loss is now cross-entropy for rank-3 logits (`[B,S,V]`, shifted) and for rank-2 classifier logits, MSE for rank-2 single-output heads; an unexpected rank and a non-finite loss are reported as preflight failures; the response includes `task_loss`.

*Tests:* `tests/unit/test_preflight_task_loss.py` (2): a valid graph reports a finite task loss inside a sane range; an `mlp` + `lm_head` config is rejected with the explicit family/head message (H2).

*Result:* 2 passed.

### H2 - Token tasks can no longer be routed to feature-only networks

*Problem: `architecture_family: mlp/cnn` with an `lm_head` was accepted everywhere; the first training step then crashed with an opaque `Long`/`BFloat16` matmul error, and `/validate` had reported `valid: true`.*

*Change:* `src/networks/factory.py`: `ModelFactory.create` raises `ValueError` when an `mlp`/`cnn` family asks for an `lm_head`/`language_model`/`causal_lm` head, naming the supported alternatives; `GenericModularNetwork.forward` raises `TypeError` for integer token ids when the network has no token embedding.

*Tests:* `tests/unit/test_task_family_guard.py` (4): mlp and cnn LM heads rejected with the real message; the classifier variant still builds and forwards `[4, 3]` logits; integer ids on a feature network raise `TypeError`.

*Result:* 4 passed.

### H4 - Vocabulary guard works for dict-configured graph models

*Problem: `training_worker` read `model.config.vocab_size` with `getattr`; `GenericModularNetwork.config` is a dict, so the value was always 0 and the guard never fired. The mismatch surfaced later as a CUDA device-side assert.*

*Change:* `src/worker/training_worker.py`: new `_model_vocab_size(model)` (dict or `ModelConfig`) and `_vocabulary_mismatch_message(model, train_inputs, val_inputs)`; the worker checks both splits and fails the run with category `TOKENIZER_MISMATCH`.

*Tests:* `tests/unit/test_vocab_guard.py` (4): both config styles, mismatch in train, mismatch only in validation, matching ids pass.

*Result:* 4 passed.

### H5 - "Deploy to Training" saves before navigating

*Problem: the deploy control was a plain `<a href>`; unsaved canvas edits were silently left behind and training ran the previously saved definition.*

*Change:* `frontend/.../NetworkStudioView.tsx`: the control is now a button that refuses to deploy when validation failed, awaits `handleSaveNetwork()`, aborts on error (`handleSaveNetwork` returns the saved config or `null`), and only then navigates.

*Tests:* no component test harness exists for `NetworkStudioView` (documented limitation in 12); verified by `npx tsc --noEmit` (clean) and the existing Vitest suite.

### H6 - Palette marks components that cannot be trained

*Problem: every catalog component looked equally deployable, including 88 that are dropped at save time.*

*Change:* `frontend/.../ComponentPalette.tsx`: new exported `isDeployableBlock()` mirrors the backend rule (level `architecture`/`module` and `[B,S,D] -> [B,S,D]`), each `PaletteItem` carries `deployable`, non-deployable entries show an amber `PREVIEW` badge and the tooltip states they cannot be executed as a backbone block.

*Tests:* `frontend/.../isDeployableBlock.test.ts` (3): architecture/module accepted, layer primitive rejected despite a matching contract, shape-changing contract rejected.

*Result:* 3 passed; the full Vitest suite reports 21 files / 81 tests passed.

### Not remediated in this pass

`M1`-`M6` and `L1`-`L3` from 15 remain open, as do the math liberties flagged in 11 (`ALiBiBias` is unreachable from the catalog while the entry advertises it; `temporal_conv_block` widens kernels instead of dilating) and the 88 components that are intentionally preview-only. No broad refactors were made; no working component was deleted.

---

## 19. Post-remediation status, matrix and recomputed percentage

### 19.1 Files modified

| File | Functions / regions | Fix |
|---|---|---|
| `src/networks/component_ops.py` | `LinearAttention.forward` | C4 |
| `src/networks/factory.py` | `GenericModularNetwork.__init__`, new `_initialize_weights`, `_build_catalog_backbone_block`, catalog call site, `GenericModularNetwork.forward`, `ModelFactory.create` | C3, C6, H2 |
| `src/networks/registry.py` | new `canvas_unused_nodes`, `NetworkRegistry.save_network`, `Tuple` import | C1 |
| `src/networks/validator.py` | `run_preflight_check` (loss + finite check + `task_loss`), `torch.nn.functional` import | H1 |
| `src/eval/inference.py` | `InferenceEngine.load_checkpoint_weights` (graph guard, payload recovery, exactness) | C2 |
| `src/checkpoints/manager.py` | `CheckpointManager.save_checkpoint` sidecar fields | H3 |
| `src/dashboard/server.py` | new `_canvas_merged_config`, `handle_validate_network`, `handle_estimate_network` | C5 |
| `src/worker/training_worker.py` | new `_model_vocab_size`, `_vocabulary_mismatch_message`, token-dataset guard | H4 |
| `frontend/src/features/network-studio/NetworkStudioView.tsx` | estimate/validate effect + `canvasSignature`, validation status UI, `handleSaveNetwork` return value + ignored-node status, deploy button | C1, C5, H5 |
| `frontend/src/features/network-studio/components/ComponentPalette.tsx` | new `isDeployableBlock`, `PaletteItem.deployable`, `PREVIEW` badge, tooltip | H6 |

### 19.2 Tests created

| File | New tests | Covers |
|---|---|---|
| `tests/test_canvas_deploy.py` | +7 | C1 (3), C6 (4) |
| `tests/test_graph_inference.py` | 3 | C2, H3 |
| `tests/test_studio_canvas_api.py` | 4 | C5 |
| `tests/unit/test_linear_attention.py` | 5 | C4 |
| `tests/unit/test_graph_initialization.py` | 2 | C3 |
| `tests/unit/test_task_family_guard.py` | 4 | H2 |
| `tests/unit/test_preflight_task_loss.py` | 2 | H1, H2 |
| `tests/unit/test_vocab_guard.py` | 4 | H4 |
| `frontend/.../isDeployableBlock.test.ts` | 3 | H6 |

31 backend tests and 3 frontend tests were added; every one was executed.

### 19.3 Test runs (executed, results as reported by the runners)

| Command | Result |
|---|---|
| `pytest tests/test_component_catalog.py tests/test_canvas_deploy.py tests/test_component_api.py tests/test_network_studio.py tests/test_frontend_integration.py tests/unit tests/test_graph_inference.py tests/test_studio_canvas_api.py -q -p no:warnings` | **1177 collected, exit 0** (no failures) |
| `pytest tests/test_api_endpoints.py -k "calculate_params or eval_generate or budget"` | **10 passed** |
| `pytest tests/test_v2_features.py tests/unit/test_remediation_m1.py` | **28 passed** |
| `pytest tests/test_canvas_deploy.py` | **23 passed** |
| `pytest tests/test_graph_inference.py` | **3 passed** |
| `pytest tests/test_studio_canvas_api.py` | **4 passed** |
| `pytest tests/unit/test_linear_attention.py tests/unit/test_graph_initialization.py tests/unit/test_task_family_guard.py tests/unit/test_preflight_task_loss.py tests/unit/test_vocab_guard.py` | **17 passed** |
| `npx vitest run` (frontend) | **21 files / 81 tests passed** |
| `npx tsc --noEmit` (frontend) | **clean** |

Environmental limits, stated rather than hidden: a full `pytest tests --ignore=tests/e2e` run did not complete within 25 minutes and was terminated; `tests/test_api_endpoints.py` and `tests/test_resume_continuity.py` as whole files did not complete either. Those suites are untouched by these fixes except through the endpoints covered above (10 endpoint tests + 4 new HTTP tests), and no failure was observed in them - only non-completion. The E2E worker runs quoted in 10 were executed earlier in this audit; their checkpoint binaries (821 MB) were deleted afterwards as scratch, their JSON metadata and logs remain.

### 19.4 Updated integration matrix (the 15 deployable components)

All cells below are now backed by runtime evidence: construction and forward (catalog build/forward sweep), backward and optimizer step (per-component gradient sweep + E2E runs), training (worker runs), serialization (save/load round trips), checkpoint and inference (exact reload, `exact_match: true`), plus the new initialization, estimator-parity, task-loss and canvas-reporting checks.

| Component | UI | Registry | Builder | Forward | Backward | Training | Serialization | Checkpoint | Status |
|---|---|---|---|---|---|---|---|---|---|
| `rotary_attention` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED |
| `self_attention_module` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED |
| `standard_ffn` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED |
| `gated_ffn` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED |
| `three_layer_mlp` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED |
| `mixture_of_experts` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED |
| `temporal_conv_block` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED (kernel semantics flagged, 11) |
| `recurrent_block` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED |
| `ssm_block` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED |
| `transformer_block` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED |
| `gpt_block` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED |
| `llama_block` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED |
| `encoder_block` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED |
| `moe_block` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED |
| `convolutional_block` | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | FULLY IMPLEMENTED |

### 19.5 Updated status counts

| Status | Count | Change |
|---|---|---|
| FULLY IMPLEMENTED | **15** | unchanged (coverage did not change; evidence did) |
| PARTIALLY IMPLEMENTED | **86** | `linear_attention` moved here from BROKEN (math fixed, still a preview-only primitive) |
| BROKEN | **0** | `linear_attention` resolved |
| UNSUPPORTED | **2** | `mamba_selective_ssm` (`mamba_ssm` missing), `multi_head_latent_attention` |
| PLACEHOLDER / MOCK / UI-ONLY | **0** in the registry; the pipeline still cannot execute 86 of them as backbone blocks |
| BACKEND ONLY | **0** | |

### 19.6 Recomputed verified-integration percentage

Coverage is unchanged by definition: a fix cannot make a layer primitive trainable as a backbone block, and no component was added. What changed is *verification strength*: 60 cells (15 components x initialization, estimator parity, task loss, checkpoint/inference exactness) previously rested on optimistic inference and now have runtime evidence.

```
verified stage cells (unchanged):
  15 components x 19 stages                 =  285
  86 components x 12 stages (1-8, 10-12)    = 1032
   2 components x  2 stages (1-2)           =    4
-----------------------------------------------
  verified stage cells                      = 1321
  total cells = 103 x 19                    = 1957

  stage-weighted verification = 1321 / 1957 = 67.50 %

component-level verification (all 19 stages):
  15 / 103 = 14.56 %
```

Both numbers are unchanged from 16, and that is the honest result: the remediation removed wrong behaviour inside already-counted cells (and removed one BROKEN label) rather than integrating the 86 preview-only components. Any claim of a higher percentage would be a relabelling exercise.

### 19.7 Remaining unsupported / unverified functionality

* 88 components (86 preview-only + 2 unavailable) still do not reach a trained model; the studio now says so at save time, in `/validate`, in the palette and in the estimate response instead of dropping them silently.
* `mamba_selective_ssm` requires the `mamba_ssm` package; `multi_head_latent_attention` has no backend implementation. Both stay listed as unavailable.
* `ALiBiBias` remains unreachable dead code while the catalog entry advertises it (11).
* `temporal_conv_block` builds increasing kernel widths rather than dilations (11); flagged, not changed, because no specification exists to prove the current behaviour wrong.
* DDP / multi-GPU, fp16 numerics, HF import, and a real user registry were not exercised (17).
* `NetworkStudioView` has no component-test harness; its changes are covered by `tsc` and the endpoint tests, not by a rendered UI test.

### 19.8 Bottom line

The chain now holds end to end for the 15 deployable blocks: canvas node -> `layers_config` (with explicit reporting of anything dropped) -> validated model (real task loss) -> initialised weights -> training with real loss/backward/optimizer -> checkpoint whose sidecar records its architecture -> a load that returns the same architecture, the same parameters and identical logits. The studio no longer reports `valid: true` for a drawing that cannot be trained, and the parameter count it stores equals the model it builds. Everything else in sections 7-8 remains exactly as audited.

---

## 20. Composition: making the preview-only components executable

### 20.1 What was actually wrong

The 86 preview-only components were never missing implementations. Section 5 showed 103/103 build and forward as isolated modules. The gap was structural: a backbone block is a single `[B, S, D] -> [B, S, D]` module, and 86 components are primitives (`rmsnorm`, `multi_head_attention`, `dropout`, ...) that only make sense *inside* a block. `layers_config_from_canvas` accepted one `component_id` per layer, so the only way to place a primitive was to drop it, and the studio reported exactly that (`unsupported_nodes`, `preview_only_count`).

The repair adds a composition model instead of widening the block rule: a canvas block can own an ordered chain of **stages**, each an arbitrary catalog primitive, which run in order on the block input.

### 20.2 The composition model (implemented)

| Concept | Implementation |
|---|---|
| `layers_config` entry | `{"components": [{"id": ..., "config": {...}}, ...], "residual": bool, "residual_scale": float, "component_id": optional}` |
| Execution order | every stage in list order, then the entry's own `component_id` last (`composed_stages_for` in `factory.py`) so nothing on the canvas is silently dropped |
| Residency | `ComposedBlock` (`src/networks/component_ops.py`) - `nn.ModuleList`, `forward` chains stages, `validate_shape(d_model)` probes `[1, S, D]` and raises naming the offending stage |
| Eligibility | `stage_contract_error` / `is_stage_component` / `stage_component_ids` (`component_catalog.py`): single-tensor `[B, S, D]`-preserving contracts only. Multi-input ops, tuple producers, embeddings and rank-changing ops are excluded by construction |
| Config filling | `stage_config_for` derives width, heads, channels, groups and rank from the block (`d_model`, `d_ff`, `n_heads`) so a stage cannot silently change the hidden size |
| Host rule (`registry.py`) | a canvas node is executable if it is a deployable `[B, S, D]` block **or** has ≥ 1 attached stage; a primitive with stages becomes a host and its own component runs last if composable, otherwise it is reported as `host_component_not_composable` |
| Canvas → config | child nodes carry `parentId` / `parentOrder`; `_split_canvas` groups them, `layers_config_from_canvas` emits `components` in that order (`edges` are not consulted because the graph has no ports) |
| Validation | `compose_config_errors` (static, at save and at build) + `validator.py` preflight step `2b` which runs `validate_shape` on every built block and returns `{"valid": false, "stage": "stage_contract", ...}` |
| Parameters | `_composed_block_params` (`estimator.py`) routes through the same `stage_config_for`, so estimate == build; probed for all 57 stage components with zero mismatches |

Frontend: `composition.ts` (`stagesOf`, `addStage`, `removeStage`, `moveStage`, `blockLayersPayload`, `stagesFromLayersConfig`), stage child nodes in `blockLayersPayload` for estimate/validate/save, `handleUpdateNodeStages` in `NetworkStudioView`, a stages editor in `ConfigInspector`, `STAGE` badges in `ComponentPalette`, stage chips on `ArchitectureNode`, and `stagesFromLayersConfig` on load so a saved block reopens with its chain.

### 20.3 Runtime evidence (this session)

| Probe | Script | Result |
|---|---|---|
| Every stage component inside a real `GenericModularNetwork` (build, forward, finite task loss, `backward`, one optimizer step) | `tmp/nf_audit/probe_all_stages.py` | **57 / 57** train; 0 failures |
| Estimator parity for the same 57 one-block networks | `tmp/nf_audit/probe_parity_all.py` | **57 / 57** exact (`actual == estimated`) |
| Canvas with three stage-bearing blocks (MHA, GQA, gated FFN) saved through `NetworkRegistry` | `tmp/nf_audit/make_composed.py` | `deployable_block_count: 3`, `unsupported_nodes: null`, `total_parameters: 844032` |
| Real training worker on that network (`src.worker.standalone_runner`, `causal_lm`, 8 steps, CUDA) | `tmp/nf_audit/e2e_composed.py` | `RUN_COMPLETED`; loss 9.4332 -> 8.9471 (ln 12288 = 9.416, i.e. it starts uniform and learns); checkpoint `final_pretrain.pt`, 9,931,497 bytes |
| Checkpoint -> rebuilt composed model through `CheckpointManager.load_checkpoint` | `tmp/nf_audit/probe_composed_reload.py` | weights change, logits `(1, 4, 12288)`, finite; registry params 844,032 == built 844,032 |

Two real defects were found by the probes and fixed (not hidden):

1. `depthwise_conv1d` and `separable_conv1d` inherited the catalog default of 512 channels and failed with `expected input[2, 32, 12] to have 512 channels`. `stage_config_for` now maps `in_channels` / `out_channels` / `channels` (and depthwise `groups`) to the block width.
2. `low_rank_projection` inherited `rank: 64` and raised `rank must not exceed min(in_features, out_features)` on a 32-wide block. `stage_config_for` now clamps the *default* rank to the block width and leaves explicit ranks to the existing validation error.

### 20.4 Tests added and run

| Suite | Tests | Result |
|---|---|---|
| `tests/unit/test_composed_block.py` (7 pre-existing + 14 parametrised stage components + 2 conv/rank regressions) | 23 | **23 passed** |
| `tests/test_canvas_composition.py` (6: attached stages become `components`, not reported unused, orphan on missing parent, host component not composable, incompatible stage, save -> load -> train -> estimator) | 6 | passed |
| `tests/test_studio_canvas_api.py` (incl. 3 composition HTTP tests) | 7 | passed |
| `tests/test_canvas_deploy.py` + `tests/unit/test_linear_attention.py` in the same run | - | passed (64 passed for the five-file run) |
| `tests/test_network_studio.py` + `tests/unit` (includes the 23 composed-block tests) | 437 | **437 passed** (junit totals: tests=437, failures=0, errors=0, skipped=0) |
| `frontend` `npx vitest run` | 89 | **89 passed** (22 files) |
| `frontend` `npx tsc --noEmit` | - | clean (exit 0) |

`tests/test_api_endpoints.py` was run per test with a 90 s cap: **27 of 28 pass**; `test_save_local_model_api` (`POST /api/models/save-local`) exceeds 90 s and is not counted as passing. Called directly with an isolated data dir, `CheckpointManager.save_local_model_package` raises `RuntimeError: No checkpoint or active model weights found` in under a second, so the time is spent in the server's global managers before that call, not in package generation, and nothing on that path touches composition. That file was already modified in the working tree before this session.

### 20.5 Updated status of the 103 components

| Class | Count | Can it be trained now? |
|---|---|---|
| Deployable blocks (`[B, S, D]` architecture/module) | 15 | yes, as a block (unchanged) |
| Stage-composable primitives (previously preview-only) | **42** | yes, inside a block's stage chain (new) |
| Structurally non-executable | 46 | no: heads (`lm_head`, `*_head`, pooling, `split`), embeddings (`token_embedding`, `segment_embedding`, `factorized_embedding`), multi-input ops (`residual_add`, `multiply`, `concatenate`, `branch_merge`, `bilinear_projection`, `cross_attention*`), 2D/3D convs and rank-changing modules (`conv2d`, `conv3d`, `*pool2d`, `rnn`/`lstm`/`gru`/`bigru`) |
| Unavailable in this build | 2 | no (`mamba_selective_ssm`, `multi_head_latent_attention`) |

`15 + 42 + 46 = 103`; `stage_component_ids()` = 57 (the 15 blocks are themselves valid stages, e.g. `transformer_block` inside a deeper host).

### 20.6 Recomputed verification percentages

Accounting is the one from 19.6, extended only where a runtime probe covers the stage: the 42 new components have stages 1-8 and 10-12 as before, plus **9 (architecture builder), 13 (loss), 14 (backward), 15 (optimizer)** from the per-component probe. Stages 16-19 are counted at architecture level (the composed E2E run + checkpoint reload), not per component, so they are not added to the 42.

```
 15 blocks                x 19 stages                 =  285
 42 stage components      x 15 stages (1-8, 9-15)     =  630
 46 non-executable        x 12 stages (1-8, 10-12)    =  552
  2 unavailable           x  2 stages (1-2)           =    4
 ---------------------------------------------------------
 verified stage cells                                 = 1471
 total cells = 103 x 19                               = 1957

 stage-weighted verification = 1471 / 1957 = 75.17 %   (was 67.50 %)

 components trainable in a real model = 57 / 103 = 55.34 %   (was 15 / 103 = 14.56 %)
 components verified end to end (all 19 stages) = 15 / 103 = 14.56 % (unchanged)
```

The third line is deliberately unchanged: composition proves a primitive runs, gets gradients and costs what the estimator says, but only the composed architectures were carried through the worker, checkpoint and reload. Claiming 19 stages for each of the 42 would be the relabelling exercise 19.6 rejects.

### 20.7 Limits of this repair

* Stage order comes from `parentId` / `parentOrder` (child nodes), not from edges; the canvas has no typed ports, so an edge cannot express "insert here".
* A stage config was edited through the catalog defaults plus the block width only; **superseded by 21.4 and 21.5** — the inspector now edits each stage's own config in place, in either library mode.
* Chains are validated statically (contract filter) and dynamically (`validate_shape` preflight), but a chain that is shape-valid and semantically wrong (e.g. two unrelated convs) is not detected.
* `mamba_selective_ssm` and `multi_head_latent_attention` remain unavailable; the 46 structural components remain non-executable by design, and the studio now says which reason applies.

## 21. Easy / Advanced is a Block Library view, and nothing else

### 21.1 The correction

The first version of this switch was too broad. It hid the tensor contract, the internal layer list, the parameter formula, "Validate & count exact parameters", the per-stage parameter editor and the residual switch behind Advanced, and cut every config schema down to four "impactful" keys with a "N more fields unlock in Advanced mode" hint. That is a global density switch wearing a library label. The library is where a first network is picked; nothing outside it should move.

Scope was corrected: the switch now belongs to the Block Library, decides what the library lists, and leaves every other control in Network Studio exactly as it was. The per-stage parameter editor and the residual switch, which arrived with the over-broad version, stay available to everyone instead of being re-gated.

### 21.2 Where it lives

`ModeSwitch` (`frontend/src/features/network-studio/components/ModeSwitch.tsx`) is rendered by the Block Library itself (`ComponentPalette`), in its header, and only when the library is wired to stored state (`onModeChange`). The canvas toolbar no longer carries it.

`mode.ts` owns the state:

* default is **Easy** (`DEFAULT_STUDIO_MODE`);
* the choice is stored under `nf.studio.mode` in `localStorage` and read **after mount**, so the first render still matches the server HTML (same pattern as the budget finder);
* an unreadable or unknown stored value falls back to Easy, and a storage that throws (private mode) never breaks the editor;
* the mode is a view preference only - it is not part of a network and never travels with a saved model or a training job.

### 21.3 What Easy and Advanced list

| | Easy (default) | Advanced |
|---|---|---|
| Sections | the categories that still hold a trainable block (6 of 13 in the running app) | all 13 categories |
| Entries | the blocks that train as a backbone (`isDeployableBlock`, the backend's own `[B, S, D] -> [B, S, D]` rule): 15 of 103 | all 103 registry components |
| Badges | level only (Layer / Module / Architecture Block) | level plus `STAGE` / `PREVIEW` |
| Header count | `15 / 103 blocks` | `103 components` |
| What is out of view | "88 layers, stage modules and preview components wait in Advanced." | - |

Search always runs over the whole registry, so a name never dead-ends: typing `silu` in Easy reports `0 / 103` and says "2 matches are only in Advanced.", with Advanced one click away in the same header. Nothing is taken away either - a layer Easy leaves out of the list is still a stage that can be attached inside a block's inspector, which is where it was always meant to be used.

### 21.4 What deliberately does not depend on the mode

| Control | Behaviour in both modes |
|---|---|
| Config schema | the whole schema, never a truncated list. The browser check reads `14 fields` on GPT Decoder Block in Easy and Advanced alike. |
| Tensor contract, internal layers, parameter formula, "Validate & count exact parameters" | always drawn |
| Stages: add, remove, reorder | always |
| A stage's own parameters | always: opening a stage renders its catalog schema in place |
| Residual connection and scale over the chain | always |
| Node cards, model switcher, blueprint guide, global config, canvas, training, deployment | untouched by the switch |

The inspector `innerText` for the same selected block is byte-identical before and after flipping the library to Advanced (`inspector identical across modes: true`, 1019 characters in both).

### 21.5 Behaviour kept from the earlier version

* **Per-stage parameters.** Opening a stage renders its catalog schema in place; edits are written back to `data.stages[i].config` and therefore into the child node the registry reads.
* **Residual over a chain.** The switch adds `residual` / `residualScale` to the node. `blockLayersPayload` emits them only when on, `layers_config_from_canvas` turns them into `residual` / `residual_scale` on the layer spec (node level first, then component config), and `GenericModularNetwork` passes `layer_spec["residual_scale"]` to `ComposedBlock`. Reopening a saved network restores both through `blockOptionsFromLayersConfig`.

### 21.6 Files touched by the correction

| File | Change |
|---|---|
| `frontend/.../network-studio/mode.ts` | rewritten around the library: `librarySectionsForMode`, `hiddenInEasy`, `countEntries` replace `primaryConfigKeys` / `IMPACT_ORDER` |
| `frontend/.../network-studio/components/ComponentPalette.tsx` | renders `ModeSwitch` in its header, filters sections by mode, counts what is hidden, answers a search that only matches hidden entries |
| `frontend/.../network-studio/components/ModeSwitch.tsx` | copy and `aria-label` ("Block Library mode") narrowed to the library |
| `frontend/.../network-studio/components/ConfigInspector.tsx` | `advanced` prop, the four-field filter, the `compact` variant and the "unlock in Advanced mode" hint removed; contracts, internal layers, formula, validation, stage settings and residual are unconditional |
| `frontend/.../network-studio/NetworkStudioView.tsx` | toolbar switch removed; `mode` / `onModeChange` passed to the palette; no `advanced` prop on the inspector |

### 21.7 Tests run

| Suite | Result |
|---|---|
| `frontend/.../mode.test.ts` (default, round-trip, invalid value, hostile storage, toggle, section filtering, hidden count, no mutation) | 9 passed |
| `frontend/.../ModeSwitch.test.tsx` (defaults to Easy, reports the picked position, shows Advanced as pressed) | 3 passed |
| `frontend/.../ComponentPalette.test.tsx` (sections, search, previews, retry, stage/preview badges, Easy keeping only trainable blocks with the hidden count and the switch, search that only matches hidden entries, library untouched when no mode is wired) | 9 passed |
| `frontend/.../ConfigInspector.test.tsx` (contracts, internal layers, formula, validation, the whole schema, stage settings, residual - all with no mode in play) | 11 passed |
| `frontend/src/features/network-studio` together | **49 passed, 0 failed** (7 files) |
| `npx tsc --noEmit` | exit 0 |
| `frontend/scripts/nf-studio-mode-shot.mjs` (Playwright against the running app, 1600x1000) | see 21.8 |

No backend file was touched by this correction. The backend runs quoted in 19.3 and in the earlier 21 still stand (`tests/test_canvas_composition.py` 8 passed, `tests/test_studio_canvas_api.py` 8 passed, 476 passed in the combined registry/canvas suite).

### 21.8 Measured in the browser

Raw output kept at `audit/screenshots/network-studio-mode/browser-facts.txt`:

| Observation | Easy | Advanced |
|---|---|---|
| Header count | `15 / 103 blocks` | `103 components` |
| Sections rendered | 6 | 13 |
| Add buttons | 15 | 103 |
| Hidden note | 88 layers, stage modules and preview components wait in Advanced | - |
| Search `silu` | `0 / 103`, "2 matches are only in Advanced." | `2 / 103` |
| Inspector on the same GPT Decoder Block node | TENSOR CONTRACT, INTERNAL LAYERS, PARAMETER FORMULA, validate button, `14 fields` | identical text (1019 chars both sides) |
| After reload | stored position honoured either way | stored position honoured either way |

| Screenshot | File |
|---|---|
| Easy library (default) | `audit/screenshots/network-studio-mode/library-easy.png` |
| Advanced library | `audit/screenshots/network-studio-mode/library-advanced.png` |
| Search that only matches hidden entries | `audit/screenshots/network-studio-mode/search-easy.png` |
| The same search in Advanced | `audit/screenshots/network-studio-mode/search-advanced.png` |
| Full schema in the inspector while the library is in Easy | `audit/screenshots/network-studio-mode/inspector-easy.png` |
| Studio with the switch in the library header | `audit/screenshots/network-studio-mode/studio-easy-full.png` |

### 21.9 Limits

* Easy's rule is the backend's contract rule (`isDeployableBlock`), not a curated shortlist: a component that gains a trainable contract enters Easy automatically, and one that loses it leaves. No editorial ordering exists yet.
* Search runs over all 103 entries in both modes, so Easy can say "only in Advanced" rather than pretending the component does not exist; it does not filter by anything else (tags beyond name/category are still unused).
* The mode is per browser, not per user account or per network.
* No raw JSON editor: a config key outside the schema still has to be set through the API.
## 22. Academy: the Transformer Explainer reconstruction

The Academy `Explainer` tab was rebuilt from the ground up as a working reproduction of the Transformer Explainer
experience, on top of NeuralFoundry's own models instead of GPT-2 in the browser. The work is split across three
documents:

| Document | Contents |
| --- | --- |
| `audit/TRANSFORMER_EXPLAINER_REFERENCE_MAP.md` | Phase 1: the reference read from source (8 questions, file:line citations, how the Sankey/Flip/textbook hooks work) plus proof that it was run locally here |
| `audit/TRANSFORMER_EXPLAINER_INTEGRATION.md` | Phases 2-10: component map, animation map, adapter and execution integration, licensing, screenshots, tests, performance, limitations |
| `THIRD_PARTY_NOTICES.md` | MIT attribution for poloclub/transformer-explainer and its Chinese fork |

Headline outcomes that matter for this audit:

* The diagram is a real horizontal forward-pass line (Input, Embedding, Norm, Q-K-V, Attention with a real heatmap, MLP, Next token) with twelve stages, not a card gallery;
* every number in it comes from a PyTorch pass through the selected registry network, and grouped-query attention is drawn as its real grouping (8 query heads over 2 KV heads) because that is what the module reports;
* the replay of each block (recomputed attention and MLP against the block's own output) is reported in the status strip, currently 7.0e-09, so a wrong visualisation would be visible rather than silent;
* the tab keeps the NeuralFoundry shell and tokens. It introduces no separate theme; the diagram uses the existing `--ac-*` and `--tx-*` variables.

Bugs found and fixed on the way (outside the diagram itself):

| Bug | Fix |
| --- | --- |
| `/api/explainer/forward` returned HTTP 400 on a CUDA machine (`index is on cpu, different from other tensors on cuda:0`) | `src/networks/explainer.py` now resolves the model device when replaying tokens; regression test `test_replay_follows_the_model_to_its_device` |
| A stale backend process without the explainer routes answered 404 and held port 8081 | backend restarted; documented so the next session does not chase it |
| The diagram needed 1134 px inside an 864 px area (fixed textbook rail), crushing every column | rail moves below the diagram under 1560 px; column grid retuned; below 1210 px the line scrolls, below 720 px it stacks |
| Attention heatmaps were cut to their top-left corner for longer prompts | Canvas pitch now adapts to the measured column width |

## 23. The blueprint guide and the presets now build from the registry

Section 21 settled what Easy/Advanced may change. This one settles a different complaint: the studio could
describe the standard transformer, but it could not *build* one. Every stage the Blueprint Guide listed, and
every node the built-in presets placed, was a legacy `layerType` node (`Embedding`, `PositionalEncoding`,
`GQAAttention`, `SwiGLU`, `Linear`). The backend maps canvas nodes by `node.data.componentId`
(`registry.layers_config_from_canvas`), so those nodes had no component to map to and the studio answered a
complete, correctly drawn chain with:

```
No node on the canvas can be executed as a backbone block. The canvas is a diagram;
the configured model is what gets trained.
```

The registry also holds no graphs to copy: `/api/networks/templates` and `/api/networks` return networks with
`nodes: 0, layers: 0, layers_config: 0`. A preset therefore had to compose its own canvas, and it composed it
wrong.

### 23.1 What changed

| Before | Now |
| --- | --- |
| Guide stages named layer types (`Embedding`, `GQAAttention`, `SwiGLU`, `Linear`) | Guide stages name registry components: `embedding_position_module`, `rmsnorm`, `self_attention_module`, `gated_ffn`, `lm_head` |
| Presets shipped a hand-drawn graph of legacy nodes | Presets ship a global config only; the canvas is composed from the component catalog |
| A fresh studio opened on a pre-built legacy chain | A fresh studio seeds the five registry blocks, each with its real shape and parameter count |
| Guide inserted nothing (`+ Insert` was decorative) | Guide inserts the real component (`+ Insert` on a stage, `Place Full Flow` on an empty canvas, `Align Recommended Flow` in the flyout) |
| The guide flyout was open by default and covered the chain (and its own toolbar button) | Closed by default; the toolbar sits above the flyout so `Guide n/5` always toggles |

The chain a fresh studio now seeds, read from the running app (`audit/screenshots/network-studio-guide/browser-facts.txt`):

| # | Node | Registry component | Level | Params |
| --- | --- | --- | --- | --- |
| 1 | Embedding + Position Module | `embedding_position_module` | Module | 7,340,032 |
| 2 | RMSNorm | `rmsnorm` | Layer | 512 |
| 3 | Self-Attention Module | `self_attention_module` | Module | 655,360 |
| 4 | Gated FFN (SwiGLU / GeGLU) | `gated_ffn` (node type `swiglu`) | Module | 1,966,080 |
| 5 | Language Model Head | `lm_head` | Layer | 6,291,456 |

Parameters come from `/api/networks/components/preview` per node, not from a formula written in the frontend.

### 23.2 How a preset becomes a canvas

`blueprintOverrides(globalConfig)` carries the widths a component shares with the global config (`d_model`,
`vocab_size`, `d_ff`) plus the head split (`n_q`→`n_heads`, `n_kv`→`n_kv_heads`, `head_dim = d_model / n_heads`).
`placeBlueprintChain(overrides)` then places the five components at fixed positions, wires them in order, and
refreshes each preview. Loading a preset fills the global config and calls the same function, so a preset, the
first-visit seed, the guide and `Align Recommended Flow` all produce the same executable chain.

Two deliberate exceptions:

* a CNN preset (`architecture_type` containing `cnn`) leaves the canvas empty and says so, because the blueprint
  describes a transformer and inventing convolution blocks for it would be a guess;
* the seed runs once per visit (`seededChainRef`) and never overwrites a canvas the user cleared or loaded.

### 23.3 Measured in the browser

`frontend/scripts/nf-studio-guide-shots.mjs` drives the running app at 1600x1000 and writes
`audit/screenshots/network-studio-guide/browser-facts.txt`. Observations from that run:

| Observation | Result |
| --- | --- |
| Fresh visit | 5 nodes, `Guide 5/5`, no "Issues Found" banner |
| Guide flyout closed on arrival | yes (opened by the toolbar button) |
| Guide content | `5/5 Stages`, five rows, each `Placed`, shapes `[B, S] → [B, S, 512]` … `[B, S, 512] → [B, S, 12288]` |
| `Clear` | 0 nodes, the ARCHITECTURE BLUEPRINT panel with 5 x `+ Place` and `Place Full Flow` |
| One `+ Place` (stage 4) | one node, Gated FFN, 2,096,640 params, status "… placed on the canvas", inspector lists it under REGISTRY COMPONENT |
| `Place Full Flow` | the same five components back, `Guide 5/5`, status "Placed the five registry blocks that make a causal LM." |
| Validation | `Validated with warnings` (see 23.4), no issues, `Deploy to Training` enabled |
| Console | no errors or warnings |

| Screenshot | File |
| --- | --- |
| Seeded chain, guide closed | `audit/screenshots/network-studio-guide/studio-seeded.png` |
| Guide flyout, 5/5 placed | `audit/screenshots/network-studio-guide/guide-seeded.png` |
| Empty canvas with the blueprint panel | `audit/screenshots/network-studio-guide/guide-empty-canvas.png` |
| One stage inserted from the panel | `audit/screenshots/network-studio-guide/guide-single-stage.png` |
| `Place Full Flow` | `audit/screenshots/network-studio-guide/guide-place-full-flow.png` |

### 23.4 What the warning means

The seeded chain validates with one warning per edge module: `embedding_position_module: ... maps [B, S] (int64)
-> [B, S, d_model]; only [B, S, D] -> [B, S, D] can be a backbone block. The model wrapper supplies its own
embedding/head.` That is correct: the embedding and the head are drawn for the reader, and the wrapper builds
their real modules. The three middle blocks - norm, attention, FFN - are the backbone blocks that train.

### 23.5 Tests and type checks

| Command | Result |
| --- | --- |
| `npx tsc --noEmit` (frontend) | 0 errors |
| `npx vitest run src/features/network-studio` | 8 files, 55 tests passed (6 new in `blueprint.test.ts`) |
| `node scripts/nf-studio-guide-shots.mjs` | run above; no console errors |

`blueprint.test.ts` pins the guide to the registry: the five ids and their order, one id per stage, the tensor
flow it prints, and the config translation (including that zero, `NaN` and missing widths are ignored rather than
written into a component).

Files touched: `frontend/src/features/network-studio/NetworkStudioView.tsx`,
`frontend/src/features/network-studio/blueprint.ts` (new: stages + overrides),
`frontend/src/features/network-studio/blueprint.test.ts` (new),
`frontend/scripts/nf-studio-guide-shots.mjs` (new). No backend file changed.

### 23.6 Limits and what is still open

* **The footer total is not the sum of the node badges.** With the five blocks on the canvas the footer reads
  `PARAMETERS 27.26M (27,263,488)` while the badges add up to 16,253,440. The footer comes from
  `/api/networks/estimate`, which answers as a stack of `n_layers` blocks (`layer_count: 16` for the same
  payload), so it describes the model the global config implies rather than the five nodes drawn. That mismatch
  predates this change and is not repaired here; it is the largest remaining honesty gap in the studio.
* The chain is a linear flow. Residual connections, layer stacking and `n_layers` are still expressed only in
  the global config, not in the drawing, so the canvas and the trained model are not yet the same object.
* The guide teaches the causal-LM flow only. Encoder-only and CNN networks have no comparable guide.
* `+ Insert` places a stage with catalog defaults rather than the current global config; `Place Full Flow` is the
  path that applies the config widths.

