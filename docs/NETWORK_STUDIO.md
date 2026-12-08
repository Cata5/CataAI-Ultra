# Network Studio: building a model that actually trains

This is the practical guide to the canvas. It answers one question first - *what does the drawing have to be
for the trainer to accept it* - and then walks through the three ways to get there.

For the audited internals (all 103 components, their tensor contracts, what is verified and what is not) see
`audit/NETWORK_STUDIO_INTEGRATION_AUDIT.md`. This file is the user manual.

## 1. What the canvas is allowed to train

The backend does not read shapes off the picture. It maps every node to a registry component by
`node.data.componentId`, then keeps the nodes whose contract is `[B, S, D] -> [B, S, D]`. Those are the
**backbone blocks**: norms, attention, feed-forward, convolutional and residual stages, plus the module and
architecture blocks that are themselves stacks. Today 15 of the 103 registry components qualify.

Everything else is allowed on the canvas, gets a real parameter count and a real preview, and is simply not
trained as a backbone block:

| Component | Contract | What happens |
| --- | --- | --- |
| `embedding_position_module` | `[B, S] -> [B, S, d_model]` | drawn and previewed; the model wrapper builds the real embedding |
| `lm_head` | `[B, S, d_model] -> [B, S, vocab]` | drawn and previewed; the wrapper builds the real head |
| stage layers (`rotary_attention`, `feedforward`, ...) | `[B, S, D] -> [B, S, D]` | trainable, but only inside a module that owns them |
| preview-only components (`dropout`, `lora`, ...) | anything else | inspected, never trained |

That is why a complete causal-LM drawing validates with a warning about the embedding and the head, and still
deploys: the warning is the wrapper saying "I supply that module myself".

## 2. First run

Open **Network Studio**. The canvas is not empty: it holds the five blocks a causal LM is built from, already
wired, each with the real parameter count from the registry preview:

| # | Node | Registry component | Level | Params at the default 512 / 12288 config |
| --- | --- | --- | --- | --- |
| 1 | Embedding + Position Module | `embedding_position_module` | Module | 7,340,032 |
| 2 | RMSNorm | `rmsnorm` | Layer | 512 |
| 3 | Self-Attention Module | `self_attention_module` | Module | 655,360 |
| 4 | Gated FFN (SwiGLU / GeGLU) | `gated_ffn` | Module | 1,966,080 |
| 5 | Language Model Head | `lm_head` | Layer | 6,291,456 |

The **Guide n/5** button above the canvas opens the same five stages as a checklist. `n` is how many of them
the canvas already matches, by component id, not by node name: rename a node and the count does not move.

## 3. Three ways to build a model

### 3.1 From the blueprint (fastest)

1. Press **Guide n/5** to see the five stages and their tensor flow.
2. On an empty canvas press **Place Full Flow** in the ARCHITECTURE BLUEPRINT panel; with nodes already on the
   canvas press **Align Recommended Flow** at the bottom of the guide. Both place the five registry blocks and
   wire them in order.
3. Loading a preset from the **MODEL** menu does the same thing with that preset's widths.

The widths come from the global config (`d_model`, `vocab_size`, `d_ff`) plus the head split (`n_q` -> `n_heads`,
`n_kv` -> `n_kv_heads`, `head_dim = d_model / n_heads`), so a preset keeps its numbers instead of resetting to
catalog defaults.

### 3.2 From the Block Library

1. Find the block. **Easy** lists the 15 blocks that can train as a backbone; **Advanced** lists all 103. The
   switch changes the library only - the canvas, the inspector and the guide are identical in both modes. Search
   always runs over all 103 entries, so Easy can tell you that a match is "only in Advanced" instead of hiding it.
2. Press **+** to drop the block on the canvas, or drag it where you want it.
3. Drag from the output handle of one node to the input handle of the next.
4. Select the node and edit its fields in the **NODE INSPECTOR** on the right.

Inserted blocks use the catalog defaults for their level. If you want them to follow the global config, insert
them from the guide or the blueprint panel instead.

### 3.3 One stage at a time

Clear the canvas, then use **+ Place** on any stage of the ARCHITECTURE BLUEPRINT panel (or **+ Insert** on a
stage that is missing from the guide flyout). One real registry component appears, wired to the last node; its
status line says which component was placed.

## 4. Reading a node

| Field | Meaning |
| --- | --- |
| MODULE LABEL | your name for the block; free text |
| REGISTRY COMPONENT | the component the backend will map this node to - the only thing that decides whether it trains |
| LEVEL | Layer, Module or Architecture Block |
| TYPE | the component implementation behind the badge (for example `gated_ffn` shows as `swiglu`) |
| SHAPE | the tensor contract the registry declares |
| PARAMS | parameter count from the registry preview for the node's current config |
| STAGES | child layers this block owns, in execution order |
| TENSOR CONTRACT | input and output tensors, including dtype |
| PARAMETER FORMULA | the closed form used for the count |

Editing a config field re-runs the preview and the validation; **Validate & count exact parameters** asks the
backend for the authoritative count for this node.

## 5. The drawing versus the trained model

The canvas is one path through the model. `n_layers` and the residual connections live in the global config, not
in the drawing, and the footer **PARAMETERS** figure comes from `/api/networks/estimate`, which answers as a stack
of `n_layers` blocks. With the five blocks on the canvas the node badges sum to 16,253,440 while the footer reads
27,263,488, because the footer describes the model the global config implies. Read the badges for "this block",
the footer for "the run". This is the known limit recorded in section 23.6 of the audit.

## 6. Presets and saved networks

* Built-in presets ship a global config only; their canvas is composed from the registry, so a preset can never
  place a node the runtime cannot build.
* Presets with `architecture_type` `cnn` deliberately leave the canvas empty and say so: the blueprint describes a
  transformer, and inventing convolution blocks would be a guess. Pick convolution blocks from Advanced.
* Saved networks from older versions have no graph data; loading one applies its config and composes the same
  registry chain.
* The first-visit seed runs once. Clearing or loading a canvas is never overwritten by it.

## 7. From canvas to training

1. Check the status strip under the canvas: **Validated** or **Validated with warnings**, plus every issue.
2. Press **Save Model** to persist the network, then **Deploy to Training** (it saves first, then navigates).

## 8. When something is wrong

| Message | Cause | What to do |
| --- | --- | --- |
| "No node on the canvas can be executed as a backbone block" | no node maps to a `[B, S, D] -> [B, S, D]` registry component (for example only an embedding and a head) | add a norm, attention or FFN block |
| "Issues Found" | the validation found a real problem: unwired node, incompatible contract, bad config | open the list; each entry names the node or component it is about |
| "... maps [B, S] (int64) -> [B, S, d_model]; only [B, S, D] -> [B, S, D] can be a backbone block" | an embedding or a head is drawn on the canvas | expected; the wrapper supplies that module |
| Guide shows `0/5` on a canvas that looks complete | the nodes are legacy layer-type nodes without a registry component | clear the canvas and use **Place Full Flow** |
| A component is missing from Easy | it cannot train as a backbone block | switch to **Advanced** |

## 9. Where the numbers come from

Component lists, contracts, parameter counts and previews come from the backend registry
(`/api/networks/components`, `/api/networks/components/preview`, `/api/networks/validate`,
`/api/networks/estimate`). Nothing in the studio hard-codes what a component costs.
