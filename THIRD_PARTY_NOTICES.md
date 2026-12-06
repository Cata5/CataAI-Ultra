# Third-party notices

This file lists third-party work that shaped or is redistributed with NeuralFoundry. Licences were verified against
the sources named below (their `LICENSE` files were read directly, not assumed).

## 1. Transformer Explainer (design reference, MIT)

- Upstream: https://github.com/poloclub/transformer-explainer
- Live demo: https://poloclub.github.io/transformer-explainer/
- Licence: MIT, `LICENSE` in the repository root
- Copyright: 2022 Polo Club of Data Science (Georgia Tech)

What NeuralFoundry uses:

| Item | How it is used |
| --- | --- |
| Interaction model (horizontal stage line, expandable blocks, head stack, matrix views, textbook panel) | reimplemented in React in `frontend/src/features/academy/explainer/` |
| Animation choreography (Flip expand/collapse, layer carousel, ribbon sweep) | reimplemented with GSAP and GSAP Flip; the ordering of steps follows the upstream comments and code |
| Sampling order (top-50, temperature, top-k, softmax, top-p, renormalise) | ported to `sampling.ts` and covered by unit tests |
| Textbook structure (page per concept with a what-to-look-at list) | rewritten for NeuralFoundry's own vocabulary and architectures |

What is not copied: no Svelte source file, no image, no model file, no CSS rule and no data file from the upstream
repository is redistributed here. The GPT-2 ONNX exports, `mock_data.ts` and the random-vector fallbacks are
deliberately unused because the NeuralFoundry feature shows only values produced by its own models.

## 2. transformer-explainer-zh (Chinese fork, MIT)

- Upstream: https://github.com/crazynomad/transformer-explainer-zh
- Licence: MIT, `LICENSE` in the repository root (same text as upstream)

Consulted for the wording of the textbook explanations and the Chinese-side layout notes. No code or asset from
this fork is redistributed.

## 3. MIT licence text (applies to both projects above)

```text
MIT License

Copyright (c) 2022 Polo Club of Data Science

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 4. Runtime libraries used by the explainer module

| Library | Licence | Use |
| --- | --- | --- |
| GSAP (+ GSAP Flip) | GreenSock standard "no charge" licence | timelines, Flip expand/collapse |
| React, Next.js | MIT | UI runtime |

GSAP is used under the licence terms shipped in `frontend/node_modules/gsap/package.json`; the features used here
(core, Flip) are free for commercial use.

## 5. How to verify

```powershell
# upstream licence
git clone https://github.com/poloclub/transformer-explainer tmp/refs/te
Get-Content tmp/refs/te/LICENSE

# what NeuralFoundry actually contains
Get-ChildItem frontend/src/features/academy/explainer -Recurse -Filter *.tsx
```