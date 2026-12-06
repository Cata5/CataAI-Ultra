import type { ExplainerPayload } from "./types";

/**
 * Textbook pages for the side panel. Written for NeuralFoundry and kept honest
 * about what the loaded model actually does: pages that only make sense for a
 * particular variant are gated by `applies`.
 */

export interface TextbookPage {
  id: string;
  title: string;
  lead: string;
  body: string[];
  look?: string;
  applies?: (payload: ExplainerPayload) => boolean;
  skippedFor?: (payload: ExplainerPayload) => string | null;
}

export const TEXTBOOK_PAGES: TextbookPage[] = [
  {
    id: "tokenization",
    title: "1 · Tokens",
    lead: "A transformer never sees letters. It sees integer ids that index rows of a learned table.",
    body: [
      "The tokenizer splits the prompt into sub-word pieces. NeuralFoundry's bundled BPE vocabulary has 12,288 entries, so a word like \"visualization\" may become several tokens.",
      "The lead token shown in the diagram is the sequence-start marker (id 0), inserted so the model always has a first position to predict from.",
      "Everything downstream — embeddings, attention, logits — is a function of these ids. Change one token and every number on screen changes with it.",
    ],
    look: "Highlight the input column and hover a token to follow its id through every stage.",
  },
  {
    id: "embedding",
    title: "2 · Embeddings",
    lead: "Each token id selects one row of the embedding matrix: a dense vector that the rest of the network will edit.",
    body: [
      "The picture draws one thin line per dimension. Bright lines are large components, faint lines are near zero; the pattern is the vector's signature.",
      "Position matters too. Networks that use additive positions (learned tables or sine waves) add a position vector to the token vector, and the diagram shows both contributions separately.",
      "Rotary position encodings (RoPE) are different: they rotate queries and keys inside attention and never touch the embedding. When the model uses RoPE the position panel says so instead of drawing an invented vector.",
    ],
    look: "Expand the embedding column to separate the token part, the position part and their sum.",
    applies: (payload) => payload.embeddings.position_is_additive,
    skippedFor: (payload) =>
      payload.embeddings.position_kind === "rope"
        ? "This model uses RoPE: positions are injected by rotating Q and K inside attention, not by adding a vector here."
        : null,
  },
  {
    id: "norm",
    title: "3 · Normalisation",
    lead: "Before attention, every token vector is rescaled to a consistent magnitude.",
    body: [
      "RMSNorm divides the vector by its root-mean-square, then multiplies by a learned gain. LayerNorm subtracts the mean before dividing. Either way the output is the same kind of object: a vector of the same width.",
      "Pre-norm blocks normalise the input of each sub-layer and keep a clean residual highway; post-norm blocks normalise after adding. The badge on the block tells you which one this network uses.",
      "Without normalisation, deeper stacks drift: activations either explode or collapse and the learned weights stop meaning anything.",
    ],
    look: "Compare the norm column with the embedding column — same width, different magnitude.",
  },
  {
    id: "qkv",
    title: "4 · Query, key, value",
    lead: "Attention asks a question, offers an answer label, and carries content. Three projections produce them.",
    body: [
      "A query (blue) encodes what a token is looking for. A key (red) encodes what a token offers to others. A value (green) is the content that will be copied if a key matches.",
      "The three projections are separate weight matrices learned during training; nothing forces them to stay distinct, and in a trained model they rarely do.",
      "Each token gets one query per attention head, but keys and values may be shared across heads. The head grid at the top of the attention column shows the real grouping.",
    ],
    look: "Hover a row in the head grid to see which query heads reuse the same key/value head.",
  },
  {
    id: "scores",
    title: "5 · Attention scores",
    lead: "Score(i, j) is the dot product of token i's query with token j's key.",
    body: [
      "The dot product is large when the two vectors point the same way. It is not yet a probability: values can be negative, and they grow with the head dimension.",
      "The matrix on screen is one head of one layer, taken from a real forward pass. Rows are queries, columns are keys.",
      "Hover a cell to see its exact value; hover a row to trace every key that query is comparing itself against.",
    ],
    look: "Reds are positive scores, blues negative ones. Row 0 has only one legal column — check why in the next page.",
  },
  {
    id: "mask",
    title: "6 · Scaling and masking",
    lead: "Divide by √d_head for stability, then forbid the positions a token must not read.",
    body: [
      "The scale keeps the variance of the dot product near one as heads get wider. Diagonal entries on the matrix are usually the largest, which is exactly why the division is needed.",
      "Causal masking removes the future: token i may only attend to positions 0…i. Sliding-window attention goes further and keeps only the last w positions, which the mask pattern on screen shows literally.",
      "Masked cells are drawn as empty, never as zero probabilities — the distinction matters because softmax over an empty set is undefined.",
    ],
    look: "Switch the matrix to \"masked\" and watch the upper triangle go dark.",
  },
  {
    id: "softmax",
    title: "7 · Softmax",
    lead: "Softmax exponentiates each row and normalises it, turning scores into weights that sum to one.",
    body: [
      "Every row of the matrix is a distribution over the tokens this one is allowed to read. A row that is a single spike means the token copies one source and ignores the rest.",
      "Early layers often look structural — attend to the previous token or to yourself. Later layers mix in lexical and semantic matches, but that is a pattern to check, not a rule.",
      "Because rows sum to one, you can read a row as \"share of attention\" and compare rows with each other.",
    ],
    look: "Hover a row: the row and its column are highlighted and the bar under the matrix shows the weights.",
  },
  {
    id: "heads",
    title: "8 · Head mixing",
    lead: "Weights blend the value vectors; heads are concatenated and projected again.",
    body: [
      "For head h, the output is a weighted sum of the value vectors. Different heads therefore contribute different mixtures of the same tokens.",
      "Concatenating the heads restores the full model width, then a fourth projection mixes the heads so the next layer can use information found by several of them at once.",
      "This is where grouped-query attention pays off: keys and values are computed once per KV head and shared, which saves memory without changing the shape of the attention weights.",
    ],
    look: "With GQA, the head grid groups queries and shows which KV head each one reuses.",
  },
  {
    id: "grouping",
    title: "8b · Grouped-query attention",
    lead: "Queries can outnumber keys and values. The diagram must show the real ratio, not a generic one.",
    body: [
      "Multi-head attention: one key/value pair per query head. Multi-query attention: a single shared key/value head. Grouped-query attention sits between the two.",
      "The readout above the matrix states the ratio this network was built with, and the grouping strip lists exactly which query heads share which KV head.",
      "Repeating a KV head is not an approximation of separate heads: the model was trained this way, and the weights it learned in those shared projections already account for the sharing.",
    ],
    look: "Compare the head strip for a GQA model with a MHA one in the architecture library.",
    applies: (payload) => payload.layer?.attention ? payload.layer.attention.kind !== "mha" : false,
  },
  {
    id: "residual",
    title: "9 · Residual connections",
    lead: "Every sub-layer adds its output back to its input instead of replacing it.",
    body: [
      "The residual highway gives gradients a short path to the early layers and lets the model learn small edits on top of a representation it already has.",
      "Some networks scale the branch before adding (by 1/√(2L) for example). The badge next to the block reports the scale this network uses.",
      "After the block, the same vector shape flows to the next layer, which is why the diagram can repeat the whole column stack without redrawing anything.",
    ],
    look: "The thin rails that leave and re-enter the attention and MLP columns are the residual adds.",
  },
  {
    id: "mlp",
    title: "10 · Feed-forward network",
    lead: "Attention moves information between tokens; the MLP transforms each token on its own.",
    body: [
      "In a classic MLP the vector widens into a hidden layer four or more times the model width, passes through an activation such as GELU, and projects back down.",
      "Gated variants (SwiGLU, GeGLU, ReGLU) split the work into a gate branch and an up branch; the activation is applied to the gate, multiplied element-wise with up, then projected down. The diagram labels which branch you are looking at.",
      "Most of a transformer's parameters live here, which is why the parameter count jumps when you widen this layer.",
    ],
    look: "Expand the MLP column: gate, up, element-wise product and the down projection are drawn as separate vectors.",
  },
  {
    id: "stack",
    title: "11 · Layers",
    lead: "A block is one attention step plus one MLP step. Stack many of them and depth emerges.",
    body: [
      "Each layer receives the previous layer's output. Nothing else is carried forward except the residual stream itself.",
      "Use the layer rail to move through the stack. The diagram redraws for the layer you pick, so the attention pattern you see belongs to that layer and not to an average.",
      "Per-layer summaries on the rail show how much each block changes its input, which is a quick way to spot layers that are barely doing anything.",
    ],
    look: "The rail lists delta norms for every layer; the selected layer is the one currently drawn.",
  },
  {
    id: "sampling",
    title: "12 · From logits to a token",
    lead: "The final normalisation feeds a linear layer that scores every vocabulary entry.",
    body: [
      "A logit is an unnormalised score. Temperature divides them: below 1 sharpens the distribution, above 1 flattens it.",
      "Top-k keeps the k best candidates. Top-p keeps the smallest set whose cumulative probability reaches p. Both truncations renormalise what is left, so the bars always sum to one.",
      "The chosen token is sampled from that distribution. In Architecture Exploration mode no weights are loaded, so this panel reports that there are no real logits instead of inventing numbers.",
    ],
    look: "Move the temperature, top-k and top-p sliders and watch the bars and the sampled token change.",
  },
];

export function pageById(id: string | null | undefined): TextbookPage | null {
  if (!id) return null;
  return TEXTBOOK_PAGES.find((page) => page.id === id) || null;
}
