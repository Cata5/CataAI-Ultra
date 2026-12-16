import type { ExplainerPayload } from "./types";

/**
 * Textbook pages for the popup panel. Kept honest about what the loaded model
 * actually does, with display-mode KaTeX equations and inline `$ ... $` symbol legends.
 */

export interface TextbookPage {
  id: string;
  title: string;
  lead: string;
  formula?: {
    equation: string;
    symbols: string;
  };
  body: string[];
  look?: string;
  applies?: (payload: ExplainerPayload) => boolean;
  skippedFor?: (payload: ExplainerPayload) => string | null;
}

export const TEXTBOOK_PAGES: TextbookPage[] = [
  {
    id: "tokenization",
    title: "1 · Tokens",
    lead: "A transformer never sees letters. It sees integer ids that index rows of a learned vocabulary table.",
    formula: {
      equation: String.raw`x = [t_1, t_2, \dots, t_S], \quad t_i \in \{0, 1, \dots, V - 1\}`,
      symbols: "$S$ = sequence length, $V = 50{,}257$ (GPT-2 BPE vocabulary size). Each integer ID $t_i$ indexes one row of the embedding matrix.",
    },
    body: [
      "The byte-level BPE tokenizer splits the prompt into sub-word pieces. GPT-2 Small uses a 50,257-token vocabulary, so common words stay whole while rare or long words split into reusable sub-words.",
      "Everything downstream — embeddings, attention, MLP activations, and next-token logits — is a deterministic function of these integer IDs. Change one token and every activation updates.",
    ],
    look: "Highlight the input column and hover a token to follow its ID through every stage.",
  },
  {
    id: "embedding",
    title: "2 · Embeddings",
    lead: "Each token ID selects a dense vector from the token embedding table and adds its learned positional vector.",
    formula: {
      equation: String.raw`h_i^{(0)} = W_E[t_i] + W_P[i] \in \mathbb{R}^{d_{\text{model}}}`,
      symbols: "$W_E \\in \\mathbb{R}^{50257 \\times 768}$ is the token embedding table, $W_P \\in \\mathbb{R}^{1024 \\times 768}$ is the learned position table, and $d_{\\text{model}} = 768$.",
    },
    body: [
      "Each thin line in the vector strip represents one dimension of the 768-wide vector. Brighter lines are larger-magnitude components; faint lines are near zero.",
      "Because self-attention is permutation-invariant on its own, adding W_P[i] injects token order directly into the initial residual stream.",
    ],
    look: "Expand the embedding column to inspect the token vector, position vector, and their sum separately.",
    applies: (payload) => payload.embeddings.position_is_additive,
    skippedFor: (payload) =>
      payload.embeddings.position_kind === "rope"
        ? "This model uses RoPE: positions are injected by rotating Q and K inside attention, not by adding a vector here."
        : null,
  },
  {
    id: "norm",
    title: "3 · Layer Normalization",
    lead: "Before each sub-layer (Pre-LN), every token vector is standardized to zero mean and unit variance.",
    formula: {
      equation: String.raw`\operatorname{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta`,
      symbols: "$\\mu = \\operatorname{mean}(x)$, $\\sigma^2 = \\operatorname{var}(x)$, $\\varepsilon = 10^{-5}$, and $\\gamma, \\beta \\in \\mathbb{R}^{768}$ are learned scale and shift vectors.",
    },
    body: [
      "GPT-2 uses Pre-LayerNorm: normalization runs before Attention and before the MLP, keeping the residual highway clean so gradients flow cleanly through all 12 blocks.",
      "Without normalization, activations across deep layers drift in scale, causing dot products and softmax distributions to saturate.",
    ],
    look: "Compare the norm column with the embedding column — same width, stabilized magnitude.",
  },
  {
    id: "qkv",
    title: "4 · Query, Key, Value Projections",
    lead: "Three learned linear projections turn each normalized token vector into a Query (what it seeks), Key (what it offers), and Value (what it passes along).",
    formula: {
      equation: String.raw`Q = XW_Q + b_Q, \quad K = XW_K + b_K, \quad V = XW_V + b_V`,
      symbols: "Split into $H = 12$ heads of dimension $d_h = 64$ each ($12 \\times 64 = 768$). GPT-2 computes $Q, K, V$ together via a single $\\operatorname{Conv1D}(768 \\to 2304)$.",
    },
    body: [
      "Query (blue) encodes what context a token is looking for; Key (red) encodes what information a token advertises; Value (green) carries the actual features copied when a query matches a key.",
      "Each head operates in its own 64-dimensional subspace, allowing the model to track syntax, coreference, and semantics in parallel.",
    ],
    look: "Select different heads in the head grid to see how each head specializes.",
  },
  {
    id: "scores",
    title: "5 · Attention Scores",
    lead: "Score(i, j) is the dot product between token i's Query and token j's Key, measuring how relevant token j is to token i.",
    formula: {
      equation: String.raw`\operatorname{Score}(i, j) = q_i \cdot k_j^{\top} = \sum_{m=1}^{d_h} q_{i,m} k_{j,m}`,
      symbols: "$q_i, k_j \\in \\mathbb{R}^{64}$. Positive scores (red) mean vectors align; negative scores (blue) mean they oppose.",
    },
    body: [
      "The matrix shows one head of one layer from the live forward pass. Rows are query tokens (who is attending) and columns are key tokens (who is being attended to).",
      "Raw dot products are not yet probabilities: they can be negative and their variance grows with d_h = 64.",
    ],
    look: "Hover any cell to inspect its exact score, or hover a row to trace every key that query compares itself against.",
  },
  {
    id: "mask",
    title: "6 · Scaling & Causal Masking",
    lead: "Divide scores by √d_h to keep variance near 1, then mask out future tokens with −∞ so token i cannot peek ahead.",
    formula: {
      equation: String.raw`\tilde{S}_{i,j} = \frac{q_i \cdot k_j^{\top}}{\sqrt{d_h}} + M_{i,j}, \qquad M_{i,j} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}`,
      symbols: "$\\sqrt{d_h} = \\sqrt{64} = 8$ keeps variance near 1; setting future positions ($j > i$) to $-\\infty$ ensures $\\exp(-\\infty) = 0$ after softmax.",
    },
    body: [
      "Dividing by √64 = 8 prevents large dot products from pushing softmax into flat, zero-gradient regions.",
      "Causal masking enforces autoregressive generation: token i may only attend to positions 0…i (the lower triangle).",
    ],
    look: "Switch the matrix to \"masked\" to see the upper triangle removed.",
  },
  {
    id: "softmax",
    title: "7 · Attention Softmax",
    lead: "Softmax converts each masked score row into a probability distribution that sums to 1.",
    formula: {
      equation: String.raw`\alpha_{i,j} = \frac{\exp(\tilde{S}_{i,j})}{\sum_{k \le i} \exp(\tilde{S}_{i,k})}, \qquad \operatorname{Output}_i = \sum_{j \le i} \alpha_{i,j} v_j`,
      symbols: "$\\alpha_{i,j} \\in [0, 1]$ is the attention probability from query $i$ to key $j$; $v_j$ is key $j$'s Value vector.",
    },
    body: [
      "Each row sums to 1.0 (100%). A sharp spike on one column means the token copies heavily from that single source; a spread row blends context across multiple tokens.",
      "Finally, all head outputs are concatenated back to d_model and projected through W_O.",
    ],
    look: "Hover a cell to see the exact attention percentage between the query and key tokens.",
  },
  {
    id: "heads",
    title: "8 · Head mixing",
    lead: "Weights blend the value vectors; heads are concatenated and projected again.",
    formula: {
      equation: String.raw`\operatorname{MultiHead}(X) = \operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_H) W_O`,
      symbols: "$\\operatorname{head}_h = \\sum_j \\alpha_{i,j}^{(h)} v_j^{(h)} \\in \\mathbb{R}^{d_h}$, concatenated to $\\mathbb{R}^{H \\cdot d_h}$ and mixed by $W_O \\in \\mathbb{R}^{d_{\\text{model}} \\times d_{\\text{model}}}$.",
    },
    body: [
      "For head h, the output is a weighted sum of the value vectors. Different heads therefore contribute different mixtures of the same tokens.",
      "Concatenating the heads restores the full model width, then a fourth projection mixes the heads so the next layer can use information found by several of them at once.",
    ],
    look: "With GQA, the head grid groups queries and shows which KV head each one reuses.",
  },
  {
    id: "grouping",
    title: "8b · Grouped-query attention",
    lead: "Queries can outnumber keys and values. The diagram shows the real sharing ratio.",
    formula: {
      equation: String.raw`g = \frac{n_Q}{n_{\text{KV}}}, \qquad k_{\text{head}}(h) = k_{\lfloor h / g \rfloor}, \qquad v_{\text{head}}(h) = v_{\lfloor h / g \rfloor}`,
      symbols: "For SmolLM2-135M, $n_Q = 9$ and $n_{\\text{KV}} = 3$, so $g = 3$ query heads share each KV head — shrinking the KV cache by $3\\times$.",
    },
    body: [
      "Multi-head attention (MHA) gives every query head its own KV head; Multi-query attention (MQA) uses 1 shared KV head; Grouped-query attention (GQA) sits in between.",
      "Repeating a KV head is not an approximation: the model is trained with shared KV projections directly.",
    ],
    look: "Click heads 0, 1, 2 in SmolLM2 to see all three share KV 0.",
    applies: (payload) => (payload.layer?.attention ? payload.layer.attention.kind !== "mha" : false),
  },
  {
    id: "residual",
    title: "9 · Residual connections",
    lead: "Every sub-layer adds its output back to its input instead of replacing it.",
    formula: {
      equation: String.raw`x' = x + \operatorname{Attn}(\operatorname{Norm}_1(x)), \qquad y = x' + \operatorname{MLP}(\operatorname{Norm}_2(x'))`,
      symbols: "The identity path $+x$ preserves earlier representations and gives gradients an unobstructed highway across all $L$ blocks.",
    },
    body: [
      "The residual highway gives gradients a short path to the early layers and lets the model learn small edits on top of a representation it already has.",
      "After each block, the same vector shape flows to the next layer.",
    ],
    look: "The rails that leave and re-enter the attention and MLP columns are the residual additions.",
  },
  {
    id: "mlp",
    title: "10 · Feed-forward network",
    lead: "Attention moves information between tokens; the MLP transforms each token on its own.",
    formula: {
      equation: String.raw`\operatorname{MLP}(x) = \operatorname{GELU}(x W_{\text{fc}} + b_1) W_{\text{proj}} + b_2`,
      symbols: "$W_{\\text{fc}} \\in \\mathbb{R}^{768 \\times 3072}$ expands $4\\times$, $\\operatorname{GELU}$ gates non-linearly, and $W_{\\text{proj}} \\in \\mathbb{R}^{3072 \\times 768}$ projects back.",
    },
    body: [
      "In a classic MLP the vector widens into a hidden layer 4× the model width, passes through GELU, and projects back down.",
      "Gated variants (SwiGLU, GeGLU) split the expansion into a gate branch and an up branch multiplied elementwise before projecting down.",
    ],
    look: "Inspect the MLP column to compare 1-branch GELU (GPT-2) against 2-branch SwiGLU (SmolLM2) and GeGLU (Flan-T5).",
  },
  {
    id: "stack",
    title: "11 · Layers",
    lead: "A block is one attention step plus one MLP step. Stack many of them and depth emerges.",
    body: [
      "Each layer receives the previous layer's output. Nothing else is carried forward except the residual stream itself.",
      "Use the layer rail to move through the stack. The diagram redraws for the exact layer you pick.",
    ],
    look: "The rail lists delta norms for every layer; the selected layer is the one currently drawn.",
  },
  {
    id: "sampling",
    title: "12 · From logits to a token",
    lead: "The final normalisation feeds a linear layer that scores every vocabulary entry.",
    formula: {
      equation: String.raw`z = \operatorname{Norm}_f(h_S^{(L)}) W_E^{\top}, \qquad P(t \mid x) = \operatorname{softmax}\!\left(\frac{z}{T}\right)`,
      symbols: "$z \\in \\mathbb{R}^{V}$ are raw logits, $T > 0$ is temperature, and $W_E^{\\top}$ projects back into vocabulary space.",
    },
    body: [
      "A logit is an unnormalised score. Temperature divides them: below 1 sharpens the distribution, above 1 flattens it.",
      "Top-k keeps the k best candidates; Top-p keeps the smallest set whose cumulative probability reaches p. Both renormalise so bars sum to 1.",
    ],
    look: "Move the temperature, top-k and top-p sliders and watch the bars and sampled token update live.",
  },
  {
    id: "encdec_cross",
    title: "Cross-Attention (Decoder Q → Encoder K, V)",
    lead: "Cross-Attention bridges the two halves of an Encoder–Decoder model: the Decoder asks questions (Q), and the Encoder's final states supply the answers (K, V).",
    formula: {
      equation: String.raw`\operatorname{CrossAttn}(H_{\text{dec}}, H_{\text{enc}}) = \operatorname{softmax}\!\left(Q_{\text{dec}} K_{\text{enc}}^{\top}\right) V_{\text{enc}}`,
      symbols: "$Q_{\\text{dec}} = H_{\\text{dec}} W_Q \\in \\mathbb{R}^{S_{\\text{tgt}} \\times 512}$, $K_{\\text{enc}} = H_{\\text{enc}} W_K \\in \\mathbb{R}^{S_{\\text{src}} \\times 512}$, $V_{\\text{enc}} = H_{\\text{enc}} W_V \\in \\mathbb{R}^{S_{\\text{src}} \\times 512}$.",
    },
    body: [
      "Because the target length (S_tgt) and source length (S_src) are independent, the attention matrix is rectangular [S_tgt × S_src] — rows are Decoder target tokens, columns are Encoder source tokens.",
      "There is NO causal mask here: while generating any output word (e.g. 'Le' or 'chat'), the Decoder can inspect the entire source sentence and focus sharply on the matching source words.",
      "Every Decoder layer re-queries the same final Encoder output H_enc, refining how source meaning is translated into the next target token.",
    ],
    look: "Hover a target row to see which source columns in the Encoder it attends to most strongly.",
  },
  {
    id: "encdec_encoder",
    title: "Encoder Self-Attention (Bidirectional)",
    lead: "The Encoder reads the entire source prompt at once with NO causal mask — every source token attends to both earlier and later source tokens.",
    formula: {
      equation: String.raw`\operatorname{EncSelfAttn}(H_{\text{enc}}) = \operatorname{softmax}\!\left(Q_{\text{enc}} K_{\text{enc}}^{\top} + B_{\text{rel}}\right) V_{\text{enc}}`,
      symbols: "$Q_{\\text{enc}}, K_{\\text{enc}}, V_{\\text{enc}} \\in \\mathbb{R}^{S_{\\text{src}} \\times 512}$ come from the source prompt. $B_{\\text{rel}}(i - j)$ is T5's learned relative position bias; no causal mask $M$ is applied.",
    },
    body: [
      "Unlike GPT-2 or SmolLM2 (which must hide future tokens during left-to-right generation), the Encoder already has the complete source prompt before decoding begins.",
      "Allowing full bidirectional attention lets early words read later context, producing rich contextual vectors H_enc for the Decoder.",
      "Notice the heatmap is a completely filled [S_src × S_src] square — no blank upper-right triangle.",
    ],
    look: "Check the upper-right triangle of the matrix: unlike GPT-2, those cells are active because source tokens can look ahead.",
  },
  {
    id: "encdec_decoder",
    title: "Decoder Self-Attention (Causal)",
    lead: "Before querying the Encoder, the Decoder runs causal self-attention over the target tokens generated so far — using a lower-triangular mask just like GPT-2.",
    formula: {
      equation: String.raw`\operatorname{DecSelfAttn}(H_{\text{dec}}) = \operatorname{softmax}\!\left(Q_{\text{dec}} K_{\text{dec}}^{\top} + B_{\text{rel}} + M_{\text{causal}}\right) V_{\text{dec}}`,
      symbols: "$Q_{\\text{dec}}, K_{\\text{dec}}, V_{\\text{dec}} \\in \\mathbb{R}^{S_{\\text{tgt}} \\times 512}$ come from the Decoder target prefix. $M_{i,j} = -\\infty$ for $j > i$ prevents peeking at future target tokens.",
    },
    body: [
      "The Decoder generates one token at a time (starting from <pad>). Causal self-attention lets each target position track grammar, phrasing, and what words have already been written.",
      "Immediately after this sub-layer, the updated Decoder state enters Cross-Attention to fetch the next piece of content from the Encoder.",
      "Notice the heatmap is a smaller [S_tgt × S_tgt] lower-triangular matrix.",
    ],
    look: "Compare this lower-triangular [S_tgt × S_tgt] matrix against the full [S_src × S_src] Encoder matrix and rectangular [S_tgt × S_src] Cross-Attention matrix.",
  },
];

const MODERN_DECODER_OVERRIDES: Record<string, Partial<TextbookPage>> = {
  embedding: {
    title: "2 · Token Embeddings (No W_P · RoPE)",
    lead: "Modern decoders drop the learned positional table W_P entirely. Position is injected later by rotating Q and K with RoPE.",
    formula: {
      equation: String.raw`h_i^{(0)} = W_E[t_i] \in \mathbb{R}^{576} \quad (\text{no } W_P[i]\text{ added})`,
      symbols: "$W_E \\in \\mathbb{R}^{49152 \\times 576}$. Removing $W_P$ lets the model generalize to longer contexts via Rotary Position Embeddings (RoPE).",
    },
    body: [
      "Unlike GPT-2, SmolLM2-135M does not add a learned position vector to the token embedding. Every token enters block 0 with only its semantic embedding.",
      "Relative position is instead encoded multiplicatively inside self-attention by rotating pairs of Query and Key dimensions by position-dependent angles.",
    ],
  },
  norm: {
    title: "3 · RMSNorm (vs. GPT-2 LayerNorm)",
    lead: "RMSNorm normalizes by the root-mean-square alone — dropping mean subtraction and learned bias β for faster, equally stable training.",
    formula: {
      equation: String.raw`\operatorname{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}}`,
      symbols: "$d = 576$, $\\varepsilon = 10^{-5}$, $\\gamma \\in \\mathbb{R}^{576}$ (learned gain, no bias $\\beta$). Used by Llama, Qwen, Mistral, Gemma, and SmolLM2.",
    },
    body: [
      "Zhang & Sennrich (2019) showed that re-scaling invariance — not mean re-centering — accounts for most of LayerNorm's stabilization benefit.",
      "Dropping the mean calculation and bias vector cuts normalization compute and memory traffic across all 30 layers.",
    ],
  },
  qkv: {
    title: "4 · RoPE + Grouped-Query Attention (9Q / 3KV)",
    lead: "SmolLM2 uses 9 Query heads sharing just 3 Key/Value heads (3:1 GQA), cutting KV-cache memory by 3×, and rotates Q & K with RoPE.",
    formula: {
      equation: String.raw`R_{\Theta, m}^{d} x = x \odot \cos(m\Theta) + \operatorname{rot}_{90}(x) \odot \sin(m\Theta), \qquad n_{\text{KV}} = \frac{n_Q}{3} = 3`,
      symbols: "$m$ = token position, $\\theta_k = 100{,}000^{-2k/d_h}$. Because $(R_m q)^{\\top}(R_n k)$ depends only on $(m - n)$, attention scores naturally encode relative distance.",
    },
    body: [
      "In GPT-2 (MHA), every Query head has its own Key and Value head (12Q / 12KV). In GQA (Ainslie et al., 2023), groups of 3 Query heads share 1 Key and 1 Value head.",
      "Sharing KV heads shrinks the autoregressive KV cache by 3× with virtually zero quality loss — a key reason modern LLMs fit long contexts on 6–8 GB GPUs.",
    ],
  },
  mlp: {
    title: "10 · SwiGLU Feed-Forward Network",
    lead: "Instead of GPT-2's single-branch GELU MLP, modern decoders split the expansion into a SiLU-activated Gate branch and a linear Up branch multiplied elementwise.",
    formula: {
      equation: String.raw`\operatorname{SwiGLU}(x) = \bigl(\operatorname{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\bigr) W_{\text{down}}, \qquad \operatorname{SiLU}(z) = \frac{z}{1 + e^{-z}}`,
      symbols: "$W_{\\text{gate}}, W_{\\text{up}} \\in \\mathbb{R}^{576 \\times 1536}$, $W_{\\text{down}} \\in \\mathbb{R}^{1536 \\times 576}$. Three weight matrices instead of two, with a narrower hidden width ($1536$) to match parameter count.",
    },
    body: [
      "Shazeer (2020) found that multiplicative gating (SwiGLU) consistently outperforms standard GELU/ReLU MLPs at the same parameter and compute budget.",
      "Inspect the Gate and Up strips in the MLP column to see how the SiLU gate selectively filters features before projecting back down to 576 dimensions.",
    ],
  },
};

const ENCDEC_OVERRIDES: Record<string, Partial<TextbookPage>> = {
  embedding: {
    title: "2 · Shared Embeddings + Relative Position Bias",
    lead: "Flan-T5 shares one embedding table between Encoder and Decoder, and injects position as a learned relative bias inside attention instead of adding W_P.",
    formula: {
      equation: String.raw`H_{\text{enc}}^{(0)} = W_E[x_{\text{src}}], \qquad H_{\text{dec}}^{(0)} = W_E[x_{\text{tgt}}] \in \mathbb{R}^{512}`,
      symbols: "$W_E \\in \\mathbb{R}^{32128 \\times 512}$ is shared across Encoder, Decoder, and LM Head. Position is added as a bucketed scalar bias $b(i - j)$ inside attention scores.",
    },
    body: [
      "The Encoder reads the entire source prompt bidirectionally, producing contextualized source vectors H_enc.",
      "The Decoder starts from <pad> plus any target prefix and predicts the next target token autoregressively while querying H_enc through Cross-Attention.",
    ],
  },
  qkv: {
    title: "4 · Cross-Attention Q (Decoder) × K, V (Encoder)",
    lead: "In Cross-Attention, Queries come from the Decoder's target tokens while Keys and Values come from the Encoder's final hidden states.",
    formula: {
      equation: String.raw`Q = H_{\text{dec}} W_Q, \qquad K = H_{\text{enc}} W_K, \qquad V = H_{\text{enc}} W_V`,
      symbols: "$Q \\in \\mathbb{R}^{S_{\\text{tgt}} \\times 512}$, $K, V \\in \\mathbb{R}^{S_{\\text{src}} \\times 512}$ across $H = 8$ heads ($d_h = 64$).",
    },
    body: [
      "Unlike self-attention where Q, K, and V all come from the same sequence, Cross-Attention bridges two separate sequences of different lengths.",
      "Switch between Cross-Attn, Encoder (Bidirectional), and Decoder (Causal) in the Attention column to compare all three mechanisms live.",
    ],
  },
  scores: {
    title: "5 · Rectangular Cross-Attention & Bidirectional Self-Attention",
    lead: "Cross-Attention produces a rectangular [target × source] matrix, while the Encoder's self-attention is a full unmasked bidirectional square.",
    formula: {
      equation: String.raw`\operatorname{CrossAttn}(H_{\text{dec}}, H_{\text{enc}}) = \operatorname{softmax}\!\left(Q_{\text{dec}} K_{\text{enc}}^{\top}\right) V_{\text{enc}}`,
      symbols: "Rows index Decoder target tokens ($S_{\\text{tgt}}$); columns index Encoder source tokens ($S_{\\text{src}}$). T5 omits $1/\\sqrt{d_h}$ scaling and adds relative bias in self-attention.",
    },
    body: [
      "Every Decoder token can attend to every Encoder token — there is no causal mask in Cross-Attention or Encoder Self-Attention.",
      "Only the Decoder's own self-attention layer uses a lower-triangular causal mask so target generation cannot peek ahead.",
    ],
  },
  mlp: {
    title: "10 · GeGLU Feed-Forward Network",
    lead: "Flan-T5 uses a gated GeGLU FFN: a GELU-activated gate branch multiplied elementwise with a linear up branch.",
    formula: {
      equation: String.raw`\operatorname{GeGLU}(x) = \bigl(\operatorname{GELU}(x W_{i0}) \odot (x W_{i1})\bigr) W_o`,
      symbols: "$W_{i0}, W_{i1} \\in \\mathbb{R}^{512 \\times 1024}$ and $W_o \\in \\mathbb{R}^{1024 \\times 512}$. Same gated structure as SwiGLU, using $\\operatorname{GELU}$ instead of $\\operatorname{SiLU}$.",
    },
    body: [
      "Both the 6 Encoder blocks and 6 Decoder blocks contain a GeGLU FFN sub-layer after attention.",
      "Compare the two branches (Gate and Up) and their elementwise product Gate × Up directly in the MLP column.",
    ],
  },
};

export type TextbookVariant = "classic" | "modern" | "encdec";

export function pageById(id: string | null | undefined, variant: boolean | TextbookVariant = false): TextbookPage | null {
  if (!id) return null;
  const base = TEXTBOOK_PAGES.find((page) => page.id === id) || null;
  if (!base) return null;
  const resolved: TextbookVariant = variant === true ? "modern" : variant === false ? "classic" : variant;
  if (resolved === "classic") return base;
  const override = resolved === "encdec" ? ENCDEC_OVERRIDES[id] : MODERN_DECODER_OVERRIDES[id];
  return override ? { ...base, ...override } : base;
}
