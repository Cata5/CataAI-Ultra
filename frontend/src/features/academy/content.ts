export type ExplanationLevel = "beginner" | "advanced";

export interface WalkthroughStage {
  id: string;
  title: string;
  short: string;
  beginner: string;
  advanced: string;
  formula: string;
}

export const WALKTHROUGH_STAGES: WalkthroughStage[] = [
  { id: "tokens", title: "Tokenize the text", short: "Text becomes token IDs",
    beginner: "A tokenizer splits text into reusable pieces. Each piece gets an integer ID, because the model does arithmetic rather than reading strings.",
    advanced: "The tokenizer performs subword segmentation and maps pieces to vocabulary indices. The IDs are discrete symbols; no semantic vector exists until the embedding lookup.",
    formula: "text → [t₁, t₂, …, tₛ]" },
  { id: "embed", title: "Look up embeddings", short: "IDs become vectors",
    beginner: "Each token ID selects a learned row from the embedding table. Now every token is a list of numbers the network can transform.",
    advanced: "A vocabulary matrix E ∈ ℝ^(vocab×d_model) maps IDs to dense vectors. These rows are trained; their geometry encodes useful similarities, but not a human-readable dictionary definition.",
    formula: "x_t = E[t] ∈ ℝ^d_model" },
  { id: "position", title: "Add position information", short: "Order enters the model",
    beginner: "Attention by itself sees a bag of tokens. A position signal tells the model which token came first, second, and so on.",
    advanced: "RoPE rotates Q and K by a position-dependent angle, preserving relative dot products. Learned or sinusoidal encodings instead add a position vector to the embedding.",
    formula: "x_t ← x_t + p_t   or   RoPE(q_t, k_t, t)" },
  { id: "qkv", title: "Project queries, keys and values", short: "Three views of each token",
    beginner: "Every token asks a question (query), advertises what it contains (key), and carries information to share (value). These are three learned projections of the same vector.",
    advanced: "Q = XW_Q, K = XW_K, V = XW_V. GQA uses fewer K/V heads than query heads; each KV head is shared by a group of queries, reducing cache size.",
    formula: "Q = XW_Q,  K = XW_K,  V = XW_V" },
  { id: "scores", title: "Score every token pair", short: "Queries meet keys",
    beginner: "A query is compared with every key. A high score means this token finds that token relevant. The scores are scaled so large vectors do not make softmax too sharp.",
    advanced: "S = QKᵀ / √d_head. A causal mask sets future scores to −∞ before softmax, so position t can only read positions ≤ t in a decoder.",
    formula: "S = QKᵀ / √d_head + mask" },
  { id: "mix", title: "Mix the values", short: "Attention becomes an output",
    beginner: "Softmax turns scores into weights that sum to one. The output is a weighted blend of the value vectors, so useful context flows into the current token.",
    advanced: "A = softmax(S), head = AV. Heads are concatenated and projected by W_O back to d_model. Each head can specialize in a different relation.",
    formula: "A = softmax(S),  head = AV" },
  { id: "residual", title: "Add the residual and transform", short: "Stabilize and compute",
    beginner: "The attention result is added back to the original signal. A small feed-forward network then transforms each token on its own, and another residual keeps the signal stable.",
    advanced: "Pre-norm blocks compute x + Attn(Norm(x)), then x + MLP(Norm(x)). The MLP expands to d_ff; SwiGLU uses gate and up projections, so it has three matrices per layer.",
    formula: "x ← x + Attn(Norm(x));  x ← x + MLP(Norm(x))" },
  { id: "logits", title: "Stack, normalize, predict", short: "Layers produce logits",
    beginner: "The block repeats many times. A final normalization prepares the vector, and the output head scores every vocabulary item. Training pushes the correct next token higher.",
    advanced: "After N blocks and a final norm, the LM head produces logits z ∈ ℝ^vocab. Cross-entropy compares z with the target token; gradients flow through every block during backpropagation.",
    formula: "p(next) = softmax(W_head · Norm(x))" },
  { id: "training", title: "Measure the error and update", short: "Training changes the weights",
    beginner: "The model compares its predicted next-token probabilities with the real next token. A loss turns that mistake into a number, and backpropagation adjusts every weight a little.",
    advanced: "Cross-entropy is averaged over predicted positions. Gradients flow backward through the head, blocks and embeddings; the optimizer updates the weights. The architecture file specifies shapes, not the learning rate or optimizer, which belong to the training job.",
    formula: "L = −Σ log p(target);  θ ← θ − η · update(∇θL)" },
];

export const GLOSSARY: { term: string; definition: string }[] = [
  { term: "Residual stream", definition: "The main d_model-wide signal that each block reads from and writes back to. Residual adds make deep stacks trainable." },
  { term: "Query, key, value", definition: "Three learned projections. Queries describe what a token is looking for, keys describe what it offers, and values carry the information that gets mixed." },
  { term: "MHA / GQA / MQA", definition: "Multi-head attention gives every query head its own K/V head. Grouped-query attention shares K/V within groups. Multi-query attention shares one K/V head across all queries." },
  { term: "KV cache", definition: "At inference, past keys and values are stored so each new token does not recompute them. Its size grows with layers × KV heads × head dimension × context length." },
  { term: "Causal mask", definition: "A triangular mask that prevents a decoder from reading future tokens. Encoder-only models such as BERT use bidirectional attention instead." },
  { term: "Pre-norm / post-norm", definition: "Where normalization sits relative to attention and the MLP. Pre-norm is common for deep decoders; post-norm was common in early encoders such as BERT." },
  { term: "SwiGLU", definition: "A gated feed-forward network: down(silu(gate(x)) × up(x)). It uses three projection matrices instead of the standard MLP two." },
  { term: "RoPE", definition: "Rotary position embedding. It rotates query and key pairs by an angle proportional to position, so attention depends on relative distance." },
  { term: "Weight tying", definition: "Reusing the token embedding matrix as the LM head. The head then adds zero new parameters but shares the vocabulary geometry." },
];

export interface ComparisonMetric { key: string; label: string; help: string; }
export const COMPARISON_METRICS: ComparisonMetric[] = [
  { key: "parameters", label: "Parameters", help: "Trainable weights, computed from the same shapes the backend instantiates." },
  { key: "layers", label: "Layers", help: "Repeated blocks in the stack." },
  { key: "width", label: "d_model", help: "Width of the residual stream." },
  { key: "heads", label: "Attention", help: "Query heads and KV heads, with MHA, GQA or MQA grouping." },
  { key: "ffn", label: "Feed-forward", help: "MLP width and activation. Gated activations use three projections." },
  { key: "norm", label: "Normalization", help: "Layer normalization type and pre/post placement." },
  { key: "position", label: "Position", help: "How order enters attention." },
  { key: "context", label: "Context", help: "Maximum sequence length stored in the config." },
  { key: "cache", label: "KV cache @ 4K", help: "2 × layers × KV heads × head dim × 4096 × 2 bytes (bf16)." },
  { key: "training", label: "Training memory", help: "Weights, gradients, optimizer state, activations and workspace at batch 1 × 2048 tokens, bf16." },
];

export const COMPARE_NOTES: Record<string, string> = {
  parameters: "Formula total; the registry count is shown beside it when available.",
  cache: "Inference cache only. It does not include weights or activations.",
  training: "A planning estimate, not a measured peak. Framework overhead varies.",
};

export const SECTION_INTROS = {
  home: "A guided field guide to the architectures you build in NeuralFoundry.",
  explore: "Pick a real registry architecture, then open its blocks and inspect the tensors.",
  explainer: "Run a real prompt through a real forward pass and watch every tensor the network produces.",
  walkthrough: "Follow one token from text to next-token probabilities, one operation at a time.",
  attention: "See how queries and keys produce a probability distribution over earlier tokens.",
  playground: "Change dimensions and watch parameter counts, cache size and validation update.",
  compare: "Put up to four real architectures side by side and compare their trade-offs.",
} as const;
