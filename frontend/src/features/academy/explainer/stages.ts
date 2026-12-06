/**
 * The twelve forward-pass stages the walkthrough replays. Each stage names the
 * tensors it shows and which columns light up, so the animation and the
 * textbook panel stay in lockstep with the real payload.
 */

export type ColumnId = "input" | "embedding" | "norm" | "qkv" | "attention" | "heads" | "mlp" | "output";
export type MatrixKey = "scores" | "scaled" | "masked" | "probabilities";
export type MlpPart = "input" | "gate" | "up" | "expanded" | "output";

export interface Stage {
  id: string;
  index: number;
  title: string;
  label: string;
  summary: string;
  columns: ColumnId[];
  matrix: MatrixKey | null;
  mlpPart: MlpPart | null;
  pageId: string;
}

export const STAGES: Stage[] = [
  {
    id: "tokens",
    index: 1,
    title: "The prompt becomes tokens",
    label: "Tokens",
    summary: "The tokenizer splits the prompt into the ids this network was trained on.",
    columns: ["input"],
    matrix: null,
    mlpPart: null,
    pageId: "tokenization",
  },
  {
    id: "embedding",
    index: 2,
    title: "Tokens become vectors",
    label: "Embedding",
    summary: "Each id indexes a row of the embedding table; positional information is added on top when the model uses additive positions.",
    columns: ["input", "embedding"],
    matrix: null,
    mlpPart: null,
    pageId: "embedding",
  },
  {
    id: "norm",
    index: 3,
    title: "Normalise before attention",
    label: "Pre-norm",
    summary: "A normalisation layer rescales each token vector so the attention projections see a stable scale.",
    columns: ["norm"],
    matrix: null,
    mlpPart: null,
    pageId: "norm",
  },
  {
    id: "qkv",
    index: 4,
    title: "Query, key and value",
    label: "Q · K · V",
    summary: "Three learned projections turn every token vector into a query, a key and a value. Blue questions, red labels of what a token offers, green content.",
    columns: ["qkv"],
    matrix: null,
    mlpPart: null,
    pageId: "qkv",
  },
  {
    id: "scores",
    index: 5,
    title: "Queries meet keys",
    label: "Scores",
    summary: "Each query is compared with every key by a dot product, giving one raw score per pair of tokens.",
    columns: ["qkv", "attention"],
    matrix: "scores",
    mlpPart: null,
    pageId: "scores",
  },
  {
    id: "mask",
    index: 6,
    title: "Scale, then mask the future",
    label: "Scale + mask",
    summary: "Scores are divided by the square root of the head size, then every position a token is not allowed to read is removed.",
    columns: ["attention"],
    matrix: "masked",
    mlpPart: null,
    pageId: "mask",
  },
  {
    id: "softmax",
    index: 7,
    title: "Softmax turns scores into weights",
    label: "Softmax",
    summary: "Each row becomes a probability distribution: the weights say how much of every other token this token will copy.",
    columns: ["attention"],
    matrix: "probabilities",
    mlpPart: null,
    pageId: "softmax",
  },
  {
    id: "heads",
    index: 8,
    title: "Weighted values, then heads are combined",
    label: "Value blend",
    summary: "Attention weights mix the value vectors, heads are concatenated and one more projection produces the attention output.",
    columns: ["heads"],
    matrix: "probabilities",
    mlpPart: null,
    pageId: "heads",
  },
  {
    id: "residual",
    index: 9,
    title: "Add the residual",
    label: "Residual",
    summary: "The attention output is scaled and added back to the token vector, so nothing computed earlier is lost.",
    columns: ["embedding", "output"],
    matrix: null,
    mlpPart: null,
    pageId: "residual",
  },
  {
    id: "mlp",
    index: 10,
    title: "The feed-forward layer thinks",
    label: "MLP",
    summary: "The vector is expanded into a much wider hidden layer, passed through its activation, and projected back down.",
    columns: ["mlp"],
    matrix: null,
    mlpPart: "expanded",
    pageId: "mlp",
  },
  {
    id: "block",
    index: 11,
    title: "Close the block and repeat",
    label: "Next block",
    summary: "A second residual add ends the block; the same pattern repeats for every layer of the stack.",
    columns: ["output"],
    matrix: null,
    mlpPart: "output",
    pageId: "stack",
  },
  {
    id: "logits",
    index: 12,
    title: "Logits and the next token",
    label: "Logits",
    summary: "After the final normalisation the language-model head scores every vocabulary entry; temperature, top-k and top-p decide what comes next.",
    columns: ["output"],
    matrix: null,
    mlpPart: null,
    pageId: "sampling",
  },
];

export function stageById(id: string): Stage | undefined {
  return STAGES.find((stage) => stage.id === id);
}
