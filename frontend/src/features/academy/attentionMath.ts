import { headGroupMap, type NormalizedArchitecture } from "./architecture";

export interface AttentionToken { id: number | null; text: string; }

export interface AttentionPart {
  token: AttentionToken;
  query: number[];
  key: number[];
  value: number[];
}

export interface AttentionResult {
  tokens: AttentionToken[];
  head: number;
  kvHead: number;
  nQ: number;
  nKv: number;
  dH: number;
  causal: boolean;
  scale: number;
  parts: AttentionPart[];
  scores: number[][];
  weights: number[][];
  output: number[][];
  entropyBits: number[];
  top: { tokenIndex: number; weight: number }[];
}

function hashString(value: string): number {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normal(rng: () => number): number {
  const u = Math.max(1e-9, rng());
  const v = Math.max(1e-9, rng());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function tokenSeed(token: AttentionToken, index: number): number {
  const base = token.id !== null ? token.id * 2654435761 : hashString(token.text);
  return (base ^ Math.imul(index + 1, 40503)) >>> 0;
}

function tokenVector(token: AttentionToken, index: number, width: number): number[] {
  const seed = tokenSeed(token, index);
  const rng = mulberry32(seed);
  const phase = (seed % 360) * Math.PI / 180;
  return Array.from({ length: width }, (_, dim) => {
    const wave = Math.sin(phase + (dim + 1) * 0.071) * 0.55;
    return wave + normal(rng) * 0.35;
  });
}

function projectionWeights(seed: number, rows: number, cols: number): number[][] {
  const rng = mulberry32(seed);
  const matrix: number[][] = [];
  for (let row = 0; row < rows; row += 1) {
    const values: number[] = [];
    for (let col = 0; col < cols; col += 1) values.push(normal(rng) / Math.sqrt(cols));
    matrix.push(values);
  }
  return matrix;
}

function project(vector: number[], weights: number[][]): number[] {
  return weights.map((row) => row.reduce((sum, weight, index) => sum + weight * vector[index], 0));
}

function softmax(row: number[]): number[] {
  const maximum = Math.max(...row);
  const exps = row.map((value) => Math.exp(value - maximum));
  const sum = exps.reduce((total, value) => total + value, 0);
  return exps.map((value) => value / sum);
}

export function defaultCausal(arch: NormalizedArchitecture): boolean {
  return arch.family !== "encoder_only";
}

export function tokenLimitFor(arch: NormalizedArchitecture): number {
  return arch.dModel >= 1024 ? 10 : 14;
}

export function computeAttention(
  arch: NormalizedArchitecture,
  tokens: AttentionToken[],
  options?: { head?: number; causal?: boolean; seed?: string },
): AttentionResult | null {
  if (arch.attentionMode === "none" || tokens.length === 0) return null;
  const limit = tokenLimitFor(arch);
  const used = tokens.slice(0, limit);
  const nQ = arch.nQ;
  const nKv = arch.nKv;
  const dH = arch.dH;
  const head = Math.max(0, Math.min(options?.head ?? 0, nQ - 1));
  const groups = headGroupMap(nQ, nKv);
  const kvHead = groups[head] ?? 0;
  const causal = options?.causal ?? defaultCausal(arch);
  const seedBase = options?.seed ?? `${arch.id}:${arch.dModel}:${arch.dH}:${nQ}:${nKv}`;
  const width = Math.min(arch.dModel, 512);
  const queryWeights = projectionWeights(hashString(`${seedBase}:q:${head}`), dH, width);
  const keyWeights = projectionWeights(hashString(`${seedBase}:k:${kvHead}`), dH, width);
  const valueWeights = projectionWeights(hashString(`${seedBase}:v:${kvHead}`), dH, width);
  const base = used.map((token, index) => tokenVector(token, index, width));
  const parts: AttentionPart[] = used.map((token, index) => ({
    token,
    query: project(base[index], queryWeights),
    key: project(base[index], keyWeights),
    value: project(base[index], valueWeights),
  }));
  const scale = 1 / Math.sqrt(Math.max(1, dH));
  const scores = parts.map((part, row) => parts.map((other, column) => {
    if (causal && column > row) return Number.NEGATIVE_INFINITY;
    const dot = part.query.reduce((sum, value, dim) => sum + value * other.key[dim], 0);
    return dot * scale;
  }));
  const weights = scores.map((row) => softmax(row.map((value) => Number.isFinite(value) ? value : -1e9)));
  const output = weights.map((row) => {
    const vector = Array.from({ length: dH }, () => 0);
    row.forEach((weight, column) => {
      if (weight === 0) return;
      const value = parts[column].value;
      for (let dim = 0; dim < dH; dim += 1) vector[dim] += weight * value[dim];
    });
    return vector;
  });
  const entropyBits = weights.map((row) => {
    const entropy = -row.reduce((sum, value) => value > 0 ? sum + value * Math.log2(value) : sum, 0);
    const maxEntropy = Math.log2(row.length);
    return maxEntropy > 0 ? entropy / maxEntropy : 0;
  });
  const top = weights.map((row) => {
    let best = 0;
    row.forEach((value, index) => { if (value > row[best]) best = index; });
    return { tokenIndex: best, weight: row[best] };
  });
  return { tokens: used, head, kvHead, nQ, nKv, dH, causal, scale, parts, scores, weights, output, entropyBits, top };
}

export function headShareSummary(arch: NormalizedArchitecture): string {
  if (arch.attentionMode === "mha") return `${arch.nQ} query heads, each with its own K/V head`;
  if (arch.attentionMode === "mqa") return `${arch.nQ} query heads share one K/V head`;
  if (arch.attentionMode === "gqa") return `${arch.nQ / arch.nKv} query heads share each of ${arch.nKv} K/V heads`;
  return "No attention heads in this architecture";
}

export function formatWeight(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

export function truncateTokens(tokens: AttentionToken[], limit: number): { used: AttentionToken[]; hidden: number } {
  return { used: tokens.slice(0, limit), hidden: Math.max(0, tokens.length - limit) };
}
