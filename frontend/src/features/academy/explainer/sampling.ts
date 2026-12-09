/**
 * Sampling math for the output stage. Mirrors what the reference explainer does
 * (top-50 candidates -> temperature -> top-k mask -> softmax -> top-p) but runs
 * on the network's own logits, so the bars can react to the sliders without
 * another forward pass.
 */

export interface SamplingOptions {
  temperature: number;
  topK: number | null;
  topP: number | null;
}

export interface Candidate {
  id: number;
  logit: number;
  probability: number;
  token: string;
}

export const DEFAULT_SAMPLING: SamplingOptions = { temperature: 1, topK: null, topP: null };

const MAX_CANDIDATES = 50;

export function normalizeTemperature(value: number): number {
  if (!Number.isFinite(value)) return 1;
  return Math.min(2, Math.max(0.01, value));
}

export function computeProbabilities(
  logits: number[],
  options: SamplingOptions,
  decode?: (id: number) => string,
): Candidate[] {
  if (!logits.length) return [];
  const temperature = normalizeTemperature(options.temperature);
  const ranked = logits
    .map((logit, id) => ({ id, logit }))
    .sort((a, b) => b.logit - a.logit)
    .slice(0, MAX_CANDIDATES);

  const topK = options.topK && options.topK > 0 ? Math.min(Math.floor(options.topK), ranked.length) : ranked.length;
  const kept = ranked.slice(0, topK);

  const scaled = kept.map((item) => item.logit / temperature);
  const max = Math.max(...scaled);
  const exps = scaled.map((value) => Math.exp(value - max));
  const total = exps.reduce((sum, value) => sum + value, 0) || 1;
  let probabilities = exps.map((value) => value / total);

  const topP = options.topP && options.topP > 0 && options.topP < 1 ? options.topP : null;
  if (topP !== null) {
    let cumulative = 0;
    let cutoff = probabilities.length;
    for (let index = 0; index < probabilities.length; index += 1) {
      cumulative += probabilities[index];
      if (cumulative >= topP) {
        cutoff = index + 1;
        break;
      }
    }
    probabilities = probabilities.slice(0, cutoff);
  }

  // Renormalise after the top-p cut so the axis always reads 0..1.
  const visible = probabilities.reduce((sum, value) => sum + value, 0) || 1;
  return probabilities.map((probability, index) => ({
    id: kept[index].id,
    logit: kept[index].logit,
    probability: probability / visible,
    token: decode ? decode(kept[index].id) : "#" + kept[index].id,
  }));
}

/** Deterministic in tests, uniform in the app. */
export function pickCandidate(candidates: Candidate[], random: () => number = Math.random): Candidate | null {
  if (!candidates.length) return null;
  let threshold = random();
  for (const candidate of candidates) {
    threshold -= candidate.probability;
    if (threshold <= 0) return candidate;
  }
  return candidates[candidates.length - 1];
}

export function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface DiagnosticCandidate {
  id: number;
  token: string;
  logit: number;
  rawProbability: number;
  postProbability: number;
  isEos: boolean;
}

export interface DiagnosticReport {
  rows: DiagnosticCandidate[];
  eosRow: DiagnosticCandidate | null;
  fullRawSum: number;
  postSum: number;
}

/**
 * Full-vocabulary raw softmax vs post-sampling distribution for Advanced Inspection.
 * Never fabricates values: operates directly on the model's returned logits.
 */
export function computeDiagnosticProbabilities(
  logits: number[],
  options: SamplingOptions,
  eosTokenId: number | null | undefined,
  decode?: (id: number) => string,
  limit = 10,
): DiagnosticReport {
  if (!logits.length) return { rows: [], eosRow: null, fullRawSum: 0, postSum: 0 };

  let maxLogit = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    if (logits[i] > maxLogit) maxLogit = logits[i];
  }
  const rawExps = new Array<number>(logits.length);
  let rawTotal = 0;
  for (let i = 0; i < logits.length; i += 1) {
    const val = Math.exp(logits[i] - maxLogit);
    rawExps[i] = val;
    rawTotal += val;
  }
  const fullRawSum = rawTotal > 0 ? rawTotal / rawTotal : 0;

  const postCandidates = computeProbabilities(logits, options, decode);
  const postMap = new Map<number, number>();
  let postSum = 0;
  for (const c of postCandidates) {
    postMap.set(c.id, c.probability);
    postSum += c.probability;
  }

  const makeRow = (id: number): DiagnosticCandidate => ({
    id,
    token: decode ? decode(id) : "#" + id,
    logit: logits[id],
    rawProbability: rawTotal > 0 ? rawExps[id] / rawTotal : 0,
    postProbability: postMap.get(id) ?? 0,
    isEos: eosTokenId !== null && eosTokenId !== undefined && id === eosTokenId,
  });

  const rows = postCandidates.slice(0, limit).map((c) => makeRow(c.id));
  const eosRow =
    eosTokenId !== null && eosTokenId !== undefined && eosTokenId >= 0 && eosTokenId < logits.length
      ? makeRow(eosTokenId)
      : null;

  return { rows, eosRow, fullRawSum, postSum };
}
