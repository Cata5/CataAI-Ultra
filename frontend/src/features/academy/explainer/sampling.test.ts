import { describe, expect, it } from "vitest";
import { computeProbabilities, mulberry32, normalizeTemperature, pickCandidate } from "./sampling";

const logits = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const decode = (id: number) => "t" + id;

describe("computeProbabilities", () => {
  it("renormalises top-k candidates to sum to one", () => {
    const candidates = computeProbabilities(logits, { temperature: 1, topK: 3, topP: null }, decode);
    expect(candidates).toHaveLength(3);
    expect(candidates.map((candidate) => candidate.id)).toEqual([9, 8, 7]);
    const total = candidates.reduce((sum, candidate) => sum + candidate.probability, 0);
    expect(total).toBeCloseTo(1, 10);
    expect(candidates[0].probability).toBeGreaterThan(candidates[1].probability);
    expect(candidates[0].token).toBe("t9");
  });

  it("sharpens with low temperature and flattens with high temperature", () => {
    const cold = computeProbabilities(logits, { temperature: 0.2, topK: 2, topP: null }, decode);
    const warm = computeProbabilities(logits, { temperature: 2, topK: 2, topP: null }, decode);
    expect(cold[0].probability).toBeGreaterThan(warm[0].probability);
  });

  it("clamps invalid temperatures instead of producing NaN", () => {
    expect(normalizeTemperature(0)).toBe(0.01);
    expect(normalizeTemperature(-3)).toBe(0.01);
    expect(normalizeTemperature(50)).toBe(2);
    expect(normalizeTemperature(Number.NaN)).toBe(1);
    const candidates = computeProbabilities(logits, { temperature: 0, topK: 2, topP: null }, decode);
    expect(candidates.every((candidate) => Number.isFinite(candidate.probability))).toBe(true);
  });

  it("truncates with top-p and keeps the smallest set that reaches p", () => {
    const candidates = computeProbabilities(logits, { temperature: 1, topK: 10, topP: 0.8 }, decode);
    expect(candidates.length).toBeLessThan(10);
    const total = candidates.reduce((sum, candidate) => sum + candidate.probability, 0);
    expect(total).toBeCloseTo(1, 10);
  });

  it("returns an empty list when there are no logits", () => {
    expect(computeProbabilities([], { temperature: 1, topK: 5, topP: null })).toEqual([]);
  });

  it("labels candidates by id when no decoder is supplied", () => {
    const candidates = computeProbabilities(logits, { temperature: 1, topK: 1, topP: null });
    expect(candidates[0].token).toBe("#9");
  });
});

describe("pickCandidate", () => {
  it("is deterministic for a fixed seed", () => {
    const candidates = computeProbabilities(logits, { temperature: 1, topK: 5, topP: null }, decode);
    const a = pickCandidate(candidates, mulberry32(42));
    const b = pickCandidate(candidates, mulberry32(42));
    expect(a?.id).toBe(b?.id);
  });

  it("always returns the only candidate", () => {
    const candidates = computeProbabilities(logits, { temperature: 1, topK: 1, topP: null }, decode);
    expect(pickCandidate(candidates, () => 0.999)?.id).toBe(9);
  });

  it("returns null for an empty distribution", () => {
    expect(pickCandidate([], () => 0.5)).toBeNull();
  });

  it("reaches every candidate as the random value sweeps 0..1", () => {
    const candidates = computeProbabilities([0, 10], { temperature: 1, topK: 2, topP: null }, decode);
    expect(pickCandidate(candidates, () => 0)?.id).toBe(1);
    expect(pickCandidate(candidates, () => 0.999999)?.id).toBe(0);
  });
});
