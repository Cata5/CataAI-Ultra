/** Q / K / V keep the reference's colour language: blue, red, green, purple attention. */
export const QKV_COLORS = {
  query: "#5aa9f7",
  key: "#f06a6a",
  value: "#4cc38a",
  attention: "#a78bfa",
  embedding: "#7dd3fc",
  mlp: "#f0b45f",
  logit: "#e5e5e5",
  residual: "#8a8a8a",
} as const;

export type VectorColorKey = "query" | "key" | "value" | "attention" | "embedding" | "mlp" | "logit" | "residual";

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** Value -> rgba line colour, the same trick the reference uses for its vectors. */
export function vectorColor(value: number, key: VectorColorKey, alpha = 1): string {
  const base = QKV_COLORS[key];
  const magnitude = clamp(Math.abs(value), 0, 1);
  const weight = 0.25 + 0.75 * Math.pow(magnitude, 0.45);
  const hex = base.replace("#", "");
  const r = parseInt(hex.slice(0, 2), 16);
  const g = parseInt(hex.slice(2, 4), 16);
  const b = parseInt(hex.slice(4, 6), 16);
  return "rgba(" + r + ", " + g + ", " + b + ", " + (alpha * weight).toFixed(3) + ")";
}

/** Row-wise max so every token's vector is scaled by its own magnitude. */
export function rowMax(rows: number[][]): number {
  let max = 1e-6;
  for (const row of rows) {
    for (const value of row) {
      if (Math.abs(value) > max) max = Math.abs(value);
    }
  }
  return max;
}
