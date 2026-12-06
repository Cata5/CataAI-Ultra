/** Display helpers shared by every column. */

export function displayToken(text: string): string {
  if (!text) return "∅";
  return text.replace(/ /g, "·").replace(/\n/g, "↵");
}

export function shortNumber(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  const abs = Math.abs(value);
  if (abs !== 0 && abs < 0.001) return value.toExponential(1);
  if (abs >= 1000) return value.toFixed(0);
  return value.toFixed(digits).replace(/0+$/, "").replace(/\.$/, "");
}

export function percent(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return (value * 100).toFixed(value < 0.01 ? 2 : 1) + "%";
}

export function describeCount(value: number): string {
  return value.toLocaleString("en-US");
}
