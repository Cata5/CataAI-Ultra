/**
 * Semantic flow color system, ported from Transformer Explainer
 * (github.com/poloclub/transformer-explainer, src/constants/gradient.ts, MIT).
 *
 * Colors are named by *meaning* (what information is moving), not by their
 * endpoints, because the flow animation animates a gradient stop's offset across
 * these ribbons to make a packet appear to travel along the wire.
 *
 * The reference used Tailwind's blue/red/green/purple ramps. NeuralFoundry does
 * not ship those ramps, so the values below are the reference ramps expressed on
 * NeuralFoundry's surface, keeping the Q=blue / K=red / V=green / output=purple
 * assignment the brief requires.
 */

export type GradientStop = { offset: number; color: string; opacity: number };
export type GradientSpec = Record<string, GradientStop[]>;

const grey = { 200: "#d4d4d4", 300: "#b4b4b4", 400: "#8f8f8f", 500: "#737373" };
const blue = { 200: "#a8c7fa", 300: "#8ab4f8", 400: "#6d9eeb", 600: "#3a72c4" };
const red = { 200: "#f5a8a8", 300: "#ef8a8a", 400: "#e06c6c", 600: "#b8433f" };
const green = { 200: "#a4dbb8", 300: "#86cfa2", 400: "#5fb382", 600: "#2f8a58" };
const purple = { 100: "#e7dcf5", 200: "#cdb8ec", 300: "#b595e0", 400: "#9a72d2", 600: "#7448b8" };
const indigo = { 200: "#b7bcf0", 300: "#9aa2ea", 400: "#7c86df", 600: "#5560c4" };

function stops(...entries: Array<[number, string, number?]>): GradientStop[] {
  return entries.map(([offset, color, opacity = 1]) => ({ offset, color, opacity }));
}

/**
 * Every gradient the flow animation knows about. The keys are the contract
 * between the layout (paths.ts) and the animation (useAcademyFlowAnimation).
 */
export const GRADIENTS: GradientSpec = {
  // Residual stream entering / leaving the block
  "gray-blue": stops([0, grey[300]], [100, blue[400]]),
  "transparent-blue": stops([0, blue[400], 0.5], [100, blue[400]]),
  "gray-white-blue": stops([0, grey[300]], [50, grey[200], 0.2], [60, grey[200], 0.2], [100, blue[400], 0.7]),

  // Query (blue), Key (red), Value (green)
  "blue-blue": stops([0, blue[300]], [100, blue[300]]),
  "blue-blue2": stops([0, blue[400]], [100, blue[400]]),
  "red-red": stops([0, red[300]], [100, red[300]]),
  "red-red2": stops([0, red[400]], [100, red[400]]),
  "green-green": stops([0, green[300]], [100, green[300]]),
  "green-green2": stops([0, green[400]], [100, green[400]]),

  // Scores and the attention output
  "red-purple": stops([90, red[300]], [100, purple[300]]),
  "blue-purple": stops([0, blue[300]], [100, purple[300]]),
  "green-purple": stops([0, green[400]], [100, purple[400]]),
  "purple-purple": stops([0, purple[400]], [100, purple[400]]),
  "transparent-purple": stops([0, purple[100], 0], [100, purple[200]]),
  "transparent-purple2": stops([0, purple[400], 0], [100, purple[200]]),

  // MLP up / down, and the block-repetition bounce
  "purple-indigo": stops([0, purple[400]], [100, indigo[400]]),
  "indigo-blue": stops([0, indigo[400]], [100, blue[400]]),
  "blue-white-blue": stops([0, blue[400]], [40, grey[200], 0.2], [60, grey[200], 0.2], [100, blue[400]]),

  // Final projection
  "blue-gray": stops([0, blue[400]], [50, grey[400]]),
};

export const GRADIENT_IDS = Object.keys(GRADIENTS);

/** Solid colours for vector bars, matching the same semantic assignment. */
export const VECTOR_COLORS = {
  residual: blue[300],
  query: blue[400],
  key: red[400],
  value: green[400],
  attention: purple[400],
  mlp: indigo[400],
  probability: purple[300],
} as const;

export type VectorColorKey = keyof typeof VECTOR_COLORS;
