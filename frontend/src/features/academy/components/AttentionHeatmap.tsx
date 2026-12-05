import styles from "../academy.module.css";
import type { AttentionResult } from "../attentionMath";

interface AttentionHeatmapProps {
  result: AttentionResult;
  selected: { row: number; col: number };
  onSelect: (cell: { row: number; col: number }) => void;
  compact?: boolean;
}

function shortToken(value: string): string {
  const clean = value.replace(/\n/g, " ");
  return clean.length > 9 ? `${clean.slice(0, 8)}…` : clean;
}

export function AttentionHeatmap({ result, selected, onSelect, compact = false }: AttentionHeatmapProps) {
  return (
    <div className={styles.heatmapScroll}>
      <table className={`${styles.heatmap} ${compact ? styles.heatmapCompact : ""}`} aria-label="Attention weight matrix. Rows are query tokens, columns are key tokens.">
        <thead>
          <tr>
            <th className={styles.heatCorner} scope="col"><span>query ↓ / key →</span></th>
            {result.tokens.map((token, column) => <th key={`${token.text}-${column}`} scope="col" className={styles.heatColLabel} title={token.text}>{shortToken(token.text)}</th>)}
          </tr>
        </thead>
        <tbody>
          {result.weights.map((row, rowIndex) => (
            <tr key={`row-${rowIndex}`}>
              <th scope="row" className={styles.heatRowLabel} title={result.tokens[rowIndex].text}>{shortToken(result.tokens[rowIndex].text)}</th>
              {row.map((weight, columnIndex) => {
                const masked = !Number.isFinite(result.scores[rowIndex][columnIndex]);
                const active = selected.row === rowIndex && selected.col === columnIndex;
                return (
                  <td key={`cell-${rowIndex}-${columnIndex}`}>
                    <button
                      type="button"
                      className={`${styles.heatCell} ${masked ? styles.heatCellMasked : ""} ${active ? styles.heatCellSelected : ""}`}
                      style={masked ? undefined : { backgroundColor: `color-mix(in srgb, var(--ac-cyan) ${Math.round(4 + weight * 78)}%, transparent)` }}
                      onClick={() => onSelect({ row: rowIndex, col: columnIndex })}
                      aria-label={`${result.tokens[rowIndex].text} attends to ${result.tokens[columnIndex].text}: ${masked ? "masked" : weight.toFixed(3)}`}
                      aria-pressed={active}
                    >
                      {masked ? "×" : weight >= 0.16 ? weight.toFixed(2) : ""}
                    </button>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
