"use client";

import type { SamplingOptions } from "../sampling";
import { computeDiagnosticProbabilities } from "../sampling";
import { displayToken, percent } from "../format";
import styles from "../explainer.module.css";

interface ProbabilityInspectorProps {
  logits: number[];
  sampling: SamplingOptions;
  eosTokenId: number | undefined;
  selectedTokenId: number | null;
  decode: (id: number) => string;
}

export function ProbabilityInspector({
  logits,
  sampling,
  eosTokenId,
  selectedTokenId,
  decode,
}: ProbabilityInspectorProps) {
  if (!logits.length) return null;
  const report = computeDiagnosticProbabilities(logits, sampling, eosTokenId, decode, 10);
  const eosAlreadyListed = report.eosRow ? report.rows.some((r) => r.id === report.eosRow?.id) : true;

  return (
    <section className={styles.inspectorPanel} aria-label="Token Probability Inspector">
      <div className={styles.inspectorHeader}>
        <h3>Token Probability Inspector</h3>
        <div className={styles.inspectorMeta}>
          <span>T = {sampling.temperature.toFixed(2)}</span>
          <span>Top-K = {sampling.topK ?? "off"}</span>
          <span>Top-P = {sampling.topP !== null ? sampling.topP.toFixed(2) : "off"}</span>
          {eosTokenId !== undefined ? <span>EOS ID = {eosTokenId}</span> : null}
          <span>Raw Σp = {report.fullRawSum.toFixed(4)}</span>
          <span>Post Σp = {report.postSum.toFixed(4)}</span>
        </div>
      </div>
      <div className={styles.inspectorTableWrap}>
        <table className={styles.inspectorTable}>
          <thead>
            <tr>
              <th>Token</th>
              <th>ID</th>
              <th>Raw Logit</th>
              <th>Raw Probability</th>
              <th>Post-sampling Probability</th>
            </tr>
          </thead>
          <tbody>
            {report.rows.map((row) => (
              <tr key={row.id} className={row.id === selectedTokenId ? styles.inspectorSelected : undefined}>
                <td>
                  <code>{displayToken(row.token)}</code>
                  {row.isEos ? <span className={styles.inspectorTag}>EOS</span> : null}
                  {row.id === selectedTokenId ? <span className={styles.inspectorTag}>Selected</span> : null}
                </td>
                <td>{row.id}</td>
                <td>{row.logit.toFixed(3)}</td>
                <td>{percent(row.rawProbability)}</td>
                <td>{percent(row.postProbability)}</td>
              </tr>
            ))}
            {!eosAlreadyListed && report.eosRow ? (
              <tr key={"eos-" + report.eosRow.id} className={styles.inspectorEosRow}>
                <td>
                  <code>{displayToken(report.eosRow.token)}</code>
                  <span className={styles.inspectorTag}>EOS</span>
                </td>
                <td>{report.eosRow.id}</td>
                <td>{report.eosRow.logit.toFixed(3)}</td>
                <td>{percent(report.eosRow.rawProbability)}</td>
                <td>{percent(report.eosRow.postProbability)}</td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>
    </section>
  );
}
