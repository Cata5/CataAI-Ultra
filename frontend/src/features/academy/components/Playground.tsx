import { useEffect, useMemo, useState } from "react";
import { ArrowRight, Check, FlaskConical, Info, RotateCcw, Save, ShieldCheck, TriangleAlert } from "lucide-react";
import { api } from "@/services/api";
import styles from "../academy.module.css";
import {
  formatExact,
  formatMB,
  formatParamCount,
  normalizeArchitecture,
  playgroundBaseConfig,
  validatePlaygroundConfig,
  type AcademyConfig,
  type NormalizedArchitecture,
  type PlaygroundIssue,
} from "../architecture";
import type { ExplanationLevel } from "../content";
import type { AcademyTab } from "../types";
import { Badge, ParamBar, SectionHeader, Spinner } from "./shared";

interface PlaygroundProps {
  arch: NormalizedArchitecture;
  existingIds: string[];
  level: ExplanationLevel;
  onSaved: (id: string) => void;
  onNavigate: (tab: AcademyTab) => void;
}

function makeId(name: string, existing: string[]): string {
  const base = `${name.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "") || "network"}_academy`;
  if (!existing.includes(base)) return base;
  let index = 2;
  while (existing.includes(`${base}_${index}`)) index += 1;
  return `${base}_${index}`;
}

function numeric(value: string): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : 0;
}

export function Playground({ arch, existingIds, level, onSaved, onNavigate }: PlaygroundProps) {
  const [draft, setDraft] = useState<AcademyConfig>(() => playgroundBaseConfig(arch));
  const [name, setName] = useState(`${arch.name} — Academy draft`);
  const [id, setId] = useState(() => makeId(arch.name, existingIds));
  const [description, setDescription] = useState(`Derived from ${arch.name} in Academy. Shapes recalculated before saving.`);
  const [backend, setBackend] = useState<{ loading: boolean; valid: boolean | null; issues: string[]; warnings: string[]; error: string | null }>({ loading: false, valid: null, issues: [], warnings: [], error: null });
  const [saving, setSaving] = useState(false);
  const [savedId, setSavedId] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);

  const localIssues = useMemo<PlaygroundIssue[]>(() => validatePlaygroundConfig(draft), [draft]);
  const estimate = useMemo(() => normalizeArchitecture({ ...draft, total_parameters: undefined, total_params: undefined }, { isCustom: true }), [draft]);
  const dirty = JSON.stringify(playgroundBaseConfig(arch)) !== JSON.stringify(draft);
  const idTaken = existingIds.includes(id.trim()) && id.trim() !== savedId;
  const errors = localIssues.filter((issue) => issue.level === "error");
  const warnings = localIssues.filter((issue) => issue.level === "warning");

  useEffect(() => {
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      setBackend((current) => ({ ...current, loading: true, error: null }));
      try {
        const result = await api.validateNetwork({ ...draft, id: id.trim() || draft.id, name });
        if (cancelled) return;
        setBackend({ loading: false, valid: Boolean(result?.valid), issues: Array.isArray(result?.issues) ? result.issues.map(String) : [], warnings: Array.isArray(result?.warnings) ? result.warnings.map(String) : [], error: null });
      } catch (error) {
        if (cancelled) return;
        setBackend({ loading: false, valid: null, issues: [], warnings: [], error: error instanceof Error ? error.message : "Backend validation unavailable." });
      }
    }, 500);
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [draft, id, name]);

  const update = (field: keyof AcademyConfig, value: string | number | boolean) => {
    setDraft((current) => {
      const next = { ...current, [field]: value };
      if ((field === "d_model" || field === "n_q") && Number(value) > 0) {
        const dModel = field === "d_model" ? Number(value) : Number(next.d_model || 0);
        const nQ = field === "n_q" ? Number(value) : Number(next.n_q || 0);
        if (nQ > 0 && dModel % nQ === 0) next.d_h = dModel / nQ;
      }
      return next;
    });
    setSavedId(null);
  };
  const updateText = (field: "activation" | "norm_type" | "pos_encoding", value: string) => update(field, value);

  const family = String(draft.architecture_family || estimate.family);
  const isTransformer = !["mlp", "cnn"].includes(family);
  const canSave = errors.length === 0 && !idTaken && !savedId && id.trim().length > 0 && name.trim().length > 0 && !saving;
  const deltaParams = estimate.knownParams - arch.knownParams;

  const save = async () => {
    if (!canSave) return;
    setSaving(true);
    setSaveError(null);
    try {
      const payload: AcademyConfig = {
        ...draft,
        id: id.trim(),
        name: name.trim(),
        description: description.trim() || `Derived from ${arch.name}.` ,
        architecture_family: family,
        architecture_type: family,
        task_type: String(draft.task_type || (arch.family === "encoder_only" ? "sequence_classification" : arch.family === "mlp" || arch.family === "cnn" ? "classification" : "causal_lm")),
        total_parameters: estimate.knownParams,
        total_params: estimate.knownParams,
        trainable_parameters: estimate.knownParams,
        trainable_params: estimate.knownParams,
      };
      const result = await api.saveNetwork(payload);
      const confirmedId = String(result?.id || id.trim());
      setSavedId(confirmedId);
      onSaved(confirmedId);
    } catch (error) {
      setSaveError(error instanceof Error ? error.message : "The registry rejected this architecture.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className={styles.playground}>
      <SectionHeader kicker="custom lab" title="Change the architecture without touching the original" description="Everything below is a local draft. Parameters, head shape, cache and training memory recalculate as you type; only Save as new writes a registry entry." aside={<Badge tone={dirty ? "amber" : "neutral"} dot>{dirty ? "unsaved draft" : "draft matches base"}</Badge>} />

      <div className={styles.playgroundGrid}>
        <section className={styles.formPanel}>
          <div className={styles.panelHeader}><div><div className={styles.kicker}>draft config</div><h3 className={styles.panelTitle}>{arch.name}</h3></div><FlaskConical size={16} className={styles.panelIcon} /></div>
          <div className={styles.formSection}>
            <div className={styles.inputLabel}>Identity</div>
            <div className={styles.formGrid}>
              <label className={styles.field}><span className={styles.inputLabel}>New name</span><input className={styles.input} value={name} onChange={(event) => { setName(event.target.value); setSavedId(null); }} /></label>
              <label className={styles.field}><span className={styles.inputLabel}>New registry id</span><input className={styles.input} value={id} onChange={(event) => { setId(event.target.value.replace(/\s+/g, "_")); setSavedId(null); }} spellCheck={false} />{idTaken && <span className={styles.fieldError}>An architecture with this id already exists.</span>}</label>
            </div>
            <label className={styles.field}><span className={styles.inputLabel}>Description</span><textarea className={styles.textarea} value={description} onChange={(event) => setDescription(event.target.value)} rows={2} /></label>
            <div className={styles.formNote}>The family stays <strong>{estimate.familyLabel}</strong>. Academy changes dimensions, not the implementation contract of the saved model. {level === "beginner" ? "A wider model stores more numbers per token; a deeper model repeats the same block more times." : "Width changes every projection matrix; depth multiplies block parameters. Head count alone changes topology, not arithmetic cost."}</div>
          </div>

          <div className={styles.formSection}>
            <div className={styles.inputLabel}>Shape</div>
            <div className={styles.formGrid}>
              <label className={styles.field}><span className={styles.inputLabel}>d_model</span><input className={styles.input} type="number" min={16} step={8} value={Number(draft.d_model ?? 0)} onChange={(event) => update("d_model", numeric(event.target.value))} /><span className={styles.fieldHint}>residual width</span></label>
              <label className={styles.field}><span className={styles.inputLabel}>n_layers</span><input className={styles.input} type="number" min={1} max={128} value={Number(draft.n_layers ?? 0)} onChange={(event) => update("n_layers", numeric(event.target.value))} /><span className={styles.fieldHint}>repeated blocks</span></label>
              <label className={styles.field}><span className={styles.inputLabel}>d_ff</span><input className={styles.input} type="number" min={16} step={16} value={Number(draft.d_ff ?? 0)} onChange={(event) => update("d_ff", numeric(event.target.value))} /><span className={styles.fieldHint}>MLP intermediate</span></label>
              <label className={styles.field}><span className={styles.inputLabel}>max_seq_len</span><input className={styles.input} type="number" min={1} value={Number(draft.max_seq_len ?? 0)} onChange={(event) => update("max_seq_len", numeric(event.target.value))} /><span className={styles.fieldHint}>context ceiling</span></label>
              <label className={styles.field}><span className={styles.inputLabel}>vocab_size</span><input className={styles.input} type="number" min={1} value={Number(draft.vocab_size ?? 0)} onChange={(event) => update("vocab_size", numeric(event.target.value))} /><span className={styles.fieldHint}>embedding rows</span></label>
              <label className={styles.field}><span className={styles.inputLabel}>activation</span><select className={styles.select} value={String(draft.activation || "gelu")} onChange={(event) => updateText("activation", event.target.value)}><option value="gelu">GELU</option><option value="silu">SiLU</option><option value="relu">ReLU</option><option value="swiglu">SwiGLU</option></select></label>
            </div>
          </div>

          {isTransformer && (
            <div className={styles.formSection}>
              <div className={styles.inputLabel}>Attention geometry</div>
              <div className={styles.formGrid}>
                <label className={styles.field}><span className={styles.inputLabel}>n_q</span><input className={styles.input} type="number" min={1} max={128} value={Number(draft.n_q ?? 0)} onChange={(event) => update("n_q", numeric(event.target.value))} /></label>
                <label className={styles.field}><span className={styles.inputLabel}>n_kv</span><input className={styles.input} type="number" min={1} max={128} value={Number(draft.n_kv ?? 0)} onChange={(event) => update("n_kv", numeric(event.target.value))} /><span className={styles.fieldHint}>must divide n_q</span></label>
                <label className={styles.field}><span className={styles.inputLabel}>head dim</span><input className={styles.input} value={Number(draft.d_h ?? 0)} readOnly aria-readonly="true" /><span className={styles.fieldHint}>auto from d_model / n_q</span></label>
                <label className={styles.field}><span className={styles.inputLabel}>position</span><select className={styles.select} value={String(draft.pos_encoding || "learned")} onChange={(event) => updateText("pos_encoding", event.target.value)}><option value="rope">RoPE</option><option value="learned">Learned</option><option value="sinusoidal">Sinusoidal</option></select></label>
                <label className={styles.field}><span className={styles.inputLabel}>normalization</span><select className={styles.select} value={String(draft.norm_type || "layernorm")} onChange={(event) => updateText("norm_type", event.target.value)}><option value="layernorm">LayerNorm</option><option value="rmsnorm">RMSNorm</option></select></label>
                <div className={styles.field}><span className={styles.inputLabel}>switches</span><label className={styles.checkRow}><input type="checkbox" checked={Boolean(draft.tie_word_embeddings)} onChange={(event) => update("tie_word_embeddings", event.target.checked)} /> tied embeddings</label><label className={styles.checkRow}><input type="checkbox" checked={Boolean(draft.pre_norm)} onChange={(event) => update("pre_norm", event.target.checked)} /> pre-norm</label><label className={styles.checkRow}><input type="checkbox" checked={Boolean(draft.use_local_conv)} onChange={(event) => update("use_local_conv", event.target.checked)} /> local conv</label></div>
              </div>
            </div>
          )}

          <div className={styles.formActions}>
            <button type="button" className={styles.ghostButton} onClick={() => { setDraft(playgroundBaseConfig(arch)); setName(`${arch.name} — Academy draft`); setId(makeId(arch.name, existingIds)); setDescription(`Derived from ${arch.name} in Academy. Shapes recalculated before saving.`); setSavedId(null); setSaveError(null); }}><RotateCcw size={13} /> Reset draft</button>
            <span className={styles.formDirty}>{dirty ? "draft differs from saved base" : "no changes yet"}</span>
          </div>
        </section>

        <aside className={styles.previewColumn}>
          <div className={styles.previewSticky}>
            <section className={styles.previewPanel}>
              <div className={styles.panelHeader}><div><div className={styles.kicker}>live estimate</div><h3 className={styles.panelTitle}>What this draft costs</h3></div><Badge tone="cyan">{estimate.familyLabel}</Badge></div>
              <div className={styles.metricHero}>
                <div className={styles.metricHeroLabel}>parameters</div>
                <div className={styles.metricHeroValue}>{formatParamCount(estimate.knownParams)}</div>
                <div className={styles.metricHeroDelta}>{deltaParams === 0 ? "unchanged" : `${deltaParams > 0 ? "+" : ""}${formatParamCount(deltaParams)} vs saved base`}</div>
              </div>
              <ParamBar breakdown={estimate.breakdown} compact />
              <div className={styles.metricGrid}>
                <div><span>layers × width</span><strong>{estimate.nLayers} × {estimate.dModel}</strong></div>
                <div><span>head dim</span><strong>{isTransformer ? estimate.dH : "—"}</strong></div>
                <div><span>Q : KV</span><strong>{isTransformer ? `${estimate.nQ} : ${estimate.nKv}` : "—"}</strong></div>
                <div><span>components</span><strong>{estimate.components.length}</strong></div>
                <div><span>KV cache @ 4K</span><strong>{formatMB(estimate.memory.kvCacheMB(4096))}</strong></div>
                <div><span>training memory</span><strong>{formatMB(estimate.memory.trainingMB)}</strong></div>
              </div>
              <div className={styles.previewNote}>{formatExact(estimate.knownParams)} exact · {formatMB(estimate.memory.weightsMB)} bf16 weights. Estimates use the same formulas as the registry estimator; they are not a benchmark.</div>
            </section>

            <section className={styles.validationPanel}>
              <div className={styles.validationHead}><div><div className={styles.kicker}>checks</div><h3 className={styles.panelTitle}>Validation</h3></div>{backend.loading ? <Spinner label="Validating" /> : backend.valid === null ? <Badge tone="neutral">local</Badge> : backend.valid ? <Badge tone="green">backend valid</Badge> : <Badge tone="pink">needs work</Badge>}</div>
              {errors.length === 0 && warnings.length === 0 && backend.issues.length === 0 && backend.warnings.length === 0 && !backend.error && <div className={styles.validationOk}><ShieldCheck size={14} /> Local shape checks pass.</div>}
              {errors.map((issue) => <div key={issue.message} className={styles.validationError}><TriangleAlert size={13} /><span>{issue.message}</span></div>)}
              {warnings.map((issue) => <div key={issue.message} className={styles.validationWarning}><Info size={13} /><span>{issue.message}</span></div>)}
              {backend.issues.map((issue) => <div key={issue} className={styles.validationError}><TriangleAlert size={13} /><span>{issue}</span></div>)}
              {backend.warnings.map((issue) => <div key={issue} className={styles.validationWarning}><Info size={13} /><span>{issue}</span></div>)}
              {backend.error && <div className={styles.validationWarning}><Info size={13} /><span>Backend validation unavailable: {backend.error}. Local checks still apply.</span></div>}
              {idTaken && <div className={styles.validationError}><TriangleAlert size={13} /><span>Choose a new id; Academy never overwrites a saved architecture.</span></div>}
            </section>

            <section className={styles.savePanel}>
              <div className={styles.inputLabel}>This never edits {arch.name}</div>
              <button type="button" className={styles.primaryButton} disabled={!canSave} onClick={() => void save()}>{saving ? <Spinner label="Saving" /> : <Save size={14} />}{saving ? "Saving new architecture…" : "Save as new architecture"}</button>
              <div className={styles.saveHint}>Writes <code>{id || "new id"}</code> to the registry with the shape above. The base config stays untouched.</div>
              {saveError && <div className={styles.validationError}><TriangleAlert size={13} /><span>{saveError}</span></div>}
              {savedId && <div className={styles.successBox}><Check size={14} /><div><strong>Saved as {savedId}</strong><span>The new architecture is in the registry and will appear in the library.</span><button type="button" className={styles.inlineLink} onClick={() => onNavigate("home")}>Open Overview <ArrowRight size={12} /></button></div></div>}
            </section>
          </div>
        </aside>
      </div>
    </div>
  );
}
