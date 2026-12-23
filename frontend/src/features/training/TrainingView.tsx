"use client";

import React, { useState, useEffect, useMemo, useCallback, useRef } from "react";
import { useWebSocket } from "@/hooks/useWebSocket";
import { useSystemStatus } from "@/hooks/useSystemStatus";
import { useHardwareTelemetry } from "@/hooks/useHardwareTelemetry";
import { api } from "@/services/api";
import { ChartPanel } from "@/components/ui/ChartPanel";
import { StatusIndicator } from "@/components/ui/StatusIndicator";
import { ConfirmDialog } from "@/components/ui/ConfirmDialog";
import { SaveModelModal } from "@/components/ui/SaveModelModal";
import { SweepsPanel } from "@/features/training/SweepsPanel";
import { PipelinePanel } from "@/features/training/PipelinePanel";
import { appendStageToFifoQueue } from "@/features/training/fifoQueue";
import { NumberField } from "@/components/ui/NumberField";
import { useAgentContext } from "@/features/agent/AgentContext";
import { DatasetItem, NetworkConfig, CheckpointItem } from "@/types/api";
import {
  Play,
  Pause,
  Square,
  Bookmark,
  CheckCircle2,
  Sliders,
  Layers,
  GitBranch,
  ListPlus,
  Sparkles,
  RefreshCw,
  Clock,
  TrendingDown,
  Gauge,
  Activity,
  AlertTriangle,
  RotateCcw,
  Calculator,
  HardDrive,
  Terminal,
  FlaskConical,
} from "lucide-react";
import {
  cn,
  downsampleSeries,
  formatCompactNumber,
  formatNumber,
  formatDuration,
  formatStepLatency,
  formatParamCount,
} from "@/lib/utils";

export interface TrainingFormConfig {
  selectedNetwork: string;
  selectedDataset: string;
  selectedTask: string;
  optimizer: string;
  schedulerType: string;
  resumeCheckpoint: string;
  durationMode: "steps" | "epochs";
  targetEpochs: number;
  precision: string;
  peakLr: number;
  muonLr: number;
  minLr: number;
  microBatchSize: number;
  gradAccumSteps: number;
  seqLen: number;
  totalSteps: number;
  warmupSteps: number;
  stableSteps: number;
  warmupPct: number;
  stablePct: number;
  gradClip: number;
  chkInterval: number;
  valInterval: number;
  earlyStoppingEnabled: boolean;
  patience: number;
  minSteps: number;
  useLora: boolean;
  loraR: number;
  loraAlpha: number;
  deviceMode: string;
  clusterMasterAddr: string;
  clusterMasterPort: number;
  clusterWorldSize: number;
  clusterRank: number;
  useMultiGpu: boolean;
  selectedGpuIds: number[];
}

const STORAGE_KEY = "llm_maker_training_config_v4";

export interface TaskPreset {
  label: string;
  optimizer: string;
  schedulerType: string;
  peakLr: number;
  muonLr: number;
  minLr: number;
  warmupPct: number;
  stablePct: number;
}

export const TASK_PRESETS: Record<string, TaskPreset> = {
  causal_lm: {
    label: "Pre-training (Causal LM)",
    optimizer: "muon_adamw",
    schedulerType: "wsd",
    peakLr: 0.003,
    muonLr: 0.02,
    minLr: 0.0001,
    warmupPct: 3,
    stablePct: 82,
  },
  instruction_sft: {
    label: "Instruction SFT",
    optimizer: "muon_adamw",
    schedulerType: "wsd",
    peakLr: 0.0003,
    muonLr: 0.005,
    minLr: 0.00001,
    warmupPct: 5,
    stablePct: 45,
  },
  masked_lm: {
    label: "Masked LM",
    optimizer: "muon_adamw",
    schedulerType: "wsd",
    peakLr: 0.002,
    muonLr: 0.015,
    minLr: 0.0001,
    warmupPct: 5,
    stablePct: 75,
  },
  simpo: {
    label: "SimPO Alignment",
    optimizer: "adamw",
    schedulerType: "wsd",
    peakLr: 0.00005,
    muonLr: 0.001,
    minLr: 0.000005,
    warmupPct: 10,
    stablePct: 30,
  },
  orpo: {
    label: "ORPO Alignment",
    optimizer: "adamw",
    schedulerType: "wsd",
    peakLr: 0.00005,
    muonLr: 0.001,
    minLr: 0.000005,
    warmupPct: 10,
    stablePct: 30,
  },
  grpo: {
    label: "GRPO Reasoning",
    optimizer: "adamw",
    schedulerType: "wsd",
    peakLr: 0.00002,
    muonLr: 0.0005,
    minLr: 0.000001,
    warmupPct: 10,
    stablePct: 40,
  },
  dpo: {
    label: "DPO Alignment",
    optimizer: "adamw",
    schedulerType: "wsd",
    peakLr: 0.00002,
    muonLr: 0.0005,
    minLr: 0.000002,
    warmupPct: 10,
    stablePct: 20,
  },
  classification: {
    label: "Classification Head",
    optimizer: "adamw",
    schedulerType: "cosine",
    peakLr: 0.0001,
    muonLr: 0.002,
    minLr: 0.00001,
    warmupPct: 10,
    stablePct: 40,
  },
  regression: {
    label: "Regression Head",
    optimizer: "adamw",
    schedulerType: "cosine",
    peakLr: 0.0001,
    muonLr: 0.002,
    minLr: 0.00001,
    warmupPct: 10,
    stablePct: 40,
  },
};

const DEFAULT_TRAINING_CONFIG: TrainingFormConfig = {
  selectedNetwork: "general_causal_48m",
  // Start with an explicit choice: a stale saved id must not silently select a
  // dataset that no longer exists on disk.
  selectedDataset: "",
  selectedTask: "causal_lm",
  optimizer: "muon_adamw",
  schedulerType: "wsd",
  resumeCheckpoint: "",
  durationMode: "steps",
  targetEpochs: 3,
  precision: "bf16",
  peakLr: 0.003,
  muonLr: 0.02,
  minLr: 0.0001,
  microBatchSize: 4,
  gradAccumSteps: 8,
  seqLen: 256,
  totalSteps: 10000,
  warmupSteps: 300,
  stableSteps: 8200,
  warmupPct: 3,
  stablePct: 82,
  gradClip: 1.0,
  chkInterval: 500,
  valInterval: 250,
  earlyStoppingEnabled: false,
  patience: 20,
  minSteps: 500,
  useLora: false,
  loraR: 16,
  loraAlpha: 32,
  deviceMode: "auto",
  clusterMasterAddr: "127.0.0.1",
  clusterMasterPort: 29500,
  clusterWorldSize: 1,
  clusterRank: 0,
  useMultiGpu: false,
  selectedGpuIds: [0],
};

const getSavedConfig = (): TrainingFormConfig => {
  if (typeof window === "undefined") return DEFAULT_TRAINING_CONFIG;
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_TRAINING_CONFIG;
    const parsed = JSON.parse(raw);
    const merged = { ...DEFAULT_TRAINING_CONFIG, ...parsed };
    // Guard against corrupt/stale percentages from older versions
    if (typeof merged.warmupPct !== "number" || merged.warmupPct < 1 || merged.warmupPct > 40) {
      merged.warmupPct = 3;
    }
    if (typeof merged.stablePct !== "number" || merged.stablePct < 15 || merged.stablePct > 95) {
      merged.stablePct = 82;
    }
    // Always default to fresh training on page load (never restore stale checkpoint unintentionally)
    merged.resumeCheckpoint = "";
    return merged;
  } catch (e) {
    console.warn("Failed to load training form config from localStorage:", e);
    return DEFAULT_TRAINING_CONFIG;
  }
};

export const TrainingView: React.FC = () => {
  const {
    currentState,
    latestMetric,
    metricsHistory,
    loadRunHistory,
    latestValLoss,
    latestValStep,
    activeTrainingTime,
  } = useWebSocket();
  const { status, refresh: refreshStatus } = useSystemStatus(3000);
  const { telemetry } = useHardwareTelemetry(5000);
  const computeLabel = telemetry?.device_name || "Hardware Accelerator";

  // Available options from backend
  const [networks, setNetworks] = useState<NetworkConfig[]>([]);
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [checkpoints, setCheckpoints] = useState<CheckpointItem[]>([]);
  const [computeTopology, setComputeTopology] = useState<any>(null);
  const [schedulerCurve, setSchedulerCurve] = useState<{ steps: number[]; lrs: number[] }>({
    steps: [],
    lrs: [],
  });

  // Persistent Form State
  const [form, setForm] = useState<TrainingFormConfig>(DEFAULT_TRAINING_CONFIG);
  const { setPageContextSection } = useAgentContext();

  useEffect(() => {
    setPageContextSection("training_form", {
      selectedNetwork: form.selectedNetwork,
      selectedDataset: form.selectedDataset,
      selectedTask: form.selectedTask,
      peakLr: form.peakLr,
      microBatchSize: form.microBatchSize,
      gradAccumSteps: form.gradAccumSteps,
      seqLen: form.seqLen,
      totalSteps: form.totalSteps,
      precision: form.precision,
    });
    return () => setPageContextSection("training_form", undefined);
  }, [
    form.selectedNetwork,
    form.selectedDataset,
    form.selectedTask,
    form.peakLr,
    form.microBatchSize,
    form.gradAccumSteps,
    form.seqLen,
    form.totalSteps,
    form.precision,
    setPageContextSection,
  ]);

  useEffect(() => {
    const onDraftUpdate = (ev: Event) => {
      const detail = (ev as CustomEvent<Partial<TrainingFormConfig>>).detail;
      if (detail && typeof detail === "object") {
        if (detail.selectedNetwork) {
          api.listNetworks().then((nets) => {
            if (Array.isArray(nets)) setNetworks(nets);
          }).catch(() => {});
        }
        setForm((prev) => ({ ...prev, ...detail }));
      }
    };
    const onConfirmedStart = () => {
      startTrainingRef.current?.();
    };
    window.addEventListener("nf:training-draft-update", onDraftUpdate);
    window.addEventListener("nf:training-confirmed-start", onConfirmedStart);
    return () => {
      window.removeEventListener("nf:training-draft-update", onDraftUpdate);
      window.removeEventListener("nf:training-confirmed-start", onConfirmedStart);
    };
  }, []);
  // BF16/FP16 mixer kernels require an accelerator. The worker already falls
  // back to FP32 on CPU; show the precision it will actually use.
  const effectivePrecision = telemetry && telemetry.cuda_available === false ? "fp32" : form.precision;
  const [isTokenizingDataset, setIsTokenizingDataset] = useState<boolean>(false);

  // Dialogs & Notifications
  const [confirmStop, setConfirmStop] = useState(false);
  const [isSaveModalOpen, setIsSaveModalOpen] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [feedbackError, setFeedbackError] = useState(false);
  const autoResumeRequestedRef = useRef(false);
  const autoResumeStartedRef = useRef(false);
  const startTrainingRef = useRef<() => Promise<void>>(async () => {});

  // Load configuration from localStorage on mount and check URL params
  useEffect(() => {
    const saved = getSavedConfig();
    if (typeof window !== "undefined") {
      const params = new URLSearchParams(window.location.search);
      const netParam = params.get("network") || params.get("model");
      if (netParam) {
        saved.selectedNetwork = netParam;
      }
      const resumeParam = params.get("resume_checkpoint");
      if (resumeParam) {
        // RunsView links to /training?resume_checkpoint=<path>; previously the
        // query string was ignored and the form silently started from scratch.
        saved.resumeCheckpoint = resumeParam;
      }
      if (params.get("auto_resume") === "1" && resumeParam) {
        autoResumeRequestedRef.current = true;
      }
    }
    setForm(saved);
  }, []);

  const updateForm = useCallback(
    <K extends keyof TrainingFormConfig>(key: K, value: TrainingFormConfig[K]) => {
      setForm((prev) => {
        const next = { ...prev, [key]: value };
        if (typeof window !== "undefined") {
          try {
            localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
          } catch (e) {
            console.warn("Failed to persist training config:", e);
          }
        }
        return next;
      });
    },
    []
  );

  const handleResetDefaults = () => {
    if (window.confirm("Reset all training hyperparameters to defaults?")) {
      setForm(DEFAULT_TRAINING_CONFIG);
      if (typeof window !== "undefined") {
        try {
          localStorage.setItem(STORAGE_KEY, JSON.stringify(DEFAULT_TRAINING_CONFIG));
        } catch (e) {
          console.warn("Failed to clear config in localStorage:", e);
        }
      }
      setFeedback("Hyperparameters reset to defaults.");
      setTimeout(() => setFeedback(null), 4000);
    }
  };

  // The backend status poll is authoritative. A stale WebSocket buffer could
  // otherwise keep the page on RUNNING after a stopped/failed run went IDLE.
  const effectiveState = status?.state || currentState || "IDLE";
  const isRunning = effectiveState === "RUNNING";
  const isPaused = effectiveState === "PAUSED";
  const lastRun = status?.last_run;
  const terminalFailure =
    !isRunning && !isPaused && lastRun && (lastRun.status === "FAILED" || lastRun.status === "STOPPED")
      ? lastRun
      : null;

  // Fetch backend options on mount
  useEffect(() => {
    api.listNetworks().then(setNetworks).catch(console.error);
    api
      .listDatasets()
      .then((list) => {
        setDatasets(list);
        setForm((prev) => {
          if (!prev.selectedDataset) return prev;
          const selected = list.find((d) => d.id === prev.selectedDataset);
          // Drop persisted ids that are missing/unavailable instead of letting
          // the worker fail after the UI says the run started.
          if (selected?.available !== false) return prev;
          const next = { ...prev, selectedDataset: "" };
          try {
            localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
          } catch (e) {
            console.warn("Failed to persist training config:", e);
          }
          return next;
        });
      })
      .catch(console.error);
    api.listCheckpoints().then(setCheckpoints).catch(console.error);
    api
      .getComputeTopology()
      .then((topology) => {
        setComputeTopology(topology);
        const hasGpu = Array.isArray(topology?.devices) && topology.devices.length > 0;
        setForm((prev) => {
          if (hasGpu || (prev.deviceMode !== "cuda:0" && prev.deviceMode !== "multi_gpu")) return prev;
          return { ...prev, deviceMode: "auto", useMultiGpu: false };
        });
      })
      .catch(console.error);
  }, []);

  // Reload the full SQLite history whenever the active run or its state
  // changes. On a resume the run id is intentionally reused, so RUN_STARTED
  // trims stale points and this refresh restores the complete chart from 0.
  useEffect(() => {
    if (status?.run_id) {
      loadRunHistory(status.run_id);
    }
  }, [status?.run_id, currentState, loadRunHistory]);

  const currentDataset = useMemo(
    () => datasets.find((d) => d.id === form.selectedDataset),
    [datasets, form.selectedDataset]
  );

  const datasetTokens = currentDataset?.train_tokens || currentDataset?.total_tokens || 0;

  const effectiveBatchSize = form.microBatchSize * form.gradAccumSteps;
  const tokensPerStep = effectiveBatchSize * form.seqLen;

  const stepsPerEpoch = useMemo(() => {
    if (tokensPerStep <= 0 || datasetTokens <= 0) return 0;
    return Math.ceil(datasetTokens / tokensPerStep);
  }, [datasetTokens, tokensPerStep]);

  const estimatedEpochSteps = stepsPerEpoch > 0 ? stepsPerEpoch * form.targetEpochs : 0;
  const plannedSteps = form.durationMode === "epochs" && estimatedEpochSteps > 0 ? estimatedEpochSteps : form.totalSteps;

  // Percentage-based warmup & stable calculation
  const calcWarmupSteps = useMemo(() => {
    return Math.max(1, Math.round((plannedSteps * (form.warmupPct || 3)) / 100));
  }, [plannedSteps, form.warmupPct]);

  const calcStableSteps = useMemo(() => {
    return Math.max(1, Math.round((plannedSteps * (form.stablePct || 82)) / 100));
  }, [plannedSteps, form.stablePct]);

  const calcDecaySteps = useMemo(() => {
    return Math.max(0, plannedSteps - calcWarmupSteps - calcStableSteps);
  }, [plannedSteps, calcWarmupSteps, calcStableSteps]);

  const decayPct = Math.max(0, 100 - (form.warmupPct || 3) - (form.stablePct || 82));

  const handleSelectTask = useCallback(
    (newTask: string) => {
      const preset = TASK_PRESETS[newTask];
      setForm((prev) => {
        const next: TrainingFormConfig = {
          ...prev,
          selectedTask: newTask,
          ...(preset
            ? {
                optimizer: preset.optimizer,
                schedulerType: preset.schedulerType,
                peakLr: preset.peakLr,
                muonLr: preset.muonLr,
                minLr: preset.minLr,
                warmupPct: preset.warmupPct,
                stablePct: preset.stablePct,
              }
            : {}),
        };
        if (typeof window !== "undefined") {
          try {
            localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
          } catch (e) {
            console.warn("Failed to persist training config:", e);
          }
        }
        return next;
      });

      if (preset) {
        setFeedback(
          `Applied ${preset.label} preset: Peak LR ${preset.peakLr}, Muon LR ${preset.muonLr}, Warmup ${preset.warmupPct}%, Stable ${preset.stablePct}%`
        );
        setTimeout(() => setFeedback(null), 4000);
      }
    },
    []
  );

  useEffect(() => {
    let active = true;
    api
      .getSchedulerCurve({
        schedule_type: form.schedulerType,
        total_steps: plannedSteps,
        peak_lr: form.peakLr,
        min_lr: form.minLr,
        warmup_steps: calcWarmupSteps,
        stable_steps: calcStableSteps,
        decay_style: "cosine",
      })
      .then((res) => {
        if (!active || !res) return;
        let points: Array<{ step: number; lr: number }> = [];
        if (Array.isArray(res)) {
          points = res;
        } else if (Array.isArray((res as any).curve)) {
          points = (res as any).curve;
        }
        if (points.length > 0) {
          setSchedulerCurve({
            steps: points.map((r: any) => r.step),
            lrs: points.map((r: any) => r.lr),
          });
        }
      })
      .catch(console.error);
    return () => {
      active = false;
    };
  }, [form.schedulerType, plannedSteps, form.peakLr, form.minLr, calcWarmupSteps, calcStableSteps]);

  const handleStartTraining = async () => {
    const selectedDataset = datasets.find((d) => d.id === form.selectedDataset);
    if (!form.selectedDataset || !selectedDataset) {
      setFeedbackError(true);
      setFeedback("Select a dataset before starting training.");
      setTimeout(() => setFeedback(null), 5000);
      return;
    }
    if (selectedDataset.available === false) {
      setFeedbackError(true);
      setFeedback(
        selectedDataset.missing_reason ||
          "The selected dataset is missing from disk. Upload it again or choose another dataset."
      );
      setTimeout(() => setFeedback(null), 6000);
      return;
    }
    setIsSubmitting(true);
    try {
      let currentWsId = "default";
      try {
        const activeWs = await api.getActiveWorkspace();
        if (activeWs?.id) currentWsId = activeWs.id;
      } catch (e) {}

      const payload: any = {
        workspace_id: currentWsId,
        network_id: form.selectedNetwork,
        dataset_id: form.selectedDataset,
        dataset_source: form.selectedDataset,
        task: form.selectedTask,
        optimizer: form.optimizer,
        scheduler: form.schedulerType,
        duration_mode: form.durationMode,
        target_epochs: form.targetEpochs,
        micro_batch_size: form.microBatchSize,
        grad_accum_steps: form.gradAccumSteps,
        seq_len: form.seqLen,
        learning_rate: form.peakLr,
        peak_lr: form.peakLr,
        muon_lr: form.muonLr,
        min_lr: form.minLr,
        warmup_steps: calcWarmupSteps,
        stable_steps: calcStableSteps,
        warmup_steps_pct: form.warmupPct,
        stable_steps_pct: form.stablePct,
        precision: effectivePrecision,
        grad_clip: form.gradClip,
        checkpoint_interval: form.chkInterval,
        val_interval: form.valInterval,
        early_stopping: form.earlyStoppingEnabled,
        patience: form.patience,
        min_steps: form.minSteps,
        device: form.deviceMode,
        use_multi_gpu: form.deviceMode === "multi_gpu" || form.useMultiGpu,
        device_ids: form.selectedGpuIds,
        is_cluster: form.deviceMode === "cluster",
        master_addr: form.clusterMasterAddr,
        master_port: form.clusterMasterPort,
        world_size: form.deviceMode === "cluster" ? form.clusterWorldSize : 1,
        rank: form.deviceMode === "cluster" ? form.clusterRank : 0,
      };

      if (form.durationMode === "epochs") {
        payload.total_steps = plannedSteps;
      } else {
        payload.total_steps = form.totalSteps;
      }

      payload.start_fresh = !form.resumeCheckpoint;
      payload.resume_checkpoint = form.resumeCheckpoint || null;

      if (form.useLora) {
        payload.use_lora = true;
        payload.lora_r = form.loraR;
        payload.lora_alpha = form.loraAlpha;
      }

      if (form.useMultiGpu) {
        payload.use_multi_gpu = true;
        payload.device_ids = form.selectedGpuIds;
      }

      await api.startRun(payload);
      setFeedbackError(false);
      setFeedback("Training run accepted. Waiting for the worker to report its first step.");
      await refreshStatus();
      setTimeout(() => setFeedback(null), 5000);
    } catch (e: any) {
      setFeedbackError(true);
      setFeedback(`Start failed: ${e.message}`);
      setTimeout(() => setFeedback(null), 7000);
    } finally {
      setIsSubmitting(false);
    }
  };

  const [queueRefreshTick, setQueueRefreshTick] = useState(0);

  const handleAddToQueue = async () => {
    const selectedDataset = datasets.find((d) => d.id === form.selectedDataset);
    if (!form.selectedDataset || !selectedDataset) {
      setFeedbackError(true);
      setFeedback("Select a dataset before adding a stage to the queue.");
      setTimeout(() => setFeedback(null), 5000);
      return;
    }
    if (selectedDataset.available === false) {
      setFeedbackError(true);
      setFeedback(
        selectedDataset.missing_reason ||
          "The selected dataset is missing from disk. Upload it again or choose another dataset."
      );
      setTimeout(() => setFeedback(null), 6000);
      return;
    }
    setIsSubmitting(true);
    try {
      let currentWsId = "default";
      try {
        const activeWs = await api.getActiveWorkspace();
        if (activeWs?.id) currentWsId = activeWs.id;
      } catch (e) {}

      const plannedTotalSteps = form.durationMode === "epochs" ? plannedSteps : form.totalSteps;
      const runPayload: any = {
        workspace_id: currentWsId,
        network_id: form.selectedNetwork,
        dataset_id: form.selectedDataset,
        dataset_source: form.selectedDataset,
        task: form.selectedTask,
        optimizer: form.optimizer,
        scheduler: form.schedulerType,
        duration_mode: form.durationMode,
        target_epochs: form.targetEpochs,
        micro_batch_size: form.microBatchSize,
        grad_accum_steps: form.gradAccumSteps,
        seq_len: form.seqLen,
        learning_rate: form.peakLr,
        peak_lr: form.peakLr,
        muon_lr: form.muonLr,
        min_lr: form.minLr,
        warmup_steps: calcWarmupSteps,
        stable_steps: calcStableSteps,
        warmup_steps_pct: form.warmupPct,
        stable_steps_pct: form.stablePct,
        precision: effectivePrecision,
        grad_clip: form.gradClip,
        checkpoint_interval: form.chkInterval,
        val_interval: form.valInterval,
        early_stopping: form.earlyStoppingEnabled,
        patience: form.patience,
        min_steps: form.minSteps,
        device: form.deviceMode,
        use_multi_gpu: form.deviceMode === "multi_gpu" || form.useMultiGpu,
        device_ids: form.selectedGpuIds,
        is_cluster: form.deviceMode === "cluster",
        master_addr: form.clusterMasterAddr,
        master_port: form.clusterMasterPort,
        world_size: form.deviceMode === "cluster" ? form.clusterWorldSize : 1,
        rank: form.deviceMode === "cluster" ? form.clusterRank : 0,
        total_steps: plannedTotalSteps,
        start_fresh: !form.resumeCheckpoint,
        resume_checkpoint: form.resumeCheckpoint || null,
      };
      if (form.useLora) {
        runPayload.use_lora = true;
        runPayload.lora_r = form.loraR;
        runPayload.lora_alpha = form.loraAlpha;
      }
      if (form.useMultiGpu) {
        runPayload.use_multi_gpu = true;
        runPayload.device_ids = form.selectedGpuIds;
      }

      const netObj = networks.find((n) => n.id === form.selectedNetwork);
      const taskLabel = TASK_PRESETS[form.selectedTask]?.label || form.selectedTask;
      const updatedQueue = await appendStageToFifoQueue({
        phase_type: form.selectedTask,
        enabled: true,
        dataset_source: form.selectedDataset,
        dataset_name: selectedDataset.name || form.selectedDataset,
        network_id: form.selectedNetwork,
        network_name: netObj?.name || form.selectedNetwork,
        task_family: form.selectedTask,
        target_steps: plannedTotalSteps,
        learning_rate: form.peakLr,
        micro_batch_size: form.microBatchSize,
        grad_accum_steps: form.gradAccumSteps,
        seq_len: form.seqLen,
        warmup_steps: calcWarmupSteps,
        eval_frequency: form.valInterval,
        checkpoint_frequency: form.chkInterval,
        run_payload: runPayload,
      });
      setQueueRefreshTick((t) => t + 1);
      setFeedbackError(false);
      setFeedback(
        `Added "${taskLabel}" as Stage #${updatedQueue.phases.length} in FIFO queue. Start it from Overview or the Queue panel below.`
      );
      setTimeout(() => setFeedback(null), 6000);
    } catch (e: any) {
      setFeedbackError(true);
      setFeedback(`Queue add failed: ${e.message}`);
      setTimeout(() => setFeedback(null), 7000);
    } finally {
      setIsSubmitting(false);
    }
  };

  // Keep a stable reference so the auto-resume effect always calls the latest
  // handler with the current form values without re-triggering every render.
  useEffect(() => {
    startTrainingRef.current = handleStartTraining;
  }, [handleStartTraining]);

  useEffect(() => {
    if (!autoResumeRequestedRef.current || autoResumeStartedRef.current) return;
    if (!status) return;

    const activeStates = ["RUNNING", "STARTING", "PAUSING", "PAUSED", "STOPPING"];
    if (activeStates.includes(status.state) || activeStates.includes(currentState)) {
      // Never silently replace a run that is already alive. Keep the manual
      // Start button available instead.
      autoResumeRequestedRef.current = false;
      if (typeof window !== "undefined") {
        const url = new URL(window.location.href);
        url.searchParams.delete("auto_resume");
        window.history.replaceState({}, "", `${url.pathname}${url.search}${url.hash}`);
      }
      return;
    }

    if (isSubmitting || isRunning || isPaused) return;
    if (!form.resumeCheckpoint || datasets.length === 0 || !form.selectedDataset) return;

    autoResumeRequestedRef.current = false;
    autoResumeStartedRef.current = true;
    // Drop the one-shot flag so refreshing the page cannot start a second run.
    if (typeof window !== "undefined") {
      const url = new URL(window.location.href);
      url.searchParams.delete("auto_resume");
      window.history.replaceState({}, "", `${url.pathname}${url.search}${url.hash}`);
    }
    void startTrainingRef.current();
  }, [
    status,
    currentState,
    isSubmitting,
    isRunning,
    isPaused,
    form.resumeCheckpoint,
    form.selectedDataset,
    datasets.length,
  ]);

  const handleTogglePause = async () => {
    try {
      if (isRunning) {
        await api.pauseRun();
        setFeedback("Training paused.");
      } else {
        await api.resumeRun();
        setFeedback("Training resumed.");
      }
      await refreshStatus();
      setTimeout(() => setFeedback(null), 3000);
    } catch (e: any) {
      alert(`Pause/Resume failed: ${e.message}`);
    }
  };

  const handleCheckpoint = async () => {
    try {
      await api.checkpointRun();
      setFeedback("Checkpoint requested.");
      await refreshStatus();
      setTimeout(() => setFeedback(null), 3000);
    } catch (e: any) {
      alert(`Checkpoint failed: ${e.message}`);
    }
  };

  const handleValidate = async () => {
    try {
      await api.validateRun();
      setFeedback("Validation sweep triggered.");
      await refreshStatus();
      setTimeout(() => setFeedback(null), 3000);
    } catch (e: any) {
      alert(`Validation failed: ${e.message}`);
    }
  };

  const handleStopRun = async () => {
    try {
      await api.stopRun();
      setConfirmStop(false);
      setFeedback("Training stopped.");
      await refreshStatus();
      setTimeout(() => setFeedback(null), 3000);
    } catch (e: any) {
      setFeedbackError(true);
      setFeedback(`Stop failed: ${e.message}`);
      setTimeout(() => setFeedback(null), 6000);
    }
  };

  const handleTokenizeSelectedDataset = async () => {
    if (!form.selectedDataset) return;
    setIsTokenizingDataset(true);
    setFeedback(`Tokenizing dataset ${form.selectedDataset}...`);
    try {
      const res = await api.tokenizeDataset(form.selectedDataset);
      setFeedback(`Pre-tokenized! ${res.token_count?.toLocaleString() || "All"} tokens ready.`);
      const updated = await api.listDatasets();
      setDatasets(updated);
      setTimeout(() => setFeedback(null), 4000);
    } catch (e: any) {
      alert(`Tokenization failed: ${e.message}`);
      setFeedback(null);
    } finally {
      setIsTokenizingDataset(false);
    }
  };

  const trainingChart = React.useMemo(() => {
    const source = downsampleSeries(metricsHistory, 600);
    return {
      chartSteps: source.map((m) => m.step),
      lossSeries: source.map((m) => (m.loss !== undefined ? m.loss : (m as any).train_loss ?? 0)),
      valLossSeries: source.map((m) =>
        m.val_loss !== null && m.val_loss !== undefined ? Number(m.val_loss) : null
      ),
      hasValLoss: metricsHistory.some((m) => m.val_loss !== null && m.val_loss !== undefined),
    };
  }, [metricsHistory]);
  const { chartSteps, lossSeries, valLossSeries, hasValLoss } = trainingChart;

  const currentStep = latestMetric?.step ?? status?.latest_metrics?.step ?? 0;
  const currentLoss = latestMetric?.loss ?? (latestMetric as any)?.train_loss ?? status?.latest_metrics?.loss ?? 0;
  const valLoss = latestMetric?.val_loss ?? null;
  const effectiveValLoss = valLoss !== null ? valLoss : latestValLoss ?? status?.latest_metrics?.val_loss ?? null;
  const effectiveValStep = latestMetric?.latest_val_step ?? latestValStep ?? null;

  const muonEffLr = latestMetric?.muon_lr ?? 0;
  const adamwEffLr = latestMetric?.adamw_lr ?? latestMetric?.learning_rate ?? 0;
  const schedPhase = (latestMetric as any)?.sched_phase || "stable";
  const schedFactor = (latestMetric as any)?.sched_factor ?? 1.0;
  const isHighLr = muonEffLr > 0.04 || adamwEffLr > 0.008;

  const activeDurationMode = latestMetric?.duration_mode || form.durationMode;
  const tokensSeen = latestMetric?.tokens_seen ?? (latestMetric as any)?.tokens ?? status?.latest_metrics?.tokens_seen ?? 0;
  const tokensPerEpoch = latestMetric?.tokens_per_epoch || datasetTokens || 0;
  // Historical DB rows do not carry the live epoch fields, so derive them from
  // the restored token position instead of snapping the UI back to epoch 1.
  const currentEpoch = latestMetric?.current_epoch ?? (tokensPerEpoch > 0 ? Math.floor(tokensSeen / tokensPerEpoch) + 1 : 1);
  const displayTargetEpochs = latestMetric?.target_epochs || form.targetEpochs;
  const tokensInEpoch = latestMetric?.tokens_in_epoch ?? (tokensPerEpoch > 0 ? tokensSeen % tokensPerEpoch : 0);
  const epochPercent = tokensPerEpoch > 0 ? Math.min(100, Math.round((tokensInEpoch / tokensPerEpoch) * 100)) : 0;
  const tokPerSec = latestMetric?.tokens_per_second ?? (latestMetric as any)?.tok_per_sec ?? status?.latest_metrics?.tokens_per_second ?? 0;
  const stepTimeMs = latestMetric?.step_time_ms ?? ((latestMetric as any)?.dt ? (latestMetric as any).dt * 1000 : 0);

  const scheduledInterval = latestMetric?.eval_interval || form.valInterval;
  const nextValStep = latestMetric?.next_val_step ?? (currentStep > 0 ? currentStep + (scheduledInterval - (currentStep % scheduledInterval)) : scheduledInterval);

  return (
    <div className="space-y-5 max-w-[1440px] mx-auto text-[13px]">
      {/* Top Header & Actions Controller Bar */}
      <div className="panel p-5 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <StatusIndicator state={effectiveState} size="md" />
          <div className="flex flex-col">
            <span className="text-xs font-semibold text-[#F2F2F2] flex items-center gap-1.5 uppercase">
              <span>Training Controller</span>
              {status?.run_id && <span className="text-[#A3A3A3] normal-case font-mono-num">({status.run_id})</span>}
            </span>
            <span className="text-[10px] text-[#737373] mt-0.5">
              Precision: {effectivePrecision.toUpperCase()}
            {telemetry?.cuda_available === false ? " (CPU fallback)" : ""} | Compute: {computeLabel}
            </span>
          </div>
        </div>

        {/* Action Buttons */}
        <div className="flex items-center gap-1.5">
          <a
            href="/logs"
            className="btn btn-secondary btn-sm flex items-center gap-1"
            title="Inspect real-time system & training logs"
          >
            <Terminal className="w-3 h-3 text-[#A3A3A3]" /> Logs
          </a>
          {!isRunning && !isPaused ? (
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setIsSaveModalOpen(true)}
                disabled={checkpoints.length === 0}
                className="btn btn-secondary btn-sm"
                title={
                  checkpoints.length === 0
                    ? "No training checkpoint exists yet. Run training or load a checkpoint first."
                    : "Save the best checkpoint as a local model package"
                }
              >
                <HardDrive className="w-3 h-3 text-[#A3A3A3]" /> Save Model
              </button>
              <button
                onClick={handleAddToQueue}
                disabled={
                  isSubmitting ||
                  datasets.length === 0 ||
                  !form.selectedDataset ||
                  currentDataset?.available === false
                }
                className="btn btn-primary btn-sm flex items-center gap-1"
                title={
                  datasets.length === 0
                    ? "Upload a dataset in this workspace first"
                    : currentDataset?.available === false
                    ? currentDataset.missing_reason || "The selected dataset is missing from disk"
                    : !form.selectedDataset
                    ? "Select a dataset before adding to queue"
                    : "Append this configured stage to the FIFO training queue"
                }
              >
                <ListPlus className="w-3.5 h-3.5" /> Add to Queue
              </button>
            </div>
          ) : (
            <>
              <button
                onClick={handleTogglePause}
                className="btn btn-secondary btn-sm"
              >
                {isRunning ? (
                  <>
                    <Pause className="w-3 h-3 text-[#facc15]" /> Pause
                  </>
                ) : (
                  <>
                    <Play className="w-3 h-3 text-[#F2F2F2]" /> Resume
                  </>
                )}
              </button>

              <button
                onClick={handleCheckpoint}
                className="btn btn-secondary btn-sm"
              >
                <Bookmark className="w-3 h-3 text-[#A3A3A3]" /> Checkpoint
              </button>

              <button
                type="button"
                onClick={() => setIsSaveModalOpen(true)}
                className="btn btn-secondary btn-sm"
              >
                <HardDrive className="w-3 h-3 text-[#A3A3A3]" /> Save Model
              </button>

              <button
                onClick={handleValidate}
                className="btn btn-ghost btn-sm"
              >
                <CheckCircle2 className="w-3 h-3 text-[#A3A3A3]" /> Validate
              </button>

              <button
                onClick={() => setConfirmStop(true)}
                className="btn btn-danger btn-sm"
              >
                <Square className="w-3 h-3 fill-current" /> Stop
              </button>
            </>
          )}
        </div>
      </div>

      {terminalFailure && (
        <div
          role={terminalFailure.status === "FAILED" ? "alert" : "status"}
          className={cn(
            "p-2 rounded border text-xs flex items-start gap-2 font-mono",
            terminalFailure.status === "FAILED"
              ? "bg-red-950/30 border-red-800/60 text-red-200"
              : "bg-amber-950/20 border-amber-800/50 text-amber-200"
          )}
        >
          <AlertTriangle className="w-3.5 h-3.5 mt-0.5 shrink-0" />
          <div className="min-w-0">
            <div className="font-semibold">
              {terminalFailure.status === "FAILED" ? "Last run failed" : "Last run stopped"} —{" "}
              <span className="font-mono">{terminalFailure.id}</span>
            </div>
            <div className="break-words opacity-90">
              {terminalFailure.error_message ||
                (terminalFailure.status === "FAILED"
                  ? "The worker reported a failure without a message. Check Logs for the traceback."
                  : "The run ended before reaching its target. Resume from the latest checkpoint if available.")}
            </div>
          </div>
        </div>
      )}

      {feedback && (
        <div
          role={feedbackError ? "alert" : "status"}
          className={cn(
            "p-2 rounded border text-xs flex items-center gap-2 font-mono",
            feedbackError
              ? "bg-red-950/30 border-red-800/60 text-red-200"
              : "bg-[#262626] border-[#333333] text-[#F2F2F2]"
          )}
        >
          {feedbackError ? (
            <AlertTriangle className="w-3.5 h-3.5 text-red-400 shrink-0" />
          ) : (
            <CheckCircle2 className="w-3.5 h-3.5 text-[#4ade80] shrink-0" />
          )}
          {feedback}
        </div>
      )}

      {/* Live Telemetry & Progress Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 select-none font-mono">
        {/* Train Loss */}
        <div className="panel p-2.5 bg-[#202020] border-[#333333]">
          <div className="text-[10px] text-[#D4D4D4] uppercase font-semibold flex items-center justify-between">
            <span>Train Loss</span>
            <TrendingDown className="w-3 h-3 text-[#A3A3A3]" />
          </div>
          <div className="text-base font-semibold font-mono-num text-[#F2F2F2] mt-1">
            {currentLoss > 0 ? formatNumber(currentLoss, 4) : "—"}
          </div>
          <div className="text-[10px] text-[#A3A3A3] font-medium mt-0.5">
            Step {currentStep.toLocaleString()}
          </div>
        </div>

        {/* Validation Loss */}
        <div className="panel p-2.5 bg-[#202020] border-[#333333]">
          <div className="text-[10px] text-[#D4D4D4] uppercase font-semibold flex items-center justify-between">
            <span>Val. Loss</span>
            <CheckCircle2 className="w-3 h-3 text-[#A3A3A3]" />
          </div>
          <div className="text-base font-semibold font-mono-num text-[#4ade80] mt-1">
            {effectiveValLoss !== null ? (
              formatNumber(effectiveValLoss, 4)
            ) : isRunning ? (
              <span className="text-xs text-[#facc15]">Evaluating...</span>
            ) : (
              "—"
            )}
          </div>
          <div className="text-[10px] text-[#A3A3A3] font-medium mt-0.5 flex justify-between">
            <span>{effectiveValStep ? `Step ${effectiveValStep}` : "Awaiting"}</span>
            <span>Next: Step {nextValStep}</span>
          </div>
        </div>

        {/* Dataset Progress */}
        <div className="panel p-2.5 bg-[#202020] border-[#333333]">
          <div className="text-[10px] text-[#D4D4D4] uppercase font-semibold flex items-center justify-between">
            <span>Dataset Progress</span>
            <Activity className="w-3 h-3 text-[#A3A3A3]" />
          </div>
          <div className="text-sm font-semibold font-mono-num text-[#F2F2F2] mt-1">
            {activeDurationMode === "epochs" ? (
              <span>Epoch {currentEpoch} / {displayTargetEpochs}</span>
            ) : (
              <span>Step {currentStep.toLocaleString()} / {form.totalSteps.toLocaleString()}</span>
            )}
          </div>
          <div className="text-[10px] text-[#A3A3A3] font-medium mt-0.5 truncate">
            {tokensPerEpoch > 0 ? (
              `${formatCompactNumber(tokensInEpoch)} / ${formatCompactNumber(tokensPerEpoch)} (${epochPercent}%)`
            ) : (
              `${formatCompactNumber(tokensSeen)} tokens`
            )}
          </div>
        </div>

        {/* Time & Latency */}
        <div className="panel p-2.5 bg-[#202020] border-[#333333]">
          <div className="text-[10px] text-[#D4D4D4] uppercase font-semibold flex items-center justify-between">
            <span>Time & Latency</span>
            <Clock className="w-3 h-3 text-[#A3A3A3]" />
          </div>
          <div className="text-base font-semibold font-mono-num text-[#F2F2F2] mt-1">
            {formatDuration(activeTrainingTime)}
          </div>
          <div className="text-[10px] text-[#A3A3A3] font-medium mt-0.5 flex justify-between">
            <span>{formatStepLatency(stepTimeMs)}</span>
            <span>{tokPerSec > 0 ? `${Math.round(tokPerSec)} tok/s` : ""}</span>
          </div>
        </div>

        {/* Muon LR */}
        <div className="panel p-2.5 bg-[#202020] border-[#333333]">
          <div className="text-[10px] text-[#D4D4D4] uppercase font-semibold flex items-center justify-between">
            <span>Muon LR (Matrix)</span>
            <Sparkles className="w-3 h-3 text-[#A3A3A3]" />
          </div>
          <div className="text-sm font-semibold font-mono-num text-[#F2F2F2] mt-1 flex items-center gap-1.5">
            <span>{muonEffLr > 0 ? muonEffLr.toExponential(2) : "—"}</span>
            {isHighLr && (
              <span className="text-[#facc15]" title="High LR">
                <AlertTriangle className="w-3 h-3" />
              </span>
            )}
          </div>
          <div className="text-[10px] text-[#A3A3A3] font-medium mt-0.5">
            Phase: {schedPhase} ({(schedFactor * 100).toFixed(0)}%)
          </div>
        </div>

        {/* AdamW LR */}
        <div className="panel p-2.5 bg-[#202020] border-[#333333]">
          <div className="text-[10px] text-[#D4D4D4] uppercase font-semibold flex items-center justify-between">
            <span>AdamW LR (Vectors)</span>
            <Gauge className="w-3 h-3 text-[#A3A3A3]" />
          </div>
          <div className="text-sm font-semibold font-mono-num text-[#A3A3A3] mt-1">
            {adamwEffLr > 0 ? adamwEffLr.toExponential(2) : "—"}
          </div>
          <div className="text-[10px] text-[#A3A3A3] font-medium mt-0.5">
            Floor: {form.minLr.toExponential(1)}
          </div>
        </div>
      </div>

      {/* Main Grid: Config + Telemetry */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
        {/* Left Column: Model, Dataset, & Hyperparams */}
        <div className="lg:col-span-2 space-y-3">
          {/* Section 1: Architecture & Dataset Selection */}
          <div className="panel p-3.5 bg-[#202020] border-[#333333] space-y-2.5">
            <div className="flex items-center justify-between pb-1.5 border-b border-[#262626]">
              <h3 className="panel-title">
                <Layers className="w-3.5 h-3.5 text-[#737373]" /> Architecture & Dataset
              </h3>
              <button
                type="button"
                onClick={handleResetDefaults}
                disabled={isRunning || isPaused}
                className="inline-flex items-center gap-1 text-[10px] text-[#737373] hover:text-[#F2F2F2] transition-colors disabled:opacity-40"
                title="Reset hyperparameters to defaults"
              >
                <RotateCcw className="w-3 h-3" /> Reset Defaults
              </button>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
              <div>
                <label className="text-[10px] text-[#737373] uppercase font-medium block mb-1">
                  Architecture Model
                </label>
                <div className="flex items-center gap-1.5">
                  <select
                    aria-label="Base network"
                    value={form.selectedNetwork}
                    onChange={(e) => updateForm("selectedNetwork", e.target.value)}
                    disabled={isRunning || isPaused}
                    className="input flex-1"
                  >
                    {networks.map((n) => {
                      const pCount = n.total_params ?? (n as any).total_parameters;
                      return (
                        <option key={n.id} value={n.id}>
                          {n.name} {pCount ? `(${formatParamCount(pCount)})` : ""}
                        </option>
                      );
                    })}
                  </select>
                  <a
                    href={`/studio?network=${encodeURIComponent(form.selectedNetwork)}`}
                    className="btn btn-secondary btn-sm px-2 text-[10px]"
                    title="Edit in Network Studio"
                  >
                    <Sliders className="w-3 h-3 text-[#737373]" />
                    <span>Studio</span>
                  </a>
                </div>
              </div>

              <div>
                <label htmlFor="training-dataset" className="text-[10px] text-[#737373] uppercase font-medium block mb-1">
                  Dataset Source
                </label>
                <div className="flex items-center gap-1.5">
                  <select
                    id="training-dataset"
                    aria-label="Dataset source"
                    value={form.selectedDataset}
                    onChange={(e) => updateForm("selectedDataset", e.target.value)}
                    disabled={isRunning || isPaused || datasets.length === 0}
                    className="input flex-1"
                  >
                    <option value="">Select a dataset…</option>
                    {datasets.length === 0 && (
                      <option value="" disabled>
                        No datasets in workspace (Upload in Datasets)
                      </option>
                    )}
                    {datasets.map((d) => (
                      <option key={d.id} value={d.id} disabled={d.available === false}>
                        {d.name} {d.is_uploaded ? "(Uploaded)" : ""}
                        {d.available === false ? " — missing from disk" : ""}
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    onClick={handleTokenizeSelectedDataset}
                    disabled={isTokenizingDataset || !form.selectedDataset || isRunning || isPaused}
                    className="btn btn-secondary btn-sm px-2 text-[10px]"
                    title="Pre-tokenize selected dataset"
                  >
                    {isTokenizingDataset ? (
                      <RefreshCw className="w-3 h-3 animate-spin" />
                    ) : (
                      <Sparkles className="w-3 h-3 text-[#737373]" />
                    )}
                    Tokenize
                  </button>
                </div>
                {currentDataset && currentDataset.available === false && (
                  <p className="mt-1 text-[10px] text-red-300 flex items-start gap-1">
                    <AlertTriangle className="w-3 h-3 mt-0.5 shrink-0" />
                    {currentDataset.missing_reason ||
                      "This dataset's source file is missing. Upload it again before training."}
                  </p>
                )}
              </div>

              <div>
                <label htmlFor="training-task" className="text-[10px] text-[#A3A3A3] uppercase font-semibold block mb-1">
                  Training Task
                </label>
                <select
                  id="training-task"
                  aria-label="Training task"
                    value={form.selectedTask}
                  onChange={(e) => handleSelectTask(e.target.value)}
                  disabled={isRunning || isPaused}
                  className="input font-semibold"
                >
                  <optgroup label="Language Modeling">
                    <option value="causal_lm">Causal LM (Autoregressive Pretraining)</option>
                    <option value="instruction_sft">Instruction Fine-Tuning (SFT)</option>
                    <option value="masked_lm">Masked LM (Bidirectional)</option>
                  </optgroup>
                  <optgroup label="Post-Training Alignment &amp; Reasoning">
                    <option value="simpo">SimPO (Simple Preference Optimization - Ref Free)</option>
                    <option value="orpo">ORPO (Odds Ratio Preference Optimization)</option>
                    <option value="grpo">GRPO (DeepSeek-R1 Style Reasoning RL)</option>
                    <option value="dpo">DPO (Direct Preference Optimization)</option>
                  </optgroup>
                  <optgroup label="Supervised Heads">
                    <option value="classification">Classification</option>
                    <option value="regression">Regression</option>
                  </optgroup>
                </select>
              </div>
            </div>

            {/* Resume from checkpoint */}
            <div>
              <div className="flex items-center justify-between mb-1">
                <label className="text-[10px] text-[#A3A3A3] uppercase font-semibold">
                  Resume From Checkpoint (Optional)
                </label>
                {form.resumeCheckpoint && (
                  <button
                    type="button"
                    onClick={() => updateForm("resumeCheckpoint", "")}
                    className="text-[10px] text-[#facc15] hover:underline flex items-center gap-1 font-mono"
                  >
                    ✕ Reset to Start Fresh
                  </button>
                )}
              </div>
              <select
                aria-label="Resume from checkpoint"
                    value={form.resumeCheckpoint}
                onChange={(e) => updateForm("resumeCheckpoint", e.target.value)}
                disabled={isRunning || isPaused || checkpoints.length === 0}
                className="input"
              >
                <option value="">{checkpoints.length === 0 ? "No checkpoints in workspace (Start Fresh)" : "Start Fresh (No checkpoint restore)"}</option>
                {checkpoints.map((c) => {
                  const valStr = c.val_loss !== null && c.val_loss !== undefined ? ` | Val: ${Number(c.val_loss).toFixed(4)}` : "";
                  const prefix = c.is_saved_model ? "📦 Model:" : "💾 Checkpoint:";
                  const name = c.model_name || c.filename;
                  return (
                    <option key={c.id || c.path || c.filename} value={c.path || c.filename}>
                      {prefix} {name} (Step {c.step}{valStr})
                    </option>
                  );
                })}
              </select>
            </div>
          </div>

          {/* Section 2: Optimizer, Duration Mode & Learning Rates */}
          <div className="panel p-3.5 bg-[#202020] border-[#333333] space-y-2.5">
            <div className="flex items-center justify-between pb-1.5 border-b border-[#262626]">
              <h3 className="panel-title">
                <Sparkles className="w-3.5 h-3.5 text-[#A3A3A3]" /> Optimizer &amp; Schedule
              </h3>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => handleSelectTask("causal_lm")}
                  disabled={isRunning || isPaused}
                  className={cn(
                    "px-2 py-0.5 rounded text-[10px] font-semibold border transition-colors flex items-center gap-1",
                    form.selectedTask === "causal_lm"
                      ? "bg-[#262626] text-[#4ade80] border-[#4ade80]/40"
                      : "bg-[#1B1B1B] text-[#A3A3A3] border-[#333333] hover:text-[#F2F2F2]"
                  )}
                  title="Optimal Pretrain: AdamW 3e-3, Muon 0.02, Min 1e-4, 3% Warmup, 82% Stable, 15% Decay"
                >
                  <Sparkles className="w-2.5 h-2.5 text-[#4ade80]" />
                  <span>⚡ Pretrain Preset</span>
                </button>
                <button
                  type="button"
                  onClick={() => handleSelectTask("instruction_sft")}
                  disabled={isRunning || isPaused}
                  className={cn(
                    "px-2 py-0.5 rounded text-[10px] font-semibold border transition-colors flex items-center gap-1",
                    form.selectedTask === "instruction_sft"
                      ? "bg-[#262626] text-[#38bdf8] border-[#38bdf8]/40"
                      : "bg-[#1B1B1B] text-[#A3A3A3] border-[#333333] hover:text-[#F2F2F2]"
                  )}
                  title="Optimal SFT: AdamW 3e-4, Muon 0.005, Min 1e-5, 5% Warmup, 45% Stable, 50% Decay"
                >
                  <Sliders className="w-2.5 h-2.5 text-[#38bdf8]" />
                  <span>⚡ SFT Preset</span>
                </button>
              </div>
            </div>

            {/* Duration Mode Selector */}
            <div className="p-2.5 rounded bg-[#1B1B1B] border border-[#262626] space-y-2">
              <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2">
                <div>
                  <span className="text-xs text-[#F2F2F2] font-semibold uppercase">
                    Duration Mode
                  </span>
                  <span className="text-[10px] text-[#A3A3A3] block mt-0.5">
                    Train for dataset epochs or fixed optimization steps.
                  </span>
                </div>
                <div className="flex items-center gap-1 bg-[#202020] p-0.5 rounded border border-[#333333]">
                  <button
                    type="button"
                    onClick={() => updateForm("durationMode", "steps")}
                    disabled={isRunning || isPaused}
                    className={cn(
                      "px-3 py-1 rounded text-xs transition-colors",
                      form.durationMode === "steps"
                        ? "bg-[#D4D4D4] text-[#171717] font-semibold"
                        : "text-[#A3A3A3] hover:text-[#F2F2F2]"
                    )}
                  >
                    Steps
                  </button>
                  <button
                    type="button"
                    onClick={() => updateForm("durationMode", "epochs")}
                    disabled={isRunning || isPaused}
                    className={cn(
                      "px-3 py-1 rounded text-xs transition-colors",
                      form.durationMode === "epochs"
                        ? "bg-[#D4D4D4] text-[#171717] font-semibold"
                        : "text-[#A3A3A3] hover:text-[#F2F2F2]"
                    )}
                  >
                    Epochs
                  </button>
                </div>
              </div>

              {form.durationMode === "epochs" ? (
                <div className="p-2 rounded bg-[#202020] border border-[#262626] space-y-1.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <label className="text-[10px] text-[#D4D4D4] font-semibold uppercase">
                        Epochs:
                      </label>
                      <NumberField
                        aria-label="Epochs"
                        value={form.targetEpochs}
                        min={1}
                        max={100}
                        fallback={1}
                        onValueChange={(targetEpochs) => updateForm("targetEpochs", targetEpochs)}
                        disabled={isRunning || isPaused}
                        className="w-16 text-center font-mono-num font-semibold"
                      />
                      <div className="flex items-center gap-1">
                        {[1, 2, 3, 5].map((preset) => (
                          <button
                            key={preset}
                            type="button"
                            onClick={() => updateForm("targetEpochs", preset)}
                            disabled={isRunning || isPaused}
                            className={cn(
                              "px-1.5 py-0.5 rounded text-[10px] border transition-colors",
                              form.targetEpochs === preset
                                ? "bg-[#262626] text-[#F2F2F2] border-[#D4D4D4]"
                                : "bg-[#1B1B1B] text-[#A3A3A3] border-[#262626]"
                            )}
                          >
                            {preset}x
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="flex items-center gap-1 text-[11px] text-[#A3A3A3]">
                      <Calculator className="w-3 h-3 text-[#A3A3A3]" />
                      <span>Tokens/Step: <strong className="text-[#F2F2F2]">{tokensPerStep.toLocaleString()}</strong></span>
                    </div>
                  </div>

                  <div className="text-[10px] text-[#A3A3A3] pt-1 border-t border-[#262626] flex justify-between">
                    <span>
                      Dataset: {datasetTokens > 0 ? `${datasetTokens.toLocaleString()} tokens (~${stepsPerEpoch.toLocaleString()} steps/epoch)` : "Tokenize dataset to calculate steps"}
                    </span>
                    <span>
                      Target: {estimatedEpochSteps > 0 ? `~${estimatedEpochSteps.toLocaleString()} steps` : `${form.targetEpochs} passes`}
                    </span>
                  </div>
                </div>
              ) : (
                <div className="p-2 rounded bg-[#202020] border border-[#262626] space-y-1.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <label className="text-[10px] text-[#D4D4D4] font-semibold uppercase">
                        Total Steps:
                      </label>
                      <NumberField
                        aria-label="Total steps"
                        value={form.totalSteps}
                        min={10}
                        step={500}
                        fallback={1000}
                        onValueChange={(totalSteps) => updateForm("totalSteps", totalSteps)}
                        disabled={isRunning || isPaused}
                        className="w-24 text-center font-mono-num font-semibold"
                      />
                      <div className="flex items-center gap-1">
                        {[2000, 5000, 10000, 25000].map((preset) => (
                          <button
                            key={preset}
                            type="button"
                            onClick={() => updateForm("totalSteps", preset)}
                            disabled={isRunning || isPaused}
                            className={cn(
                              "px-1.5 py-0.5 rounded text-[10px] border transition-colors",
                              form.totalSteps === preset
                                ? "bg-[#262626] text-[#F2F2F2] border-[#D4D4D4]"
                                : "bg-[#1B1B1B] text-[#A3A3A3] border-[#262626]"
                            )}
                          >
                            {(preset / 1000)}k
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="text-[10px] text-[#A3A3A3]">
                      Tokens: <strong className="text-[#F2F2F2]">{((form.totalSteps * tokensPerStep) / 1_000_000).toFixed(2)}M</strong>
                    </div>
                  </div>
                </div>
              )}
            </div>

            <div className="grid grid-cols-2 md:grid-cols-4 gap-2.5">
              <div>
                <label className="text-[10px] text-[#A3A3A3] uppercase font-semibold block mb-1">
                  Optimizer
                </label>
                <select
                  aria-label="Optimizer"
                    value={form.optimizer}
                  onChange={(e) => updateForm("optimizer", e.target.value)}
                  disabled={isRunning || isPaused}
                  className="input"
                >
                  <option value="muon_adamw">Muon + AdamW</option>
                  <option value="adamw">AdamW Standard</option>
                  <option value="sgd">SGD</option>
                </select>
              </div>

              <div>
                <label className="text-[10px] text-[#A3A3A3] uppercase font-semibold block mb-1">
                  Schedule
                </label>
                <select
                  aria-label="Learning rate schedule"
                    value={form.schedulerType}
                  onChange={(e) => updateForm("schedulerType", e.target.value)}
                  disabled={isRunning || isPaused}
                  className="input"
                >
                  <option value="wsd">WSD (Warmup-Stable-Decay)</option>
                  <option value="cosine">Cosine</option>
                  <option value="linear">Linear</option>
                  <option value="constant">Constant</option>
                </select>
              </div>

              <div>
                <label className="text-[10px] text-[#A3A3A3] uppercase font-semibold block mb-1">
                  AdamW LR
                </label>
                <NumberField
                  aria-label="AdamW learning rate"
                  value={form.peakLr}
                  min={0}
                  max={1}
                  step={0.00001}
                  integer={false}
                  fallback={0}
                  onValueChange={(peakLr) => updateForm("peakLr", peakLr)}
                  disabled={isRunning || isPaused}
                  className="font-mono-num font-semibold"
                />
              </div>

              <div>
                <label className="text-[10px] text-[#A3A3A3] uppercase font-semibold block mb-1">
                  Muon LR
                </label>
                <NumberField
                  aria-label="Muon learning rate"
                  value={form.muonLr}
                  min={0}
                  max={1}
                  step={0.00001}
                  integer={false}
                  fallback={0}
                  onValueChange={(muonLr) => updateForm("muonLr", muonLr)}
                  disabled={isRunning || isPaused}
                  className="font-mono-num font-semibold"
                />
              </div>
            </div>

            {/* Percentage-based Warmup, Stable & Decay Schedule */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 pt-1">
              {/* Warmup % */}
              <div className="p-2.5 rounded bg-[#1B1B1B] border border-[#262626] space-y-1.5">
                <div className="flex items-center justify-between">
                  <label className="text-[10px] text-[#A3A3A3] uppercase font-semibold">
                    Warmup Ratio
                  </label>
                  <span className="text-[10px] text-[#D4D4D4] font-mono-num font-semibold">
                    ~{calcWarmupSteps.toLocaleString()} steps
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <NumberField
                    aria-label="Warmup ratio percent"
                    value={form.warmupPct}
                    min={0}
                    max={30}
                    fallback={0}
                    onValueChange={(warmupPct) => updateForm("warmupPct", warmupPct)}
                    disabled={isRunning || isPaused}
                    className="w-20 text-center font-mono-num font-semibold"
                  />
                  <span className="text-xs text-[#A3A3A3] font-medium">%</span>
                  <div className="flex items-center gap-1 ml-auto">
                    {[2, 3, 5].map((pct) => (
                      <button
                        key={pct}
                        type="button"
                        onClick={() => updateForm("warmupPct", pct)}
                        disabled={isRunning || isPaused}
                        className={cn(
                          "px-1.5 py-0.5 rounded text-[10px] border transition-colors",
                          form.warmupPct === pct
                            ? "bg-[#262626] text-[#F2F2F2] border-[#D4D4D4]"
                            : "bg-[#1B1B1B] text-[#737373] border-[#262626]"
                        )}
                      >
                        {pct}%
                      </button>
                    ))}
                  </div>
                </div>
                <span className="text-[9px] text-[#737373] block">
                  Pretrain: 3% | SFT: 5%
                </span>
              </div>

              {/* Stable % */}
              <div className="p-2.5 rounded bg-[#1B1B1B] border border-[#262626] space-y-1.5">
                <div className="flex items-center justify-between">
                  <label className="text-[10px] text-[#A3A3A3] uppercase font-semibold">
                    Stable Ratio (Plateau)
                  </label>
                  <span className="text-[10px] text-[#D4D4D4] font-mono-num font-semibold">
                    ~{calcStableSteps.toLocaleString()} steps
                  </span>
                </div>
                <div className="flex items-center gap-1.5">
                  <NumberField
                    aria-label="Stable ratio percent"
                    value={form.stablePct}
                    min={10}
                    max={95}
                    fallback={10}
                    onValueChange={(stablePct) => updateForm("stablePct", stablePct)}
                    disabled={isRunning || isPaused}
                    className="w-20 text-center font-mono-num font-semibold"
                  />
                  <span className="text-xs text-[#A3A3A3] font-medium">%</span>
                  <div className="flex items-center gap-1 ml-auto">
                    {[45, 75, 82].map((pct) => (
                      <button
                        key={pct}
                        type="button"
                        onClick={() => updateForm("stablePct", pct)}
                        disabled={isRunning || isPaused}
                        className={cn(
                          "px-1.5 py-0.5 rounded text-[10px] border transition-colors",
                          form.stablePct === pct
                            ? "bg-[#262626] text-[#F2F2F2] border-[#D4D4D4]"
                            : "bg-[#1B1B1B] text-[#737373] border-[#262626]"
                        )}
                      >
                        {pct}%
                      </button>
                    ))}
                  </div>
                </div>
                <span className="text-[9px] text-[#737373] block">
                  Pretrain: 82% | SFT: 45%
                </span>
              </div>

              {/* Decay (Auto-computed) & Min LR Floor */}
              <div className="p-2.5 rounded bg-[#1B1B1B] border border-[#262626] space-y-1.5">
                <div className="flex items-center justify-between">
                  <label className="text-[10px] text-[#A3A3A3] uppercase font-semibold">
                    Decay Anneal (~{calcDecaySteps.toLocaleString()} st.)
                  </label>
                  <span className="text-[10px] text-[#4ade80] font-mono-num font-semibold">
                    {decayPct}% remaining
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <div className="flex-1">
                    <label className="text-[9px] text-[#737373] uppercase block mb-0.5">
                      Min LR Floor
                    </label>
                    <NumberField
                      aria-label="Minimum learning rate"
                      value={form.minLr}
                      min={0}
                      max={1}
                      step={0.000001}
                      integer={false}
                      fallback={0}
                      onValueChange={(minLr) => updateForm("minLr", minLr)}
                      disabled={isRunning || isPaused}
                      className="text-xs font-mono-num font-semibold"
                    />
                  </div>
                  <div className="text-right">
                    <span className="text-[9px] text-[#737373] block mb-0.5">Style</span>
                    <span className="text-[10px] text-[#D4D4D4] font-medium">Cosine</span>
                  </div>
                </div>
                <span className="text-[9px] text-[#737373] block">
                  Pretrain: 15% (1e-4) | SFT: 50% (1e-5)
                </span>
              </div>
            </div>
          </div>

          {/* Section 3: Batch Geometry & Hardware */}
          <div className="panel p-3.5 bg-[#202020] border-[#333333] space-y-2.5">
            <div className="flex justify-between items-center pb-1.5 border-b border-[#262626]">
              <h3 className="panel-title">
                <Sliders className="w-3.5 h-3.5 text-[#A3A3A3]" /> Batch Geometry &amp; Hardware
              </h3>
              <span className="text-[10px] text-[#A3A3A3] font-medium">
                Effective: {effectiveBatchSize} seqs ({tokensPerStep.toLocaleString()} tok/step)
              </span>
            </div>

            {/* Compute Target Selection */}
            <div className="p-2.5 rounded bg-[#1B1B1B] border border-[#262626] space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="text-xs text-[#F2F2F2] font-semibold uppercase">
                    Compute Target &amp; Device Topology
                  </span>
                  <span className="text-[10px] text-[#A3A3A3] block mt-0.5">
                    Select local GPU, CPU fallback, multi-GPU DataParallel, or remote network cluster (PyTorch DDP).
                  </span>
                </div>
                {computeTopology?.cluster_detected && (
                  <span className="px-2 py-0.5 rounded text-[10px] bg-[#14532d] text-[#86efac] border border-[#22c55e]/30 font-semibold flex items-center gap-1">
                    <span className="w-1.5 h-1.5 rounded-full bg-[#4ade80] animate-pulse"></span>
                    Cluster Detected ({computeTopology.cluster_nodes?.length || 1} Nodes)
                  </span>
                )}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                <div>
                  <label className="text-[10px] text-[#A3A3A3] uppercase font-medium block mb-1">
                    Execution Device
                  </label>
                  <select
                    aria-label="Execution device"
                    value={form.deviceMode}
                    onChange={(e) => {
                      const mode = e.target.value;
                      updateForm("deviceMode", mode);
                      if (mode === "multi_gpu") {
                        updateForm("useMultiGpu", true);
                      } else {
                        updateForm("useMultiGpu", false);
                      }
                    }}
                    disabled={isRunning || isPaused}
                    className="input font-mono text-xs"
                  >
                    <option value="auto">Auto (Detect Fastest Accelerator)</option>
                    {computeTopology?.devices && computeTopology.devices.length > 0 ? (
                      computeTopology.devices.map((d: any) => (
                        <option key={d.index} value={`cuda:${d.index}`}>
                          GPU {d.index}: {d.name} ({Math.round(d.total_vram_mb / 1024)}GB VRAM)
                        </option>
                      ))
                    ) : (
                      <option value="" disabled>
                        No CUDA GPU detected
                      </option>
                    )}
                    <option value="cpu">CPU (Pure CPU Fallback)</option>
                    {computeTopology?.devices?.length > 1 && (
                      <option value="multi_gpu">
                        Multi-GPU Parallel ({computeTopology.devices.length} GPUs)
                      </option>
                    )}
                    <option value="cluster">
                      Remote Node Cluster (PyTorch DDP)
                    </option>
                  </select>
                </div>

                <div className="flex flex-col justify-center text-[10px] text-[#A3A3A3]">
                  <span className="font-semibold text-[#D4D4D4]">
                    {form.deviceMode === "cluster"
                      ? "Distributed Multi-Node PyTorch DDP"
                      : form.deviceMode === "multi_gpu"
                      ? `Local DataParallel across ${computeTopology?.gpu_count || 2} GPUs`
                      : form.deviceMode === "cpu"
                      ? "System RAM execution (slow, debugging only)"
                      : `Dedicated Hardware: ${computeTopology?.devices?.[0]?.name || "NVIDIA GPU"}`}
                  </span>
                  <span className="text-[9px] text-[#737373]">
                    {form.deviceMode === "cluster"
                      ? "Synchronizes gradients across nodes via TCP/IP sockets"
                      : "Zero-paging memory protection active"}
                  </span>
                </div>
              </div>

              {telemetry?.cuda_available === false && (
                <div
                  role="note"
                  className="mt-2 flex items-start gap-2 rounded border border-amber-800/60 bg-amber-950/20 px-2.5 py-2 text-[10px] text-amber-200"
                >
                  <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                  <span>
                    <strong>CPU-only execution.</strong> Training runs in FP32 on the system
                    CPU and can take minutes per step for a mid-size model. Start with one
                    step to measure real step time before committing to a long run.
                  </span>
                </div>
              )}

              {/* Cluster Parameters when "cluster" is selected */}
              {form.deviceMode === "cluster" && (
                <div className="p-2.5 rounded bg-[#202020] border border-[#333333] space-y-2 mt-2">
                  <div className="flex items-center justify-between border-b border-[#262626] pb-1">
                    <span className="text-[10px] font-semibold text-[#F2F2F2] uppercase">
                      Cluster Network Configuration (PyTorch DDP)
                    </span>
                    <span className="text-[9px] text-[#A3A3A3] font-mono">
                      TCP/IP Socket Sync
                    </span>
                  </div>

                  <div className="p-2 rounded bg-amber-950/25 border border-amber-800/40 text-[10px] text-amber-200 leading-relaxed">
                    <strong>Notice:</strong> Multi-Node Cluster mode connects separate physical computers over a network via PyTorch DDP. If you are training locally on this PC (using your NVIDIA GPU or CPU), select <strong>Auto</strong> or <strong>GPU 0</strong> above instead.
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                    <div>
                      <label className="text-[10px] text-[#A3A3A3] uppercase block mb-1">
                        Master Node IP
                      </label>
                      <input
                        type="text"
                        aria-label="Cluster master address"
                    value={form.clusterMasterAddr}
                        onChange={(e) => updateForm("clusterMasterAddr", e.target.value)}
                        disabled={isRunning || isPaused}
                        placeholder="127.0.0.1 or 192.168.1.100"
                        className="input text-xs font-mono"
                      />
                    </div>

                    <div>
                      <label className="text-[10px] text-[#A3A3A3] uppercase block mb-1">
                        Master Port
                      </label>
                      <NumberField
                        aria-label="Cluster master port"
                        value={form.clusterMasterPort}
                        min={1}
                        max={65535}
                        fallback={29500}
                        onValueChange={(clusterMasterPort) => updateForm("clusterMasterPort", clusterMasterPort)}
                        disabled={isRunning || isPaused}
                        className="text-xs font-mono text-center"
                      />
                    </div>

                    <div>
                      <label className="text-[10px] text-[#A3A3A3] uppercase block mb-1">
                        World Size (Nodes)
                      </label>
                      <NumberField
                        aria-label="Cluster world size"
                        value={form.clusterWorldSize}
                        min={1}
                        max={1024}
                        fallback={1}
                        onValueChange={(clusterWorldSize) => updateForm("clusterWorldSize", clusterWorldSize)}
                        disabled={isRunning || isPaused}
                        className="text-xs font-mono text-center"
                      />
                    </div>

                    <div>
                      <label className="text-[10px] text-[#A3A3A3] uppercase block mb-1">
                        Node Rank
                      </label>
                      <NumberField
                        aria-label="Cluster rank"
                        value={form.clusterRank}
                        min={0}
                        max={1024}
                        fallback={0}
                        onValueChange={(clusterRank) => updateForm("clusterRank", clusterRank)}
                        disabled={isRunning || isPaused}
                        className="text-xs font-mono text-center"
                      />
                    </div>
                  </div>
                  <div className="text-[10px] text-[#737373]">
                    Rank 0 is the coordinator/master node. Worker nodes should set Rank &ge; 1 pointing to the Master IP.
                  </div>
                </div>
              )}
            </div>

            {/* PEFT / LoRA Controls */}
            <div className="p-2.5 rounded bg-[#1B1B1B] border border-[#262626] space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="text-xs text-[#F2F2F2] font-semibold uppercase">
                    PEFT Adaptation (LoRA)
                  </span>
                  <span className="text-[10px] text-[#A3A3A3] block mt-0.5">
                    LoRA low-rank adapter injection (&gt;80% VRAM saving).
                  </span>
                </div>
                <div className="flex items-center gap-3">
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={form.useLora}
                      onChange={(e) => updateForm("useLora", e.target.checked)}
                      disabled={isRunning || isPaused}
                      className="rounded border-[#333333] bg-[#202020] text-[#D4D4D4] focus:ring-0 w-3.5 h-3.5"
                    />
                    <span className="text-xs text-[#F2F2F2] font-mono">LoRA Adapter</span>
                  </label>
                </div>
              </div>

              {form.useLora && (
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 p-2 rounded bg-[#202020] border border-[#262626]">
                  <div>
                    <label className="text-[10px] text-[#A3A3A3] uppercase block mb-1">
                      LoRA Rank (r)
                    </label>
                    <select
                      aria-label="LoRA rank"
                    value={form.loraR}
                      onChange={(e) => updateForm("loraR", parseInt(e.target.value) || 16)}
                      disabled={isRunning || isPaused}
                      className="input text-xs"
                    >
                      <option value="8">r = 8 (Minimal VRAM)</option>
                      <option value="16">r = 16 (Standard)</option>
                      <option value="32">r = 32 (High Capacity)</option>
                      <option value="64">r = 64 (Dense Adapter)</option>
                    </select>
                  </div>

                  <div>
                    <label className="text-[10px] text-[#A3A3A3] uppercase block mb-1">
                      LoRA Alpha (α)
                    </label>
                    <select
                      aria-label="LoRA alpha"
                    value={form.loraAlpha}
                      onChange={(e) => updateForm("loraAlpha", parseInt(e.target.value) || 32)}
                      disabled={isRunning || isPaused}
                      className="input text-xs"
                    >
                      <option value="16">α = 16</option>
                      <option value="32">α = 32 (Standard 2x)</option>
                      <option value="64">α = 64</option>
                      <option value="128">α = 128</option>
                    </select>
                  </div>

                  <div className="col-span-2 sm:col-span-1 flex flex-col justify-center text-[10px] text-[#737373]">
                    <span>Scaling factor: <strong className="text-[#F2F2F2]">{(form.loraAlpha / (form.loraR || 1)).toFixed(2)}x</strong></span>
                    <span className="text-[9px] text-[#4ade80]">Freezes base model &gt;80% VRAM saving</span>
                  </div>
                </div>
              )}

              {form.useMultiGpu && computeTopology?.devices?.length > 1 && (
                <div className="p-2 rounded bg-[#202020] border border-[#262626] space-y-1.5">
                  <span className="text-[10px] text-[#A3A3A3] uppercase block">
                    Active CUDA Devices
                  </span>
                  <div className="flex flex-wrap gap-2">
                    {computeTopology.devices.map((dev: any) => {
                      const isSelected = form.selectedGpuIds.includes(dev.index);
                      return (
                        <button
                          key={dev.index}
                          type="button"
                          disabled={isRunning || isPaused}
                          onClick={() => {
                            const current = form.selectedGpuIds;
                            const next = isSelected
                              ? current.filter((id) => id !== dev.index)
                              : [...current, dev.index];
                            updateForm("selectedGpuIds", next.length > 0 ? next : [0]);
                          }}
                          className={cn(
                            "px-2 py-1 rounded text-xs border font-mono flex items-center gap-1.5 transition-colors",
                            isSelected
                              ? "bg-[#262626] text-[#F2F2F2] border-[#D4D4D4]"
                              : "bg-[#1B1B1B] text-[#737373] border-[#262626]"
                          )}
                        >
                          <HardDrive className="w-3 h-3" />
                          <span>GPU {dev.index}: {dev.name} ({Math.round(dev.total_vram_mb / 1024)}GB)</span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>

            <div className="grid grid-cols-2 md:grid-cols-4 gap-2.5">
              <div>
                <label className="text-[10px] text-[#A3A3A3] uppercase font-semibold block mb-1">
                  Micro-Batch Size
                </label>
                <NumberField
                  aria-label="Micro batch size"
                  value={form.microBatchSize}
                  min={1}
                  max={1024}
                  fallback={4}
                  onValueChange={(microBatchSize) => updateForm("microBatchSize", microBatchSize)}
                  disabled={isRunning || isPaused}
                  className="font-mono-num font-semibold"
                />
              </div>

              <div>
                <label className="text-[10px] text-[#A3A3A3] uppercase font-semibold block mb-1">
                  Grad Accum Steps
                </label>
                <NumberField
                  aria-label="Gradient accumulation steps"
                  value={form.gradAccumSteps}
                  min={1}
                  max={1024}
                  fallback={8}
                  onValueChange={(gradAccumSteps) => updateForm("gradAccumSteps", gradAccumSteps)}
                  disabled={isRunning || isPaused}
                  className="font-mono-num font-semibold"
                />
              </div>

              <div>
                <label className="text-[10px] text-[#A3A3A3] uppercase font-semibold block mb-1">
                  Seq Length
                </label>
                <NumberField
                  aria-label="Sequence length"
                  value={form.seqLen}
                  min={16}
                  max={32768}
                  fallback={256}
                  onValueChange={(seqLen) => updateForm("seqLen", seqLen)}
                  disabled={isRunning || isPaused}
                  className="font-mono-num font-semibold"
                />
              </div>

              <div>
                <label className="text-[10px] text-[#A3A3A3] uppercase font-semibold block mb-1">
                  Grad Clip Norm
                </label>
                <NumberField
                  aria-label="Gradient clipping norm"
                  value={form.gradClip}
                  min={0}
                  max={1000}
                  step={0.1}
                  integer={false}
                  fallback={1}
                  onValueChange={(gradClip) => updateForm("gradClip", gradClip)}
                  disabled={isRunning || isPaused}
                  className="font-mono-num font-semibold"
                />
              </div>
            </div>

            {/* Intervals & Early Stopping */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2.5 pt-1">
              <div>
                <label className="text-[10px] text-[#A3A3A3] uppercase font-semibold block mb-1">
                  Checkpoint Every
                </label>
                <NumberField
                  aria-label="Checkpoint interval"
                  value={form.chkInterval}
                  min={1}
                  max={1000000}
                  fallback={500}
                  onValueChange={(chkInterval) => updateForm("chkInterval", chkInterval)}
                  disabled={isRunning || isPaused}
                  className="font-mono-num font-semibold"
                />
              </div>

              <div>
                <label className="text-[10px] text-[#A3A3A3] uppercase font-semibold block mb-1">
                  Validation Every
                </label>
                <NumberField
                  aria-label="Validation interval"
                  value={form.valInterval}
                  min={1}
                  max={1000000}
                  fallback={250}
                  onValueChange={(valInterval) => updateForm("valInterval", valInterval)}
                  disabled={isRunning || isPaused}
                  className="font-mono-num font-semibold"
                />
              </div>

              <div className="col-span-2 flex flex-col gap-1.5 pt-1">
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => updateForm("earlyStoppingEnabled", !form.earlyStoppingEnabled)}
                    disabled={isRunning || isPaused}
                    className={cn(
                      "btn btn-sm text-[10px]",
                      form.earlyStoppingEnabled ? "btn-secondary border-[#D4D4D4]" : "btn-ghost border-[#333333]"
                    )}
                  >
                    Early Stopping: {form.earlyStoppingEnabled ? "Enabled" : "Disabled"}
                  </button>
                  <span className="text-[10px] text-[#A3A3A3]">
                    Pre-training default: disabled.
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Right Column: Analytical Schedule & Live Loss */}
        <div className="space-y-3">
          <ChartPanel
            title="Schedule curve"
            labels={(schedulerCurve?.steps || []).filter((_, i) => i % 10 === 0)}
            datasets={[
              {
                label: "Planned LR",
                data: (schedulerCurve?.lrs || []).filter((_, i) => i % 10 === 0),
                borderColor: "#D4D4D4",
                borderWidth: 1.4,
              },
            ]}
            yAxisLabel="LR"
            height={200}
          />

          <ChartPanel
            title="Loss curve"
            labels={chartSteps}
            datasets={[
              {
                label: "Train Loss",
                data: lossSeries,
                borderColor: "#F2F2F2",
                borderWidth: 1.6,
              },
              ...(hasValLoss
                ? [
                    {
                      label: "Val Loss",
                      data: valLossSeries,
                      borderColor: "#A3A3A3",
                      borderDash: [4, 4],
                      pointRadius: 2.5,
                      spanGaps: true,
                    },
                  ]
                : []),
            ]}
            yAxisLabel="Loss"
            height={200}
          />
        </div>
      </div>

      {/* Collapsed sweep builder, kept at the bottom so it never pushes the main form around. */}
      <details className="panel bg-[#202020] border-[#333333] rounded-lg">
        <summary className="cursor-pointer select-none px-3 py-2 text-[10px] uppercase font-semibold text-[#D4D4D4] flex items-center gap-1.5">
          <FlaskConical className="w-3 h-3 text-[#A3A3A3]" /> Hyperparameter sweeps
          <span className="text-[#737373] font-normal normal-case">— one axis, several trials, results in this panel</span>
        </summary>
        <div className="px-3 pb-3 pt-1">
          <SweepsPanel />
        </div>
      </details>

      {/* Multi-stage FIFO training queue (populated from the main configuration above). */}
      <PipelinePanel showOverviewLink refreshTrigger={queueRefreshTick} />

      {/* Confirm Stop Dialog */}
      <ConfirmDialog
        isOpen={confirmStop}
        title="Halt training run"
        message="Stop training? Completed steps and metrics are preserved. In-progress work and an unsaved checkpoint may be lost."
        confirmLabel="Halt training"
        cancelLabel="Continue"
        variant="danger"
        onConfirm={handleStopRun}
        onCancel={() => setConfirmStop(false)}
      />

      {/* Save Local Model Modal */}
      <SaveModelModal
        isOpen={isSaveModalOpen}
        onClose={() => setIsSaveModalOpen(false)}
        defaultModelId={form.selectedNetwork || "general_causal_48m"}
        onSaved={(pkg) => setFeedback(`Saved local package '${pkg.name}' in models/${pkg.name}/`)}
      />
    </div>
  );
};
