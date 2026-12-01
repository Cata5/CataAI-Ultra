//! Native hyperparameter sweep coordinator for the desktop app.
//!
//! The web build delegates this work to the Python dashboard. The desktop shell
//! talks directly to the Rust worker, so it needs the same queue semantics here:
//! expand a grid once, run trials sequentially while the worker is idle, record
//! validation loss, and persist state across app restarts.

use crate::database::DatabaseManager;
use crate::worker::WorkerSupervisor;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::AppHandle;

const MAX_TRIALS: usize = 50;
const ALLOWED_AXES: &[&str] = &[
    "learning_rate",
    "peak_lr",
    "muon_lr",
    "micro_batch_size",
    "grad_accum_steps",
    "warmup_steps",
    "warmup_steps_pct",
    "stable_steps_pct",
    "weight_decay",
    "dropout",
    "seq_len",
    "optimizer",
    "scheduler",
];

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn next_id() -> String {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    format!("sweep_{:x}{:x}", millis, seq)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BestTrial {
    Detail(BestTrialDetail),
    Index(usize),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BestTrialDetail {
    pub index: usize,
    pub run_id: Option<String>,
    pub val_loss: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SweepTrial {
    #[serde(default)]
    pub index: usize,
    #[serde(default)]
    pub run_id: String,
    #[serde(default)]
    pub params: Map<String, Value>,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub val_loss: Option<f64>,
    #[serde(default)]
    pub tokens_per_sec: Option<f64>,
    #[serde(default)]
    pub vram_gb: Option<f64>,
    #[serde(default)]
    pub steps: i64,
    #[serde(default)]
    pub total_steps: i64,
    #[serde(default)]
    pub started_at: Option<f64>,
    #[serde(default)]
    pub finished_at: Option<f64>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub payload: Value,
    #[serde(default)]
    pub last_loss: Option<f64>,
    #[serde(default)]
    pub prune_requested: bool,
    #[serde(default)]
    pub pruned: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sweep {
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub created_at: f64,
    #[serde(default)]
    pub updated_at: f64,
    #[serde(default)]
    pub max_trials: usize,
    #[serde(default)]
    pub early_stop: bool,
    #[serde(default)]
    pub early_stop_ratio: f64,
    #[serde(default)]
    pub axes: Map<String, Value>,
    #[serde(default)]
    pub base_payload: Value,
    #[serde(default)]
    pub best_trial: Option<BestTrial>,
    #[serde(default)]
    pub active_trial: Option<usize>,
    #[serde(default)]
    pub trials: Vec<SweepTrial>,
    #[serde(default)]
    pub stop_requested: bool,
}

#[derive(Debug, Deserialize)]
struct CreateSweepRequest {
    name: Option<String>,
    base_payload: Option<Value>,
    axes: Option<Value>,
    max_trials: Option<usize>,
    early_stop: Option<bool>,
    early_stop_ratio: Option<f64>,
}

/// One sweep at a time owns the single training worker. Other sweep coordinators
/// wait here instead of racing each other to spawn a worker.
fn active_slot() -> &'static Mutex<Option<String>> {
    static SLOT: OnceLock<Mutex<Option<String>>> = OnceLock::new();
    SLOT.get_or_init(|| Mutex::new(None))
}

fn try_claim(sweep_id: &str) -> bool {
    match active_slot().lock() {
        Ok(mut slot) => {
            if slot
                .as_deref()
                .map(|current| current == sweep_id)
                .unwrap_or(true)
            {
                *slot = Some(sweep_id.to_string());
                true
            } else {
                false
            }
        }
        Err(_) => false,
    }
}

fn release_claim(sweep_id: &str) {
    if let Ok(mut slot) = active_slot().lock() {
        if slot.as_deref() == Some(sweep_id) {
            *slot = None;
        }
    }
}

fn is_active_state(state: &str) -> bool {
    matches!(
        state,
        "RUNNING" | "STARTING" | "PAUSED" | "PAUSING" | "STOPPING"
    )
}

fn as_number(value: &Value) -> Value {
    if let Some(text) = value.as_str() {
        let text = text.trim();
        if let Ok(integer) = text.parse::<i64>() {
            return Value::from(integer);
        }
        if let Ok(float) = text.parse::<f64>() {
            if let Some(number) = serde_json::Number::from_f64(float) {
                return Value::Number(number);
            }
        }
    }
    value.clone()
}

fn expand_grid(
    axes: &Map<String, Value>,
    max_trials: usize,
) -> Result<Vec<Map<String, Value>>, String> {
    if axes.is_empty() {
        return Err("axes must contain at least one hyperparameter list".to_string());
    }
    let mut clean: Vec<(String, Vec<Value>)> = Vec::new();
    for (axis, values) in axes {
        if !ALLOWED_AXES.contains(&axis.as_str()) {
            return Err(format!("Axis {} is not allowed", axis));
        }
        let Some(items) = values.as_array() else {
            return Err(format!("Axis {} must be a non-empty list", axis));
        };
        if items.is_empty() {
            return Err(format!("Axis {} must be a non-empty list", axis));
        }
        clean.push((axis.clone(), items.iter().map(as_number).collect()));
    }
    let mut total: usize = 1;
    for (_, values) in &clean {
        total = total
            .checked_mul(values.len())
            .ok_or_else(|| "Sweep grid is too large".to_string())?;
        if total > max_trials {
            return Err(format!(
                "Grid expands to {} trials, above max_trials={}",
                total, max_trials
            ));
        }
    }
    let mut combos = vec![Map::new()];
    for (axis, values) in clean {
        let mut next = Vec::new();
        for combo in &combos {
            for value in &values {
                let mut candidate = combo.clone();
                candidate.insert(axis.clone(), value.clone());
                next.push(candidate);
            }
        }
        combos = next;
    }
    Ok(combos)
}

fn truthy(value: Option<&Value>) -> bool {
    match value {
        Some(Value::Null) | None => false,
        Some(Value::Bool(value)) => *value,
        Some(Value::String(value)) => !value.trim().is_empty(),
        Some(Value::Number(value)) => value.as_f64().map(|n| n != 0.0).unwrap_or(false),
        Some(Value::Array(value)) => !value.is_empty(),
        Some(Value::Object(value)) => !value.is_empty(),
    }
}

fn public_sweep(sweep: &Sweep) -> Value {
    let mut value = serde_json::to_value(sweep).unwrap_or_else(|_| Value::Null);
    if let Some(object) = value.as_object_mut() {
        object.remove("base_payload");
        if let Some(trials) = object.get_mut("trials").and_then(|v| v.as_array_mut()) {
            for trial in trials {
                if let Some(trial) = trial.as_object_mut() {
                    trial.remove("payload");
                }
            }
        }
    }
    value
}

fn update_best(sweep: &mut Sweep) {
    let mut ranked: Vec<&SweepTrial> = sweep
        .trials
        .iter()
        .filter(|trial| trial.status == "completed" && trial.val_loss.is_some())
        .collect();
    ranked.sort_by(|a, b| {
        a.val_loss
            .partial_cmp(&b.val_loss)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.tokens_per_sec
                    .unwrap_or(0.0)
                    .partial_cmp(&a.tokens_per_sec.unwrap_or(0.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    sweep.best_trial = ranked.first().map(|trial| {
        BestTrial::Detail(BestTrialDetail {
            index: trial.index,
            run_id: Some(trial.run_id.clone()),
            val_loss: trial.val_loss.unwrap_or(0.0),
        })
    });
}

fn finish_sweep_if_done(sweep: &mut Sweep) {
    if sweep.active_trial.is_some() {
        return;
    }
    let all_terminal = sweep.trials.iter().all(|trial| {
        matches!(
            trial.status.as_str(),
            "completed" | "failed" | "stopped" | "pruned"
        )
    });
    if !all_terminal {
        return;
    }
    if sweep.status != "stopped" {
        if sweep.trials.iter().any(|trial| trial.status == "completed") {
            sweep.status = "completed".to_string();
        } else if sweep.trials.iter().any(|trial| trial.status == "failed") {
            sweep.status = "failed".to_string();
        } else {
            sweep.status = "stopped".to_string();
        }
    }
}

fn save_map(path: &Path, store: &HashMap<String, Sweep>) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let text = serde_json::to_string_pretty(store).map_err(|e| e.to_string())?;
    // Write-then-rename keeps the previous store readable if the process dies
    // mid-save. On Windows std::fs::rename replaces the destination.
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, text).map_err(|e| e.to_string())?;
    fs::rename(&tmp, path).map_err(|e| e.to_string())
}

pub struct SweepManager {
    store: Arc<Mutex<HashMap<String, Sweep>>>,
    path: PathBuf,
    db: Arc<DatabaseManager>,
    worker: Arc<WorkerSupervisor>,
    coordinating: Arc<Mutex<std::collections::HashSet<String>>>,
}

impl SweepManager {
    pub fn new(root: PathBuf, db: Arc<DatabaseManager>, worker: Arc<WorkerSupervisor>) -> Self {
        let path = root.join("sweeps.json");
        let mut store = HashMap::new();
        if let Ok(raw) = fs::read_to_string(&path) {
            match serde_json::from_str::<HashMap<String, Sweep>>(&raw) {
                Ok(loaded) => store = loaded,
                Err(err) => log::warn!("Could not read sweep store: {}", err),
            }
        }
        let mut changed = false;
        for sweep in store.values_mut() {
            // No coordinator exists at startup, so any persisted active trial is
            // stale. Clearing it also makes stopped/crashed sweeps deletable.
            if sweep.active_trial.take().is_some() {
                changed = true;
            }
            if matches!(sweep.status.as_str(), "running" | "queued" | "waiting") {
                sweep.status = "interrupted".to_string();
                sweep.stop_requested = false;
                changed = true;
            }
            for trial in &mut sweep.trials {
                if trial.status == "running" {
                    trial.status = if sweep.status == "stopped" {
                        "stopped".to_string()
                    } else {
                        "interrupted".to_string()
                    };
                    changed = true;
                } else if trial.status == "queued" && sweep.status == "interrupted" {
                    trial.status = "interrupted".to_string();
                    changed = true;
                }
            }
        }
        if changed {
            let _ = save_map(&path, &store);
        }
        Self {
            store: Arc::new(Mutex::new(store)),
            path,
            db,
            worker,
            coordinating: Arc::new(Mutex::new(std::collections::HashSet::new())),
        }
    }

    pub fn list(&self) -> Vec<Value> {
        let Ok(store) = self.store.lock() else {
            return Vec::new();
        };
        let mut sweeps: Vec<&Sweep> = store.values().collect();
        sweeps.sort_by(|a, b| {
            b.created_at
                .partial_cmp(&a.created_at)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        sweeps.into_iter().map(public_sweep).collect()
    }

    pub fn get(&self, sweep_id: &str) -> Option<Value> {
        let store = self.store.lock().ok()?;
        store.get(sweep_id).map(public_sweep)
    }

    pub fn create(
        &self,
        payload: Value,
        workspace_id: &str,
        app: AppHandle,
    ) -> Result<Value, String> {
        let request: CreateSweepRequest =
            serde_json::from_value(payload).map_err(|e| format!("Invalid sweep request: {}", e))?;
        let axes_value = request.axes.ok_or_else(|| "axes is required".to_string())?;
        let axes = axes_value
            .as_object()
            .ok_or_else(|| "axes must be an object".to_string())?
            .clone();
        let base_value = request
            .base_payload
            .ok_or_else(|| "base_payload is required".to_string())?;
        let mut base = base_value
            .as_object()
            .ok_or_else(|| "base_payload must be an object".to_string())?
            .clone();
        for required in ["network_id", "dataset_id", "total_steps"] {
            if !truthy(base.get(required)) {
                return Err(format!("base_payload.{} is required", required));
            }
        }
        let max_trials = request
            .max_trials
            .unwrap_or(MAX_TRIALS)
            .clamp(1, MAX_TRIALS);
        let combos = expand_grid(&axes, max_trials)?;
        let total_steps = base
            .get("total_steps")
            .and_then(|value| {
                value
                    .as_i64()
                    .or_else(|| value.as_f64().map(|number| number.round() as i64))
                    .or_else(|| {
                        value
                            .as_str()
                            .and_then(|text| text.trim().parse::<i64>().ok())
                    })
            })
            .unwrap_or(0);
        if total_steps < 1 {
            return Err("base_payload.total_steps must be a positive integer".to_string());
        }
        base.insert("total_steps".to_string(), Value::from(total_steps));
        if base
            .get("workspace_id")
            .and_then(|v| v.as_str())
            .map(|v| v.trim().is_empty())
            .unwrap_or(true)
        {
            base.insert(
                "workspace_id".to_string(),
                Value::String(workspace_id.to_string()),
            );
        }
        base.insert("start_fresh".to_string(), Value::Bool(true));
        let id = next_id();
        let created = now();
        let trials = combos
            .into_iter()
            .enumerate()
            .map(|(index, params)| {
                let mut trial_payload = base.clone();
                for (key, value) in &params {
                    trial_payload.insert(key.clone(), value.clone());
                }
                SweepTrial {
                    index,
                    run_id: format!("{}_t{:02}", id, index),
                    params,
                    status: "queued".to_string(),
                    total_steps,
                    payload: Value::Object(trial_payload),
                    ..SweepTrial::default()
                }
            })
            .collect::<Vec<_>>();
        let sweep = Sweep {
            id: id.clone(),
            name: request
                .name
                .filter(|name| !name.trim().is_empty())
                .unwrap_or_else(|| format!("Sweep {}", &id[id.len().saturating_sub(5)..])),
            status: "queued".to_string(),
            created_at: created,
            updated_at: created,
            max_trials,
            early_stop: request.early_stop.unwrap_or(true),
            early_stop_ratio: request.early_stop_ratio.unwrap_or(0.05).max(0.0),
            axes,
            base_payload: Value::Object(base),
            best_trial: None,
            active_trial: None,
            trials,
            stop_requested: false,
        };
        {
            let mut store = self
                .store
                .lock()
                .map_err(|_| "Sweep store is locked".to_string())?;
            store.insert(id.clone(), sweep.clone());
            save_map(&self.path, &store)?;
        }
        self.spawn_coordinator(id.clone(), app);
        Ok(public_sweep(&sweep))
    }

    pub fn start(&self, sweep_id: &str, app: AppHandle) -> Result<Value, String> {
        let snapshot = {
            let mut store = self
                .store
                .lock()
                .map_err(|_| "Sweep store is locked".to_string())?;
            let sweep = store
                .get_mut(sweep_id)
                .ok_or_else(|| "Sweep not found".to_string())?;
            if matches!(sweep.status.as_str(), "completed" | "failed" | "stopped") {
                return Err("Sweep is already finished; create a new sweep".to_string());
            }
            if sweep.active_trial.is_none() {
                for trial in &mut sweep.trials {
                    if trial.status == "interrupted" {
                        trial.status = "queued".to_string();
                    }
                }
                sweep.status = "queued".to_string();
                sweep.stop_requested = false;
                sweep.updated_at = now();
            }
            let snapshot = public_sweep(sweep);
            save_map(&self.path, &store)?;
            snapshot
        };
        self.spawn_coordinator(sweep_id.to_string(), app);
        Ok(snapshot)
    }

    pub fn stop(&self, sweep_id: &str) -> Result<bool, String> {
        let (active_run, was_coordinating) = {
            let mut store = self
                .store
                .lock()
                .map_err(|_| "Sweep store is locked".to_string())?;
            let sweep = store
                .get_mut(sweep_id)
                .ok_or_else(|| "Sweep not found".to_string())?;
            sweep.stop_requested = true;
            sweep.status = "stopped".to_string();
            sweep.updated_at = now();
            let active_run = sweep
                .active_trial
                .and_then(|index| sweep.trials.get(index))
                .map(|trial| trial.run_id.clone());
            for trial in &mut sweep.trials {
                if trial.status == "queued" {
                    trial.status = "stopped".to_string();
                    trial.finished_at = Some(now());
                }
            }
            save_map(&self.path, &store)?;
            let coordinating = self
                .coordinating
                .lock()
                .map(|set| set.contains(sweep_id))
                .unwrap_or(false);
            (active_run, coordinating)
        };
        if let (Some(run_id), false) = (active_run, was_coordinating) {
            if !run_id.is_empty() {
                let worker = self.worker.clone();
                thread::spawn(move || {
                    let _ = worker.stop_training();
                });
            }
        }
        Ok(true)
    }

    pub fn delete(&self, sweep_id: &str) -> Result<bool, String> {
        let mut store = self
            .store
            .lock()
            .map_err(|_| "Sweep store is locked".to_string())?;
        if let Some(sweep) = store.get(sweep_id) {
            // A stopped sweep may still have a live coordinator waiting for the
            // worker slot. It is safe to remove once no trial is active: the
            // coordinator re-reads the store and exits.
            if sweep.active_trial.is_some()
                || matches!(sweep.status.as_str(), "running" | "queued" | "waiting")
            {
                return Err("Stop the sweep before deleting it".to_string());
            }
        }
        if store.remove(sweep_id).is_none() {
            return Ok(false);
        }
        save_map(&self.path, &store)?;
        Ok(true)
    }

    fn spawn_coordinator(&self, sweep_id: String, app: AppHandle) {
        {
            let Ok(mut set) = self.coordinating.lock() else {
                return;
            };
            if !set.insert(sweep_id.clone()) {
                return;
            }
        }
        let store = self.store.clone();
        let path = self.path.clone();
        let db = self.db.clone();
        let worker = self.worker.clone();
        let coordinating = self.coordinating.clone();
        thread::spawn(move || {
            coordinator_loop(sweep_id.clone(), store, path, db, worker, app);
            if let Ok(mut set) = coordinating.lock() {
                set.remove(&sweep_id);
            }
        });
    }
}

fn current_sweep(store: &Arc<Mutex<HashMap<String, Sweep>>>, id: &str) -> Option<Sweep> {
    store.lock().ok()?.get(id).cloned()
}

fn set_sweep_status(
    store: &Arc<Mutex<HashMap<String, Sweep>>>,
    path: &Path,
    id: &str,
    status: &str,
) {
    if let Ok(mut map) = store.lock() {
        if let Some(sweep) = map.get_mut(id) {
            if sweep.status != "stopped" || status == "stopped" {
                sweep.status = status.to_string();
            }
            sweep.updated_at = now();
        }
        let _ = save_map(path, &map);
    }
}

fn mark_trial_started(
    store: &Arc<Mutex<HashMap<String, Sweep>>>,
    path: &Path,
    id: &str,
    index: usize,
    run_id: &str,
) -> bool {
    if let Ok(mut map) = store.lock() {
        let Some(sweep) = map.get_mut(id) else {
            return false;
        };
        if sweep.stop_requested || sweep.status == "stopped" {
            return false;
        }
        let Some(trial) = sweep.trials.get_mut(index) else {
            return false;
        };
        trial.run_id = run_id.to_string();
        trial.status = "running".to_string();
        trial.started_at = Some(now());
        trial.finished_at = None;
        trial.error = None;
        sweep.active_trial = Some(index);
        sweep.status = "running".to_string();
        sweep.updated_at = now();
        let _ = save_map(path, &map);
        true
    } else {
        false
    }
}

fn record_trial_progress(
    store: &Arc<Mutex<HashMap<String, Sweep>>>,
    path: &Path,
    id: &str,
    index: usize,
    metric: &Value,
) {
    if let Ok(mut map) = store.lock() {
        let Some(sweep) = map.get_mut(id) else {
            return;
        };
        let Some(trial) = sweep.trials.get_mut(index) else {
            return;
        };
        if let Some(step) = metric.get("step").and_then(|v| v.as_i64()) {
            trial.steps = step.max(trial.steps);
        }
        if let Some(loss) = metric
            .get("loss")
            .or_else(|| metric.get("train_loss"))
            .and_then(|v| v.as_f64())
        {
            trial.last_loss = Some(loss);
        }
        if let Some(val) = metric.get("val_loss").and_then(|v| v.as_f64()) {
            trial.val_loss = Some(val);
        }
        if let Some(tps) = metric
            .get("tokens_per_second")
            .or_else(|| metric.get("tok_per_sec"))
            .and_then(|v| v.as_f64())
        {
            trial.tokens_per_sec = Some(tps);
        }
        if let Some(vram) = metric.get("vram_used_gb").and_then(|v| v.as_f64()) {
            trial.vram_gb = Some(vram);
        }
        sweep.updated_at = now();
        let _ = save_map(path, &map);
    }
}

fn best_completed_loss(sweep: &Sweep) -> Option<f64> {
    sweep
        .trials
        .iter()
        .filter(|trial| trial.status == "completed")
        .filter_map(|trial| trial.val_loss)
        .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
}

fn maybe_prune(
    store: &Arc<Mutex<HashMap<String, Sweep>>>,
    path: &Path,
    id: &str,
    index: usize,
    worker: &Arc<WorkerSupervisor>,
) -> bool {
    let should_stop = {
        let Ok(mut map) = store.lock() else {
            return false;
        };
        let Some(sweep) = map.get_mut(id) else {
            return false;
        };
        if !sweep.early_stop {
            return false;
        }
        let best = best_completed_loss(sweep);
        let Some(best) = best else {
            return false;
        };
        let Some(trial) = sweep.trials.get_mut(index) else {
            return false;
        };
        if trial.prune_requested {
            return false;
        }
        let Some(current) = trial.val_loss else {
            return false;
        };
        let min_steps = if trial.total_steps > 0 {
            (trial.total_steps * 15 / 100).max(20)
        } else {
            20
        };
        if trial.steps < min_steps || current <= best * (1.0 + sweep.early_stop_ratio) {
            return false;
        }
        trial.prune_requested = true;
        trial.pruned = true;
        sweep.updated_at = now();
        let _ = save_map(path, &map);
        true
    };
    if should_stop {
        let _ = worker.stop_training();
    }
    should_stop
}

fn finish_trial(
    store: &Arc<Mutex<HashMap<String, Sweep>>>,
    path: &Path,
    id: &str,
    index: usize,
    status: &str,
    val_loss: Option<f64>,
    error: Option<String>,
    steps: Option<i64>,
) {
    if let Ok(mut map) = store.lock() {
        let Some(sweep) = map.get_mut(id) else {
            return;
        };
        let final_status = if sweep.stop_requested && status == "stopped" {
            "stopped"
        } else {
            status
        };
        if let Some(trial) = sweep.trials.get_mut(index) {
            trial.status = final_status.to_string();
            trial.finished_at = Some(now());
            if let Some(steps) = steps {
                trial.steps = trial.steps.max(steps);
            }
            if let Some(loss) = val_loss {
                trial.val_loss = Some(loss);
            }
            if let Some(error) = error {
                trial.error = Some(error);
            }
        }
        sweep.active_trial = None;
        sweep.updated_at = now();
        update_best(sweep);
        finish_sweep_if_done(sweep);
        let _ = save_map(path, &map);
    }
}

fn coordinator_loop(
    sweep_id: String,
    store: Arc<Mutex<HashMap<String, Sweep>>>,
    path: PathBuf,
    db: Arc<DatabaseManager>,
    worker: Arc<WorkerSupervisor>,
    app: AppHandle,
) {
    let mut claimed = false;
    let mut missing_checks = 0u32;
    loop {
        if !claimed {
            if !try_claim(&sweep_id) {
                thread::sleep(Duration::from_millis(500));
                continue;
            }
            claimed = true;
        }
        let Some(sweep) = current_sweep(&store, &sweep_id) else {
            break;
        };
        if sweep.stop_requested || sweep.status == "stopped" {
            if let Some(index) = sweep.active_trial {
                let _ = worker.stop_training();
                finish_trial(&store, &path, &sweep_id, index, "stopped", None, None, None);
            }
            break;
        }
        if matches!(sweep.status.as_str(), "completed" | "failed") {
            break;
        }
        if sweep.status == "interrupted" {
            break;
        }

        if sweep.active_trial.is_none() {
            missing_checks = 0;
            let next = sweep
                .trials
                .iter()
                .find(|trial| trial.status == "queued")
                .map(|trial| trial.index);
            let Some(index) = next else {
                set_sweep_status(&store, &path, &sweep_id, "completed");
                let done = {
                    let mut map = match store.lock() {
                        Ok(map) => map,
                        Err(_) => break,
                    };
                    if let Some(sweep) = map.get_mut(&sweep_id) {
                        update_best(sweep);
                        finish_sweep_if_done(sweep);
                        let _ = save_map(&path, &map);
                    }
                    true
                };
                if done {
                    break;
                }
                thread::sleep(Duration::from_millis(500));
                continue;
            };
            let status = worker.get_status();
            if status.is_running || is_active_state(&status.state) {
                set_sweep_status(&store, &path, &sweep_id, "waiting");
                thread::sleep(Duration::from_secs(1));
                continue;
            }
            let payload = sweep
                .trials
                .get(index)
                .and_then(|trial| trial.payload.as_object().cloned())
                .map(Value::Object);
            let Some(payload) = payload else {
                finish_trial(
                    &store,
                    &path,
                    &sweep_id,
                    index,
                    "failed",
                    None,
                    Some("Trial has no launch payload.".to_string()),
                    None,
                );
                continue;
            };
            if current_sweep(&store, &sweep_id)
                .map(|sweep| sweep.stop_requested)
                .unwrap_or(true)
            {
                break;
            }
            match worker.start_training(app.clone(), payload.to_string()) {
                Ok(run_id) => {
                    // A stop can land while preflight/spawn is running. Do not
                    // record the trial as running after the user stopped it.
                    if current_sweep(&store, &sweep_id)
                        .map(|sweep| sweep.stop_requested || sweep.status == "stopped")
                        .unwrap_or(true)
                    {
                        let _ = worker.stop_training();
                        finish_trial(&store, &path, &sweep_id, index, "stopped", None, None, None);
                        break;
                    }
                    if !mark_trial_started(&store, &path, &sweep_id, index, &run_id) {
                        let _ = worker.stop_training();
                        break;
                    }
                }
                Err(error) => {
                    if error.to_lowercase().contains("already active") {
                        set_sweep_status(&store, &path, &sweep_id, "waiting");
                        thread::sleep(Duration::from_secs(1));
                        continue;
                    }
                    finish_trial(
                        &store,
                        &path,
                        &sweep_id,
                        index,
                        "failed",
                        None,
                        Some(error),
                        None,
                    );
                }
            }
            thread::sleep(Duration::from_millis(700));
            continue;
        }

        let index = sweep.active_trial.unwrap_or(0);
        let Some(trial) = sweep.trials.get(index) else {
            break;
        };
        let run_id = trial.run_id.clone();
        if run_id.is_empty() {
            finish_trial(
                &store,
                &path,
                &sweep_id,
                index,
                "failed",
                None,
                Some("Trial started without a run id.".to_string()),
                None,
            );
            continue;
        }
        let status = worker.get_status();
        if let Some(metric) = db.get_latest_metric(&run_id).ok().flatten() {
            record_trial_progress(&store, &path, &sweep_id, index, &metric);
            let refreshed = current_sweep(&store, &sweep_id);
            if let Some(refreshed) = refreshed {
                if maybe_prune(&store, &path, &sweep_id, index, &worker) {
                    log::info!(
                        "Pruning sweep trial {} ({}) at step {}",
                        index,
                        run_id,
                        refreshed.trials[index].steps
                    );
                }
            }
        }
        if status.is_running && status.run_id.as_deref() == Some(run_id.as_str()) {
            missing_checks = 0;
            thread::sleep(Duration::from_secs(1));
            continue;
        }
        match db.get_run_summary(&run_id).ok().flatten() {
            Some(run) if matches!(run.status.as_str(), "COMPLETED" | "FAILED" | "STOPPED") => {
                let val_loss = db.get_latest_val_loss(&run_id).ok().flatten();
                let metric = db.get_latest_metric(&run_id).ok().flatten();
                let steps = metric
                    .as_ref()
                    .and_then(|value| value.get("step"))
                    .and_then(|value| value.as_i64());
                let (trial_status, error) = match run.status.as_str() {
                    "COMPLETED" => ("completed", None),
                    "FAILED" => ("failed", run.error_message.clone()),
                    _ => (
                        if trial.pruned { "pruned" } else { "stopped" },
                        run.error_message.clone(),
                    ),
                };
                finish_trial(
                    &store,
                    &path,
                    &sweep_id,
                    index,
                    trial_status,
                    val_loss,
                    error,
                    steps,
                );
                missing_checks = 0;
            }
            _ if !status.is_running => {
                missing_checks += 1;
                if missing_checks >= 3 {
                    let _ = db.mark_run_stopped(
                        &run_id,
                        "Training worker exited before reporting a terminal state.",
                    );
                    let metric = db.get_latest_metric(&run_id).ok().flatten();
                    let steps = metric
                        .as_ref()
                        .and_then(|value| value.get("step"))
                        .and_then(|value| value.as_i64());
                    finish_trial(
                        &store,
                        &path,
                        &sweep_id,
                        index,
                        "failed",
                        None,
                        Some(
                            "Training worker exited before reporting a terminal state.".to_string(),
                        ),
                        steps,
                    );
                    missing_checks = 0;
                }
            }
            _ => {}
        }
        thread::sleep(Duration::from_secs(1));
    }
    if claimed {
        release_claim(&sweep_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn expands_grid_and_rejects_oversized_grid() {
        let axes = json!({"learning_rate": ["1e-4", "3e-4"], "dropout": [0.0, 0.1]});
        let combos = expand_grid(axes.as_object().unwrap(), 10).unwrap();
        assert_eq!(combos.len(), 4);
        assert_eq!(combos[0]["learning_rate"], json!(0.0001));
        assert_eq!(combos[0]["dropout"], json!(0.0));
        assert!(expand_grid(axes.as_object().unwrap(), 3).is_err());
    }

    #[test]
    fn rejects_unknown_axes() {
        let axes = json!({"not_a_real_axis": [1, 2]});
        assert!(expand_grid(axes.as_object().unwrap(), 10).is_err());
    }

    #[test]
    fn best_trial_uses_lowest_completed_validation_loss() {
        let mut sweep = Sweep {
            id: "sweep_test".to_string(),
            name: "test".to_string(),
            status: "running".to_string(),
            created_at: 0.0,
            updated_at: 0.0,
            max_trials: 2,
            early_stop: false,
            early_stop_ratio: 0.05,
            axes: Map::new(),
            base_payload: json!({}),
            best_trial: None,
            active_trial: None,
            trials: vec![
                SweepTrial {
                    index: 0,
                    run_id: "run_a".to_string(),
                    status: "completed".to_string(),
                    val_loss: Some(1.2),
                    ..SweepTrial::default()
                },
                SweepTrial {
                    index: 1,
                    run_id: "run_b".to_string(),
                    status: "completed".to_string(),
                    val_loss: Some(0.9),
                    ..SweepTrial::default()
                },
            ],
            stop_requested: false,
        };
        update_best(&mut sweep);
        match sweep.best_trial {
            Some(BestTrial::Detail(detail)) => {
                assert_eq!(detail.index, 1);
                assert!((detail.val_loss - 0.9).abs() < 1e-9);
            }
            _ => panic!("expected detailed best trial"),
        }
    }
}
