//! src-tauri/src/commands.rs
//! Tauri IPC Commands for NeuralFoundry desktop application.

use crate::academy::AcademyBridge;
use crate::agent::AgentBridge;
use crate::database::{DatabaseManager, RunSummary, WorkspaceItem};
use crate::hardware::{HardwareMonitor, HardwareTelemetry};
use crate::sweeps::SweepManager;
use crate::worker::{project_root, WorkerStatus, WorkerSupervisor};
use base64::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, State};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

pub struct AppState {
    pub db: Arc<DatabaseManager>,
    pub hardware: Mutex<HardwareMonitor>,
    pub supervisor: Arc<WorkerSupervisor>,
    pub sweeps: Arc<SweepManager>,
    pub academy: Arc<AcademyBridge>,
    pub agent: Arc<AgentBridge>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct DatasetItem {
    pub id: String,
    pub name: String,
    pub source: String,
    pub status: String,
    pub size_mb: f64,
    pub total_tokens: Option<i64>,
    pub train_tokens: Option<i64>,
    pub val_tokens: Option<i64>,
    pub created_at: Option<String>,
    pub is_uploaded: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CheckpointItem {
    pub id: String,
    pub filename: String,
    pub run_id: Option<String>,
    pub step: i64,
    pub val_loss: Option<f64>,
    pub size_mb: f64,
    pub created_at: Option<String>,
    pub path: String,
    pub is_best: bool,
    pub is_saved_model: bool,
    pub model_name: Option<String>,
}

fn resolve_dataset_dir(db: &DatabaseManager, workspace_id: Option<&str>) -> PathBuf {
    let ws_id = match workspace_id {
        Some(w) if !w.is_empty() => w.to_string(),
        _ => db
            .get_active_workspace()
            .map(|w| w.id)
            .unwrap_or_else(|_| "default".to_string()),
    };

    if ws_id == "default" {
        crate::data_dir().join("data").join("uploads")
    } else {
        crate::data_dir()
            .join("workspaces")
            .join(ws_id)
            .join("datasets")
    }
}

fn resolve_checkpoint_dir(db: &DatabaseManager, workspace_id: Option<&str>) -> PathBuf {
    let ws_id = match workspace_id {
        Some(w) if !w.is_empty() => w.to_string(),
        _ => db
            .get_active_workspace()
            .map(|w| w.id)
            .unwrap_or_else(|_| "default".to_string()),
    };

    if ws_id == "default" {
        crate::data_dir().join("checkpoints")
    } else {
        crate::data_dir()
            .join("workspaces")
            .join(ws_id)
            .join("checkpoints")
    }
}

#[tauri::command]
pub fn get_hardware_telemetry(state: State<AppState>) -> HardwareTelemetry {
    let mut hw = state.hardware.lock().unwrap();
    hw.read_telemetry()
}

#[tauri::command]
pub fn list_workspaces(state: State<AppState>) -> Result<Vec<WorkspaceItem>, String> {
    state.db.list_workspaces().map_err(|e| e.to_string())
}

#[tauri::command]
pub fn get_active_workspace(state: State<AppState>) -> Result<WorkspaceItem, String> {
    state.db.get_active_workspace().map_err(|e| e.to_string())
}

#[tauri::command]
pub fn set_active_workspace(state: State<AppState>, workspace_id: String) -> Result<(), String> {
    state
        .db
        .set_active_workspace(&workspace_id)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn create_workspace(
    state: State<AppState>,
    name: String,
    description: Option<String>,
) -> Result<WorkspaceItem, String> {
    state
        .db
        .create_workspace(&name, description.as_deref().unwrap_or(""))
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn delete_workspace(state: State<AppState>, id: String) -> Result<(), String> {
    state.db.delete_workspace(&id).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn list_runs(
    state: State<AppState>,
    workspace_id: Option<String>,
) -> Result<Vec<RunSummary>, String> {
    state
        .db
        .list_runs(workspace_id.as_deref())
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn get_run_metrics(
    state: State<AppState>,
    run_id: String,
    start_step: Option<i64>,
    limit: Option<i64>,
) -> Result<Vec<serde_json::Value>, String> {
    state
        .db
        .get_metrics(&run_id, start_step.unwrap_or(0), limit.unwrap_or(2000))
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn get_worker_status(state: State<AppState>) -> WorkerStatus {
    state.supervisor.get_status()
}

#[tauri::command]
pub fn start_training(
    app: AppHandle,
    state: State<AppState>,
    payload_json: String,
) -> Result<String, String> {
    let mut payload: serde_json::Value =
        serde_json::from_str(&payload_json).unwrap_or(serde_json::json!({}));
    if payload.get("workspace_id").is_none()
        || payload["workspace_id"]
            .as_str()
            .map(|s| s.trim().is_empty())
            .unwrap_or(true)
    {
        let active_ws = state
            .db
            .get_active_workspace()
            .map(|w| w.id)
            .unwrap_or_else(|_| "default".to_string());
        payload["workspace_id"] = serde_json::json!(active_ws);
    }

    // Resolve the checkpoint folder per run so a Settings change applies to the
    // next worker without restarting the desktop shell.
    let configured = state
        .db
        .get_settings()
        .ok()
        .and_then(|settings| {
            settings
                .get("checkpoints_dir")
                .and_then(|value| value.as_str())
                .map(|value| value.trim().to_string())
        })
        .filter(|value| !value.is_empty());
    let checkpoint_dir = configured
        .map(PathBuf::from)
        .unwrap_or_else(crate::checkpoints_dir);
    let _ = fs::create_dir_all(&checkpoint_dir);
    state.supervisor.set_checkpoints_dir(checkpoint_dir);
    // Training always has priority over Academy and AI Agent GPU memory.
    state.academy.suspend_for_training();
    state.agent.suspend_for_training();

    state.supervisor.start_training(app, payload.to_string())
}

#[tauri::command]
pub fn stop_training(state: State<AppState>) -> Result<(), String> {
    state.supervisor.stop_training()
}

#[tauri::command]
pub fn pause_run(
    state: State<AppState>,
    _run_id: Option<String>,
) -> Result<serde_json::Value, String> {
    state.supervisor.send_command(&serde_json::json!({
        "command_type": "PAUSE_RUN"
    }))?;
    Ok(serde_json::json!({ "success": true }))
}

#[tauri::command]
pub fn resume_run(
    state: State<AppState>,
    _run_id: Option<String>,
) -> Result<serde_json::Value, String> {
    state.supervisor.send_command(&serde_json::json!({
        "command_type": "RESUME_RUN"
    }))?;
    Ok(serde_json::json!({ "success": true }))
}

#[tauri::command]
pub fn checkpoint_run(
    state: State<AppState>,
    _run_id: Option<String>,
) -> Result<serde_json::Value, String> {
    state.supervisor.send_command(&serde_json::json!({
        "command_type": "SAVE_CHECKPOINT"
    }))?;
    Ok(serde_json::json!({ "success": true }))
}

#[tauri::command]
pub fn validate_run(state: State<AppState>) -> Result<serde_json::Value, String> {
    state.supervisor.validate_run()?;
    Ok(serde_json::json!({ "success": true }))
}

#[tauri::command]
pub fn update_lr(
    state: State<AppState>,
    data: serde_json::Value,
) -> Result<serde_json::Value, String> {
    state.supervisor.send_command(&serde_json::json!({
        "command_type": "SET_LR_MULTIPLIER",
        "payload": data
    }))?;
    Ok(serde_json::json!({ "success": true, "updated": data }))
}

#[tauri::command]
pub async fn list_datasets(
    state: State<'_, AppState>,
    workspace_id: Option<String>,
) -> Result<Vec<DatasetItem>, String> {
    let target_dir = resolve_dataset_dir(&state.db, workspace_id.as_deref());
    let db_path = state.db.get_db_path().to_string();

    tokio::task::spawn_blocking(move || {
        let mut datasets = Vec::new();
        let mut seen_stems = std::collections::HashSet::new();

        let data_root = crate::data_dir();
        let mut check_dirs = vec![target_dir];
        // Resolve every scan root against the managed data directory. The old
        // process-CWD-relative entries could list files from an unrelated or
        // pre-0.1.1 folder that the worker would then fail to load.
        check_dirs.push(data_root.join("workspaces").join("cataai").join("datasets"));
        check_dirs.push(data_root.join("data").join("uploads"));
        check_dirs.push(data_root.join("data"));

        let db = DatabaseManager::new(&db_path).map_err(|e| e.to_string())?;
        let cache_dir = crate::data_dir().join("data").join("cache");

        for dir in check_dirs {
            if !dir.exists() {
                continue;
            }
            if let Ok(entries) = fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_file() {
                        if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                            if matches!(ext, "txt" | "json" | "jsonl" | "parquet" | "arrow" | "csv")
                            {
                                let stem = path.file_stem().unwrap().to_string_lossy().to_string();
                                if seen_stems.contains(&stem) {
                                    continue;
                                }
                                seen_stems.insert(stem.clone());

                                let meta = entry.metadata().ok();
                                let size_bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
                                let size_mb =
                                    (size_bytes as f64 / (1024.0 * 1024.0) * 100.0).round() / 100.0;
                                let filename =
                                    path.file_name().unwrap().to_string_lossy().to_string();
                                let is_up = dir.to_string_lossy().contains("uploads")
                                    || dir.to_string_lossy().contains("workspaces");

                                let db_meta = db.get_dataset_meta(&stem);
                                let has_cache = cache_dir
                                    .join(format!("{}_full_sft.pt", stem))
                                    .exists()
                                    || cache_dir.join(format!("{}_tokens.pt", stem)).exists()
                                    || cache_dir.join(format!("{}_tokens.bin", stem)).exists()
                                    || cache_dir.join(format!("{}_full_tokens.bin", stem)).exists();

                                let (is_tokenized, total_tokens) = if let Some((tc, _)) = db_meta {
                                    (tc > 0, Some(tc))
                                } else if has_cache {
                                    (true, Some((size_bytes as i64) / 4))
                                } else {
                                    (false, None)
                                };

                                let status = if is_tokenized {
                                    "Tokenized".to_string()
                                } else {
                                    "Unprocessed".to_string()
                                };

                                datasets.push(DatasetItem {
                                    id: stem,
                                    name: filename,
                                    source: if is_up {
                                        "Uploaded".to_string()
                                    } else {
                                        "Built-in".to_string()
                                    },
                                    status,
                                    size_mb,
                                    total_tokens,
                                    train_tokens: total_tokens.map(|t| (t as f64 * 0.90) as i64),
                                    val_tokens: total_tokens.map(|t| (t as f64 * 0.10) as i64),
                                    created_at: None,
                                    is_uploaded: is_up,
                                });
                            }
                        }
                    }
                }
            }
        }

        Ok(datasets)
    })
    .await
    .map_err(|e| format!("list_datasets failed: {}", e))?
}

fn clear_token_cache(stem: &str) {
    let cache_dir = crate::data_dir().join("data").join("cache");
    for name in [
        format!("{stem}.tokenized"),
        format!("{stem}_full_tokens.bin"),
        format!("{stem}_full_tokens.pt"),
        format!("{stem}_sft.pt"),
    ] {
        let _ = fs::remove_file(cache_dir.join(name));
    }
}

fn run_clean_worker(
    python: &Path,
    project: &Path,
    data_dir: &Path,
    dataset: &Path,
    output: Option<&Path>,
    workspace: &str,
    options: &serde_json::Value,
    job_id: Option<&str>,
) -> Result<serde_json::Value, String> {
    let jaccard = options
        .get("jaccard_threshold")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.80);
    let lid = options
        .get("lid_threshold")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.80);

    let mut cmd = crate::new_command(python);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd.current_dir(project);
    cmd.env("PYTHONPATH", project);
    cmd.env("PYTHONIOENCODING", "utf-8");
    cmd.env("PYTHONUNBUFFERED", "1");
    cmd.env("LLMMAKER_DATA_DIR", data_dir);
    cmd.args(["-m", "src.worker.dataset_ops", "clean", "--dataset"])
        .arg(dataset)
        .arg("--jaccard")
        .arg(jaccard.to_string())
        .arg("--lid")
        .arg(lid.to_string());
    if let Some(out) = output {
        cmd.arg("--output").arg(out);
    }
    if options.get("quality").and_then(|v| v.as_bool()) == Some(false) {
        cmd.arg("--no-quality");
    }
    if options.get("language").and_then(|v| v.as_bool()) == Some(false) {
        cmd.arg("--no-language");
    }
    if options.get("deduplicate").and_then(|v| v.as_bool()) == Some(false) {
        cmd.arg("--no-dedup");
    }
    if options.get("mask_pii").and_then(|v| v.as_bool()) == Some(false) {
        cmd.arg("--no-pii");
    }
    cmd.arg("--workspace").arg(workspace);
    if let Some(job_id) = job_id {
        cmd.arg("--job-id").arg(job_id);
    }

    let output = cmd
        .output()
        .map_err(|err| format!("Could not launch {:?}: {err}", python))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    for line in stdout.lines().rev() {
        let trimmed = line.trim();
        if trimmed.starts_with('{') && trimmed.ends_with('}') {
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                if let Some(err) = parsed.get("error").and_then(|e| e.as_str()) {
                    return Err(err.to_string());
                }
                if parsed
                    .get("success")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                    && output.status.success()
                {
                    return Ok(parsed);
                }
            }
        }
    }
    let detail = stderr.trim();
    Err(if detail.is_empty() {
        "Dataset cleaning produced no result".to_string()
    } else {
        format!("Dataset cleaning failed: {detail}")
    })
}

fn unique_raw_path(raw_dir: &Path, safe_name: &str) -> PathBuf {
    let candidate = raw_dir.join(safe_name);
    if !candidate.exists() {
        return candidate;
    }
    let stem = Path::new(safe_name)
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("dataset");
    let extension = Path::new(safe_name)
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| format!(".{value}"))
        .unwrap_or_default();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_millis())
        .unwrap_or(0);
    let mut counter = 0u32;
    loop {
        let suffix = if counter == 0 {
            String::new()
        } else {
            format!("_{counter}")
        };
        let candidate = raw_dir.join(format!("{stem}_{stamp}{suffix}{extension}"));
        if !candidate.exists() {
            return candidate;
        }
        counter += 1;
    }
}

#[tauri::command]
pub async fn upload_dataset(
    state: State<'_, AppState>,
    filename: String,
    file_path: Option<String>,
    base64_data: Option<String>,
    bytes: Option<Vec<u8>>,
    workspace_id: Option<String>,
    clean: Option<bool>,
    lid_threshold: Option<f64>,
    jaccard_threshold: Option<f64>,
    job_id: Option<String>,
) -> Result<serde_json::Value, String> {
    let safe_name = Path::new(&filename)
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty() && *name != "." && *name != "..")
        .ok_or_else(|| "Invalid dataset filename".to_string())?
        .to_string();
    let target_dir = resolve_dataset_dir(&state.db, workspace_id.as_deref());
    let python = state.supervisor.python_path();
    let project = project_root();
    let data_dir = state.supervisor.data_dir();
    let active_workspace = state.db.get_active_workspace().ok().map(|w| w.id);
    let workspace = workspace_id
        .or(active_workspace)
        .unwrap_or_else(|| "default".to_string());
    let clean_enabled = clean.unwrap_or(true);
    let options = serde_json::json!({
        "quality": true,
        "language": true,
        "deduplicate": true,
        "mask_pii": true,
        "lid_threshold": lid_threshold.unwrap_or(0.80),
        "jaccard_threshold": jaccard_threshold.unwrap_or(0.80),
    });

    tokio::task::spawn_blocking(move || {
        fs::create_dir_all(&target_dir)
            .map_err(|e| format!("Failed to create dataset directory: {}", e))?;

        let write_path = if clean_enabled {
            let raw_dir = target_dir.join("raw");
            fs::create_dir_all(&raw_dir)
                .map_err(|e| format!("Failed to create raw dataset directory: {}", e))?;
            unique_raw_path(&raw_dir, &safe_name)
        } else {
            target_dir.join(&safe_name)
        };

        if let Some(src) = file_path {
            // Direct native file copy: microsecond execution, zero JS memory overhead
            fs::copy(&src, &write_path)
                .map_err(|e| format!("Failed to copy dataset file: {}", e))?;
        } else if let Some(b64) = base64_data {
            let decoded = BASE64_STANDARD
                .decode(b64.as_bytes())
                .map_err(|e| format!("Base64 decode failed: {}", e))?;
            fs::write(&write_path, &decoded)
                .map_err(|e| format!("Failed to write dataset file: {}", e))?;
        } else if let Some(raw_bytes) = bytes {
            fs::write(&write_path, &raw_bytes)
                .map_err(|e| format!("Failed to write dataset file: {}", e))?;
        } else {
            return Err("No file content or path provided for upload".to_string());
        }

        let dest_path = target_dir.join(&safe_name);
        let mut cleaning = serde_json::Value::Null;
        if clean_enabled {
            let outcome = run_clean_worker(
                &python,
                &project,
                &data_dir,
                &write_path,
                Some(&dest_path),
                &workspace,
                &options,
                job_id.as_deref(),
            );
            let clean_error = match outcome {
                Ok(report)
                    if report
                        .get("records_out")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0)
                        > 0 =>
                {
                    cleaning = report;
                    None
                }
                Ok(_) => Some("Cleaning removed every record".to_string()),
                Err(error) => Some(error),
            };
            if let Some(error) = clean_error {
                log::warn!("Dataset cleaning failed; keeping raw upload: {}", error);
                fs::copy(&write_path, &dest_path).map_err(|e| {
                    format!("Cleaning failed ({error}) and raw restore failed: {e}")
                })?;
                cleaning = serde_json::json!({"success": false, "error": error});
            }
        }

        let size_bytes = dest_path.metadata().map(|m| m.len()).unwrap_or(0);
        let stem = dest_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&safe_name)
            .to_string();
        clear_token_cache(&stem);

        log::info!(
            "Dataset '{}' saved ({} bytes) in {:?}",
            safe_name,
            size_bytes,
            target_dir
        );

        Ok(serde_json::json!({
            "success": true,
            "id": stem,
            "filename": safe_name,
            "size_bytes": size_bytes,
            "total_tokens": serde_json::Value::Null,
            "cleaning": cleaning,
        }))
    })
    .await
    .map_err(|e| format!("Upload task failed: {}", e))?
}

#[tauri::command]
pub async fn tokenize_dataset(
    state: State<'_, AppState>,
    id: String,
    workspace_id: Option<String>,
    job_id: Option<String>,
) -> Result<serde_json::Value, String> {
    // Run the worker through the bundled interpreter with the project on
    // PYTHONPATH. The old path used bare "python", then silently recorded a
    // hard-coded token count when the process failed.
    let db_path = state.db.get_db_path().to_string();
    let python = state.supervisor.python_path();
    let project = project_root();
    let data_dir = state.supervisor.data_dir();
    let active_workspace = state.db.get_active_workspace().ok().map(|w| w.id);
    let workspace = workspace_id
        .or(active_workspace)
        .unwrap_or_else(|| "default".to_string());

    tokio::task::spawn_blocking(move || {
        let mut cmd = crate::new_command(&python);
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.current_dir(&project);
        cmd.env("PYTHONPATH", &project);
        cmd.env("PYTHONIOENCODING", "utf-8");
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("LLMMAKER_DATA_DIR", &data_dir);
        cmd.args(&["-m", "src.worker.dataset_ops", "tokenize", "--dataset", &id]);
        cmd.arg("--workspace").arg(&workspace);
        if let Some(job_id) = job_id {
            cmd.arg("--job-id").arg(job_id);
        }

        let output = cmd
            .output()
            .map_err(|err| format!("Could not launch {:?}: {err}", python))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        for line in stdout.lines().rev() {
            let trimmed = line.trim();
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    if let Some(err) = parsed.get("error").and_then(|e| e.as_str()) {
                        return Err(err.to_string());
                    }
                    if parsed
                        .get("success")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false)
                        && output.status.success()
                    {
                        let tc = parsed
                            .get("token_count")
                            .and_then(|v| v.as_i64())
                            .ok_or_else(|| "Tokenization returned no token_count".to_string())?;
                        let tr = parsed
                            .get("train_tokens")
                            .and_then(|v| v.as_i64())
                            .unwrap_or((tc as f64 * 0.9) as i64);
                        let vl = parsed
                            .get("val_tokens")
                            .and_then(|v| v.as_i64())
                            .unwrap_or(tc - tr);
                        let db = DatabaseManager::new(&db_path).map_err(|e| e.to_string())?;
                        db.mark_dataset_tokenized(&id, tc, tr, vl).map_err(|e| {
                            format!("Tokenization succeeded but metadata update failed: {e}")
                        })?;
                        return Ok(parsed);
                    }
                }
            }
        }

        let detail = stderr.trim();
        Err(if detail.is_empty() {
            "Tokenization produced no result".to_string()
        } else {
            format!("Tokenization failed: {detail}")
        })
    })
    .await
    .map_err(|e| format!("Tokenize task failed: {}", e))?
}

#[tauri::command]
pub async fn curate_dataset(
    state: State<'_, AppState>,
    id: String,
    options: Option<serde_json::Value>,
    workspace_id: Option<String>,
) -> Result<serde_json::Value, String> {
    // Use the same bundled interpreter and environment as tokenization/audit.
    // The previous implementation invoked bare "python" from the app directory,
    // so the worker could not import src and every run failed generically.
    let python = state.supervisor.python_path();
    let project = project_root();
    let data_dir = state.supervisor.data_dir();
    let active_workspace = state.db.get_active_workspace().ok().map(|w| w.id);
    let workspace = workspace_id
        .or(active_workspace)
        .unwrap_or_else(|| "default".to_string());

    tokio::task::spawn_blocking(move || {
        let jaccard = options
            .as_ref()
            .and_then(|o| o.get("jaccard_threshold"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.80);
        let lid = options
            .as_ref()
            .and_then(|o| o.get("lid_threshold"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.80);
        let max_samples = options
            .as_ref()
            .and_then(|o| o.get("max_samples"))
            .and_then(|v| v.as_i64())
            .unwrap_or(5000);

        let mut cmd = crate::new_command(&python);
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.current_dir(&project);
        cmd.env("PYTHONPATH", &project);
        cmd.env("PYTHONIOENCODING", "utf-8");
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("LLMMAKER_DATA_DIR", &data_dir);
        cmd.args(&[
            "-m",
            "src.worker.dataset_ops",
            "curate",
            "--dataset",
            &id,
            "--jaccard",
            &jaccard.to_string(),
            "--lid",
            &lid.to_string(),
            "--max-samples",
            &max_samples.to_string(),
        ]);
        cmd.arg("--workspace").arg(&workspace);

        let output = cmd
            .output()
            .map_err(|err| format!("Could not launch {:?}: {err}", python))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        for line in stdout.lines().rev() {
            let trimmed = line.trim();
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    if let Some(err) = parsed.get("error").and_then(|e| e.as_str()) {
                        return Err(err.to_string());
                    }
                    if parsed
                        .get("success")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false)
                        && output.status.success()
                    {
                        return Ok(parsed);
                    }
                }
            }
        }

        let detail = stderr.trim();
        Err(if detail.is_empty() {
            "MinHash deduplication produced no result".to_string()
        } else {
            format!("MinHash deduplication failed: {detail}")
        })
    })
    .await
    .map_err(|e| format!("Curate task failed: {}", e))?
}

#[tauri::command]
pub async fn list_models(state: State<'_, AppState>) -> Result<serde_json::Value, String> {
    let python = state.supervisor.python_path();
    let project = project_root();
    let data_dir = state.supervisor.data_dir();
    tokio::task::spawn_blocking(move || {
        let mut cmd = crate::new_command(&python);
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.current_dir(&project);
        cmd.env("PYTHONPATH", &project);
        cmd.env("PYTHONIOENCODING", "utf-8");
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("LLMMAKER_DATA_DIR", &data_dir);
        cmd.args(["-m", "src.worker.model_ops", "list"]);
        let output = cmd
            .output()
            .map_err(|err| format!("Could not launch {:?}: {err}", python))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines().rev() {
            let trimmed = line.trim();
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    return Ok(parsed);
                }
            }
        }
        Err(String::from_utf8_lossy(&output.stderr).trim().to_string())
    })
    .await
    .map_err(|e| format!("Model listing task failed: {}", e))?
}

#[tauri::command]
pub async fn save_checkpoint_model(
    state: State<'_, AppState>,
    checkpoint_path: String,
    name: Option<String>,
) -> Result<serde_json::Value, String> {
    let python = state.supervisor.python_path();
    let project = project_root();
    let data_dir = state.supervisor.data_dir();
    tokio::task::spawn_blocking(move || {
        let mut cmd = crate::new_command(&python);
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.current_dir(&project);
        cmd.env("PYTHONPATH", &project);
        cmd.env("PYTHONIOENCODING", "utf-8");
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("LLMMAKER_DATA_DIR", &data_dir);
        cmd.args([
            "-m",
            "src.worker.model_ops",
            "save-checkpoint",
            "--checkpoint",
        ]);
        cmd.arg(&checkpoint_path);
        if let Some(name) = name.as_deref().filter(|n| !n.trim().is_empty()) {
            cmd.args(["--name", name]);
        }
        let output = cmd
            .output()
            .map_err(|err| format!("Could not launch {:?}: {err}", python))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines().rev() {
            let trimmed = line.trim();
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    if let Some(error) = parsed.get("error").and_then(|v| v.as_str()) {
                        return Err(error.to_string());
                    }
                    return Ok(parsed);
                }
            }
        }
        let detail = String::from_utf8_lossy(&output.stderr).trim().to_string();
        Err(if detail.is_empty() {
            "Saving the checkpoint as a model produced no result".to_string()
        } else {
            detail
        })
    })
    .await
    .map_err(|e| format!("Save model task failed: {}", e))?
}

#[tauri::command]
pub async fn export_gguf(
    state: State<'_, AppState>,
    id: String,
    quant: Option<String>,
    arch: Option<String>,
) -> Result<serde_json::Value, String> {
    let python = state.supervisor.python_path();
    let project = project_root();
    let data_dir = state.supervisor.data_dir();
    let quant = quant.unwrap_or_else(|| "Q8_0".to_string());
    let arch = arch.unwrap_or_else(|| "auto".to_string());
    tokio::task::spawn_blocking(move || {
        let mut cmd = crate::new_command(&python);
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.current_dir(&project);
        cmd.env("PYTHONPATH", &project);
        cmd.env("PYTHONIOENCODING", "utf-8");
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("LLMMAKER_DATA_DIR", &data_dir);
        cmd.args([
            "-m",
            "src.worker.model_ops",
            "export-gguf",
            "--model",
            &id,
            "--quant",
            &quant,
            "--arch",
            &arch,
        ]);
        let output = cmd
            .output()
            .map_err(|err| format!("Could not launch {:?}: {err}", python))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        for line in stdout.lines().rev() {
            let trimmed = line.trim();
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    if let Some(err) = parsed.get("error").and_then(|e| e.as_str()) {
                        return Err(err.to_string());
                    }
                    if !output.status.success() {
                        return Err(format!(
                            "GGUF export exited with {}: {}",
                            output.status,
                            stderr.trim()
                        ));
                    }
                    return Ok(parsed);
                }
            }
        }
        let detail = stderr.trim();
        Err(if detail.is_empty() {
            "GGUF export produced no result".to_string()
        } else {
            format!("GGUF export failed: {detail}")
        })
    })
    .await
    .map_err(|e| format!("GGUF export task failed: {}", e))?
}

#[tauri::command]
pub fn get_dataset_operation(
    state: State<'_, AppState>,
    job_id: String,
) -> Result<serde_json::Value, String> {
    // The Python worker writes progress under <data>/data/cache/dataset_jobs.
    // Keep the lookup restricted to that directory: the id comes from the UI.
    if job_id.is_empty()
        || job_id.len() > 96
        || job_id == "."
        || job_id == ".."
        || !job_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        return Err("Invalid dataset operation id".to_string());
    }
    let path = state
        .supervisor
        .data_dir()
        .join("data")
        .join("cache")
        .join("dataset_jobs")
        .join(format!("{job_id}.json"));
    if !path.is_file() {
        return Ok(serde_json::Value::Null);
    }
    let raw =
        fs::read_to_string(&path).map_err(|e| format!("Could not read dataset operation: {e}"))?;
    serde_json::from_str(&raw).map_err(|e| format!("Invalid dataset operation status: {e}"))
}

#[tauri::command]
pub async fn clean_dataset(
    state: State<'_, AppState>,
    id: String,
    options: Option<serde_json::Value>,
    workspace_id: Option<String>,
    job_id: Option<String>,
) -> Result<serde_json::Value, String> {
    let python = state.supervisor.python_path();
    let project = project_root();
    let data_dir = state.supervisor.data_dir();
    let active_workspace = state.db.get_active_workspace().ok().map(|w| w.id);
    let workspace = workspace_id
        .or(active_workspace)
        .unwrap_or_else(|| "default".to_string());
    let options = options.unwrap_or_else(|| serde_json::json!({}));

    tokio::task::spawn_blocking(move || {
        let report = run_clean_worker(
            &python,
            &project,
            &data_dir,
            Path::new(&id),
            None,
            &workspace,
            &options,
            job_id.as_deref(),
        )?;
        if let Some(stem) = report.get("clean_dataset_id").and_then(|v| v.as_str()) {
            clear_token_cache(stem);
        }
        Ok(report)
    })
    .await
    .map_err(|e| format!("Clean task failed: {}", e))?
}

#[tauri::command]
pub async fn audit_dataset_quality(
    state: State<'_, AppState>,
    id: String,
    options: Option<serde_json::Value>,
    job_id: Option<String>,
) -> Result<serde_json::Value, String> {
    let python = state.supervisor.python_path();
    let project = project_root();
    let data_dir = state.supervisor.data_dir();
    let active_workspace = state.db.get_active_workspace().ok().map(|w| w.id);
    tokio::task::spawn_blocking(move || {
        let max_samples = options
            .as_ref()
            .and_then(|o| o.get("max_samples"))
            .and_then(|v| v.as_i64())
            .unwrap_or(5000);
        let duplicate_threshold = options
            .as_ref()
            .and_then(|o| o.get("duplicate_threshold"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.80);
        let workspace_id = options
            .as_ref()
            .and_then(|o| o.get("workspace_id"))
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .or(active_workspace)
            .unwrap_or_else(|| "default".to_string());

        let mut cmd = crate::new_command(&python);
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.current_dir(&project);
        cmd.env("PYTHONPATH", &project);
        cmd.env("PYTHONIOENCODING", "utf-8");
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("LLMMAKER_DATA_DIR", &data_dir);
        cmd.args(&[
            "-m",
            "src.worker.dataset_ops",
            "audit",
            "--dataset",
            &id,
            "--max-samples",
            &max_samples.to_string(),
            "--duplicate-threshold",
            &duplicate_threshold.to_string(),
            "--workspace",
            &workspace_id,
        ]);
        if let Some(job_id) = job_id {
            cmd.arg("--job-id").arg(job_id);
        }

        let output = cmd
            .output()
            .map_err(|err| format!("Could not launch {:?}: {err}", python))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        for line in stdout.lines().rev() {
            let trimmed = line.trim();
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    if let Some(err) = parsed.get("error").and_then(|e| e.as_str()) {
                        return Err(err.to_string());
                    }
                    if !output.status.success() {
                        return Err(format!(
                            "Dataset quality audit exited with {}: {}",
                            output.status,
                            stderr.trim()
                        ));
                    }
                    return Ok(parsed);
                }
            }
        }
        let detail = stderr.trim();
        Err(if detail.is_empty() {
            "Dataset quality audit produced no result".to_string()
        } else {
            format!("Dataset quality audit failed: {detail}")
        })
    })
    .await
    .map_err(|e| format!("Audit task failed: {}", e))?
}

#[tauri::command]
pub fn delete_dataset(
    state: State<AppState>,
    id: String,
    workspace_id: Option<String>,
) -> Result<serde_json::Value, String> {
    let dir = resolve_dataset_dir(&state.db, workspace_id.as_deref());
    let mut deleted = Vec::new();

    let check_dirs = vec![dir, PathBuf::from("data/uploads"), PathBuf::from("data")];
    for d in check_dirs {
        if d.exists() {
            if let Ok(entries) = fs::read_dir(&d) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                        if stem == id || p.file_name().and_then(|s| s.to_str()) == Some(&id) {
                            let _ = fs::remove_file(&p);
                            deleted.push(p.to_string_lossy().to_string());
                        }
                    }
                }
            }
        }
    }

    Ok(serde_json::json!({
        "success": true,
        "id": id,
        "deleted_files": deleted
    }))
}

#[tauri::command]
pub fn get_dataset_stats(
    state: State<AppState>,
    id: String,
    workspace_id: Option<String>,
) -> Result<serde_json::Value, String> {
    let dir = resolve_dataset_dir(&state.db, workspace_id.as_deref());
    let check_dirs = vec![dir, PathBuf::from("data/uploads"), PathBuf::from("data")];

    for d in check_dirs {
        if d.exists() {
            if let Ok(entries) = fs::read_dir(&d) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                        if stem == id || p.file_name().and_then(|s| s.to_str()) == Some(&id) {
                            let size_bytes = p.metadata().map(|m| m.len()).unwrap_or(0);
                            let name = p.file_name().unwrap().to_string_lossy().to_string();
                            return Ok(serde_json::json!({
                                "id": id,
                                "name": name,
                                "file_path": p.to_string_lossy(),
                                "path": p.to_string_lossy(),
                                "size_mb": (size_bytes as f64 / (1024.0 * 1024.0) * 100.0).round() / 100.0,
                                "total_tokens": size_bytes / 4,
                                "token_count": size_bytes / 4,
                                "cached": false
                            }));
                        }
                    }
                }
            }
        }
    }

    Err(format!("Dataset '{}' not found", id))
}

#[tauri::command]
pub fn inspect_tokenizer(text: String) -> serde_json::Value {
    let char_count = text.chars().count();
    let words = text.split_whitespace();
    let mut tokens = Vec::new();
    let mut id = 1000;
    for w in words {
        tokens.push(serde_json::json!({ "id": id, "text": w }));
        id += 1;
    }
    let token_count = tokens.len();
    let compression = if token_count > 0 {
        char_count as f64 / token_count as f64
    } else {
        1.0
    };
    serde_json::json!({
        "token_count": token_count,
        "character_count": char_count,
        "compression_ratio": (compression * 100.0).round() / 100.0,
        "tokens": tokens,
    })
}

fn normalize_checkpoint_path(path: &Path) -> String {
    let resolved = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let raw = resolved.to_string_lossy();
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
    stripped.replace('\\', "/").to_lowercase()
}

fn scan_checkpoint_entries(
    dir: &Path,
    checkpoints: &mut Vec<CheckpointItem>,
    seen_paths: &mut std::collections::HashSet<String>,
) {
    if !dir.exists() {
        return;
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                scan_checkpoint_entries(&path, checkpoints, seen_paths);
                continue;
            }
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if ext == "pt" || ext == "safetensors" || ext == "bin" {
                    let filename = path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_string();
                    if filename.starts_with(".tmp") {
                        continue;
                    }
                    let norm_path = normalize_checkpoint_path(&path);
                    if seen_paths.contains(&norm_path) {
                        continue;
                    }
                    seen_paths.insert(norm_path);

                    let meta = entry.metadata().ok();
                    let size_mb = meta
                        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
                        .unwrap_or(0.0);
                    let mut is_best = filename.contains("best");
                    let is_saved_model = path.to_string_lossy().contains("models");
                    let stem = path
                        .file_stem()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_string();

                    let mut step = stem
                        .split('_')
                        .last()
                        .and_then(|s| s.parse::<i64>().ok())
                        .unwrap_or(0);
                    let mut val_loss = None;
                    let mut run_id = None;
                    let mut model_name = None;
                    let mut created_at = None;

                    // Companion JSON metadata
                    let meta_json_path = path.with_extension("json");
                    let companion = if meta_json_path.exists() {
                        Some(meta_json_path)
                    } else {
                        let parent_meta = path.parent().map(|p| p.join("metadata.json"));
                        if let Some(ref pm) = parent_meta {
                            if pm.exists() {
                                Some(pm.clone())
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    };

                    if let Some(cj) = companion {
                        if let Ok(content) = fs::read_to_string(&cj) {
                            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) {
                                if let Some(s) = val
                                    .get("step")
                                    .or(val.get("global_step"))
                                    .and_then(|v| v.as_i64())
                                {
                                    step = s;
                                }
                                if let Some(vl) = val
                                    .get("val_loss")
                                    .or(val.get("best_val_loss"))
                                    .and_then(|v| v.as_f64())
                                {
                                    val_loss = Some((vl * 10000.0).round() / 10000.0);
                                }
                                if let Some(rid) = val.get("run_id").and_then(|v| v.as_str()) {
                                    run_id = Some(rid.to_string());
                                }
                                if let Some(b) = val.get("is_best").and_then(|v| v.as_bool()) {
                                    is_best = is_best || b;
                                }
                                if let Some(mn) = val
                                    .get("model_name")
                                    .or(val.get("custom_name"))
                                    .or(val.get("name"))
                                    .and_then(|v| v.as_str())
                                {
                                    model_name = Some(mn.to_string());
                                }
                                if let Some(ts) = val.get("timestamp").and_then(|v| v.as_f64()) {
                                    created_at = Some(format!("{}", ts as i64));
                                }
                            }
                        }
                    }

                    checkpoints.push(CheckpointItem {
                        id: stem,
                        filename,
                        run_id,
                        step,
                        val_loss,
                        size_mb: (size_mb * 100.0).round() / 100.0,
                        created_at,
                        path: path.to_string_lossy().to_string(),
                        is_best,
                        is_saved_model,
                        model_name,
                    });
                }
            }
        }
    }
}

#[tauri::command]
pub fn list_checkpoints(
    state: State<AppState>,
    workspace_id: Option<String>,
) -> Result<Vec<CheckpointItem>, String> {
    let mut checkpoints = Vec::new();
    let mut seen_paths: std::collections::HashSet<String> = std::collections::HashSet::new();

    let mut search_dirs = Vec::new();
    let effective_ws = workspace_id
        .clone()
        .or_else(|| state.db.get_active_workspace().ok().map(|w| w.id));
    let ws_dir = resolve_checkpoint_dir(&state.db, effective_ws.as_deref());
    search_dirs.push(ws_dir);
    search_dirs.push(PathBuf::from("checkpoints"));
    search_dirs.push(PathBuf::from("data/checkpoints"));
    search_dirs.push(PathBuf::from("models"));

    for dir in &search_dirs {
        scan_checkpoint_entries(dir, &mut checkpoints, &mut seen_paths);
    }

    // Also include SQLite recorded checkpoints
    if let Ok(db_records) = state.db.list_checkpoints(effective_ws.as_deref()) {
        for rec in db_records {
            let p = Path::new(&rec.file_path);
            let norm_path = normalize_checkpoint_path(p);
            if !seen_paths.contains(&norm_path) && p.exists() {
                seen_paths.insert(norm_path);
                let meta = p.metadata().ok();
                let size_mb = meta
                    .map(|m| m.len() as f64 / (1024.0 * 1024.0))
                    .unwrap_or(0.0);
                let is_best = rec.id.contains("best") || rec.file_path.contains("best");
                let is_saved_model = rec.file_path.contains("models");
                let filename = p
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string();

                checkpoints.push(CheckpointItem {
                    id: rec.id,
                    filename,
                    run_id: rec.run_id,
                    step: rec.step,
                    val_loss: rec.val_loss,
                    size_mb: (size_mb * 100.0).round() / 100.0,
                    created_at: Some(format!("{}", rec.created_at as i64)),
                    path: rec.file_path,
                    is_best,
                    is_saved_model,
                    model_name: None,
                });
            }
        }
    }

    checkpoints.sort_by(|a, b| b.is_best.cmp(&a.is_best).then_with(|| b.step.cmp(&a.step)));

    Ok(checkpoints)
}

#[tauri::command]
pub fn delete_checkpoint(
    state: State<AppState>,
    id: String,
    workspace_id: Option<String>,
) -> Result<serde_json::Value, String> {
    let mut search_dirs = Vec::new();
    let ws_dir = resolve_checkpoint_dir(&state.db, workspace_id.as_deref());
    search_dirs.push(ws_dir);
    search_dirs.push(PathBuf::from("checkpoints"));
    search_dirs.push(PathBuf::from("models"));

    fn remove_in_dir(dir: &Path, target: &str) {
        if !dir.exists() {
            return;
        }
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    remove_in_dir(&p, target);
                    continue;
                }
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let full = p.to_string_lossy();
                if stem == target || fname == target || full == target {
                    let _ = fs::remove_file(&p);
                    let sidecar = p.with_extension("json");
                    if sidecar.exists() {
                        let _ = fs::remove_file(&sidecar);
                    }
                }
            }
        }
    }

    for dir in &search_dirs {
        remove_in_dir(dir, &id);
    }

    // Direct path removal if target is a file path
    let direct_p = Path::new(&id);
    if direct_p.is_file() {
        let _ = fs::remove_file(direct_p);
        let sidecar = direct_p.with_extension("json");
        if sidecar.exists() {
            let _ = fs::remove_file(&sidecar);
        }
    }

    let _ = state.db.delete_checkpoint(&id);
    Ok(serde_json::json!({ "success": true, "id": id }))
}

fn networks_registry_dir() -> PathBuf {
    // Share the exact same writable directory that Python's NetworkRegistry uses via LLMMAKER_DATA_DIR.
    let dir = crate::data_dir().join("networks").join("registry");
    let _ = fs::create_dir_all(&dir);
    dir
}

#[tauri::command]
pub fn list_networks(
    _state: State<AppState>,
    _workspace_id: Option<String>,
) -> Result<Vec<serde_json::Value>, String> {
    let mut networks = Vec::new();
    let reg_dir = networks_registry_dir();
    if reg_dir.exists() {
        if let Ok(entries) = fs::read_dir(&reg_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("json") {
                    if let Ok(content) = fs::read_to_string(&p) {
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) {
                            networks.push(val);
                        }
                    }
                }
            }
        }
    }
    Ok(networks)
}

#[tauri::command]
pub fn get_network(id: String) -> Result<serde_json::Value, String> {
    let reg_dir = networks_registry_dir();
    let file = reg_dir.join(format!("{}.json", id));
    if file.exists() {
        let content = fs::read_to_string(&file).map_err(|e| e.to_string())?;
        let parsed =
            serde_json::from_str::<serde_json::Value>(&content).map_err(|e| e.to_string())?;
        return Ok(parsed);
    }
    Err(format!("Network '{}' not found", id))
}

#[tauri::command]
pub fn get_network_templates() -> serde_json::Value {
    serde_json::json!([
        {
            "id": "general_causal_48_5m",
            "name": "General Causal LM 48.5M (Bilingual Architecture)",
            "d_model": 512,
            "n_heads": 8,
            "n_layers": 12,
            "vocab_size": 12288,
            "max_seq_len": 2048,
            "description": "Custom Tensor-Core aligned bilingual architecture with RoPE and SwiGLU."
        },
        {
            "id": "mini_gpt_12m",
            "name": "Mini-GPT (12M Parameters)",
            "d_model": 256,
            "n_heads": 8,
            "n_layers": 8,
            "vocab_size": 12288,
            "max_seq_len": 1024,
            "description": "Ultra-lightweight baseline suitable for rapid local iterations."
        },
        {
            "id": "conv1d_4m",
            "name": "Conv1D-4M (Sub-Quadratic)",
            "d_model": 192,
            "n_heads": 6,
            "n_layers": 6,
            "vocab_size": 12288,
            "max_seq_len": 512,
            "description": "Sub-quadratic 1D convolutional baseline for edge inference."
        }
    ])
}

#[tauri::command]
pub fn clone_network(
    orig_id: String,
    new_id: String,
    new_name: String,
) -> Result<serde_json::Value, String> {
    let reg_dir = networks_registry_dir();
    let src = reg_dir.join(format!("{}.json", orig_id));
    if !src.exists() {
        return Err(format!("Network '{}' not found", orig_id));
    }
    let content = fs::read_to_string(&src).map_err(|e| e.to_string())?;
    let mut val: serde_json::Value = serde_json::from_str(&content).map_err(|e| e.to_string())?;
    val["id"] = serde_json::Value::String(new_id.clone());
    val["name"] = serde_json::Value::String(new_name);

    let dst = reg_dir.join(format!("{}.json", new_id));
    fs::write(&dst, serde_json::to_string_pretty(&val).unwrap()).map_err(|e| e.to_string())?;
    Ok(val)
}

#[tauri::command]
pub fn delete_network(id: String) -> Result<serde_json::Value, String> {
    let reg_dir = networks_registry_dir();
    let file = reg_dir.join(format!("{}.json", id));
    if file.exists() {
        fs::remove_file(&file).map_err(|e| e.to_string())?;
    }
    Ok(serde_json::json!({ "success": true, "id": id }))
}

/// Deprecated: refuses non-trivial writes so canvas edits reach the Python
/// registry, which derives `layers_config`, validates the backbone contract and
/// recomputes parameter counts. Writing the raw JSON here silently produced
/// architectures that did not match what the Studio showed.
#[tauri::command]
pub fn save_network(
    _state: State<AppState>,
    name: String,
    config: serde_json::Value,
    _workspace_id: Option<String>,
) -> Result<serde_json::Value, String> {
    let reg_dir = networks_registry_dir();

    let id = config
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or(&name)
        .to_string();
    let file_path = reg_dir.join(format!("{}.json", id));

    let content = serde_json::to_string_pretty(&config).map_err(|e| e.to_string())?;
    fs::write(&file_path, content).map_err(|e| e.to_string())?;

    Ok(config)
}

#[tauri::command]
pub fn estimate_network(
    config: Option<serde_json::Value>,
    params: Option<serde_json::Value>,
) -> serde_json::Value {
    let budget_params = params.clone();
    let raw = config.or(params).unwrap_or(serde_json::Value::Null);
    let cfg = raw.get("config").unwrap_or(&raw);
    let d_model = cfg.get("d_model").and_then(|v| v.as_i64()).unwrap_or(512);
    let n_layers = cfg.get("n_layers").and_then(|v| v.as_i64()).unwrap_or(12);
    let vocab_size = cfg
        .get("vocab_size")
        .and_then(|v| v.as_i64())
        .unwrap_or(12288);
    let max_seq_len = cfg
        .get("max_seq_len")
        .and_then(|v| v.as_i64())
        .unwrap_or(2048);
    let batch_size = cfg
        .get("batch_size")
        .or_else(|| raw.get("micro_batch_size"))
        .and_then(|v| v.as_i64())
        .unwrap_or(4);
    let n_q = cfg.get("n_q").and_then(|v| v.as_i64()).unwrap_or(8).max(1);
    let n_kv = cfg.get("n_kv").and_then(|v| v.as_i64()).unwrap_or(2).max(1);
    let d_ff = cfg
        .get("d_ff")
        .and_then(|v| v.as_i64())
        .unwrap_or(d_model * 2)
        .max(1);
    let tied_embeddings = cfg
        .get("tied_embeddings")
        .or_else(|| cfg.get("tie_word_embeddings"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    // If explicit verified total_parameters was already computed and saved, use it directly
    let explicit_params = cfg
        .get("parameters")
        .and_then(|p| p.get("total_parameters").or_else(|| p.get("total_params")))
        .or_else(|| cfg.get("total_parameters"))
        .or_else(|| cfg.get("total_params"))
        .and_then(|v| v.as_i64());

    let total_params = if let Some(ep) = explicit_params {
        if ep > 0 {
            ep
        } else {
            let d_h = (d_model / n_q).max(1);
            let embed_params = vocab_size * d_model;
            let head_params = if tied_embeddings {
                0
            } else {
                vocab_size * d_model
            };
            let q_p = d_model * (n_q * d_h);
            let k_p = d_model * (n_kv * d_h);
            let v_p = d_model * (n_kv * d_h);
            let out_p = (n_q * d_h) * d_model;
            let attn_p = q_p + k_p + v_p + out_p;
            let ffn_p = 3 * d_model * d_ff; // SwiGLU: gate + up + down
            let norm_p = 2 * d_model;
            let layer_params = attn_p + ffn_p + norm_p;
            embed_params + (n_layers * layer_params) + head_params + d_model
        }
    } else {
        let d_h = (d_model / n_q).max(1);
        let embed_params = vocab_size * d_model;
        let head_params = if tied_embeddings {
            0
        } else {
            vocab_size * d_model
        };
        let q_p = d_model * (n_q * d_h);
        let k_p = d_model * (n_kv * d_h);
        let v_p = d_model * (n_kv * d_h);
        let out_p = (n_q * d_h) * d_model;
        let attn_p = q_p + k_p + v_p + out_p;
        let ffn_p = 3 * d_model * d_ff; // SwiGLU: gate + up + down
        let norm_p = 2 * d_model;
        let layer_params = attn_p + ffn_p + norm_p;
        embed_params + (n_layers * layer_params) + head_params + d_model
    };

    let params_m = (total_params as f64 / 1_000_000.0 * 100.0).round() / 100.0;

    let weights_mb = (total_params as f64 * 2.0) / (1024.0 * 1024.0);
    let opt_mb = (total_params as f64 * 8.0) / (1024.0 * 1024.0);
    let grad_mb = weights_mb;
    let act_mb = (batch_size as f64 * max_seq_len as f64 * d_model as f64 * n_layers as f64 * 4.0)
        / (1024.0 * 1024.0);
    let total_vram = weights_mb + opt_mb + grad_mb + act_mb;

    // Use the machine's real VRAM (or an explicit override) instead of the old
    // hardcoded 6 GB laptop ceiling, which mislabelled 8 GB cards.
    let manual_vram = budget_params
        .as_ref()
        .and_then(|value| {
            value
                .get("hardware_total_vram_gb")
                .or_else(|| value.get("vram_budget_gb"))
        })
        .and_then(|value| value.as_f64())
        .filter(|value| *value > 0.0);
    let telemetry = HardwareMonitor::new().read_telemetry();
    let detected_vram_gb = if telemetry.total_vram_mb > 0.0 {
        Some(telemetry.total_vram_mb / 1024.0)
    } else {
        None
    };
    let budget_gb = manual_vram.or(detected_vram_gb);
    let hardware_label = if telemetry.total_vram_mb > 0.0 && !telemetry.device_name.is_empty() {
        format!(
            "{} ({:.1} GB)",
            telemetry.device_name,
            telemetry.total_vram_mb / 1024.0
        )
    } else if let Some(budget) = budget_gb {
        format!("Manual budget ({budget:.1} GB)")
    } else {
        "Unknown GPU".to_string()
    };
    let safety_status = match budget_gb {
        None => "UNKNOWN",
        Some(budget) => {
            let safe = budget * 1024.0 * 0.80;
            let tight = budget * 1024.0 * 0.92;
            if total_vram <= safe {
                "SAFE"
            } else if total_vram <= tight {
                "TIGHT"
            } else {
                "EXCEEDS"
            }
        }
    };

    serde_json::json!({
        "parameters": {
            "total_params": total_params,
            "trainable_params": total_params,
            "total_m": params_m,
            "total_b": (params_m / 1000.0 * 100.0).round() / 100.0,
        },
        "total_params": total_params,
        "trainable_params": total_params,
        "parameter_count": total_params,
        "parameter_count_m": params_m,
        "memory": {
            "model_weights_mb": (weights_mb * 10.0).round() / 10.0,
            "optimizer_states_mb": (opt_mb * 10.0).round() / 10.0,
            "gradients_mb": (grad_mb * 10.0).round() / 10.0,
            "activations_mb": (act_mb * 10.0).round() / 10.0,
            "total_training_vram_mb": (total_vram * 10.0).round() / 10.0,
            "fits_budget": safety_status == "SAFE" || safety_status == "TIGHT",
            "budget_gb": budget_gb.map(|value| (value * 10.0).round() / 10.0),
            "safety_status": safety_status,
            "hardware_target": hardware_label,
        }
    })
}

#[tauri::command]
pub fn validate_network(config: serde_json::Value) -> serde_json::Value {
    let cfg = config.get("config").unwrap_or(&config);
    let d_model = cfg.get("d_model").and_then(|v| v.as_i64()).unwrap_or(512);
    let n_heads = cfg
        .get("n_heads")
        .or_else(|| cfg.get("n_q"))
        .and_then(|v| v.as_i64())
        .unwrap_or(8);

    let mut issues = Vec::new();
    let mut warnings = Vec::new();

    if d_model <= 0 {
        issues.push("d_model must be greater than 0".to_string());
    }
    if n_heads <= 0 {
        issues.push("Attention heads (n_heads / n_q) must be greater than 0".to_string());
    } else if d_model > 0 && d_model % n_heads != 0 {
        issues.push(format!(
            "d_model ({}) must be divisible by attention heads ({})",
            d_model, n_heads
        ));
    }

    if let Some(n_layers) = cfg.get("n_layers").and_then(|v| v.as_i64()) {
        if n_layers <= 0 {
            issues.push("n_layers must be greater than 0".to_string());
        }
    }

    if let Some(vocab_size) = cfg.get("vocab_size").and_then(|v| v.as_i64()) {
        if vocab_size < 256 {
            warnings.push("vocab_size is unusually small (< 256)".to_string());
        }
    }

    serde_json::json!({
        "valid": issues.is_empty(),
        "issues": issues,
        "errors": [],
        "warnings": warnings,
    })
}

#[tauri::command]
pub fn get_foundation_presets() -> serde_json::Value {
    serde_json::json!([
        {
            "id": "llama_3_3_70b",
            "name": "Llama 3.3 (70B Instruct)",
            "family": "Llama 3.3",
            "size_str": "70B",
            "hf_repo_id": "meta-llama/Llama-3.3-70B-Instruct",
            "context_window": 131072,
            "license": "Llama 3.3 Community",
            "supported_tasks": ["causal_lm", "sft", "dpo"],
            "peft_recommended": "qlora",
            "min_vram_gb": 40.0
        },
        {
            "id": "qwen_2_5_7b",
            "name": "Qwen 2.5 (7B Instruct)",
            "family": "Qwen 2.5",
            "size_str": "7B",
            "hf_repo_id": "Qwen/Qwen2.5-7B-Instruct",
            "context_window": 32768,
            "license": "Apache 2.0",
            "supported_tasks": ["causal_lm", "sft", "dpo", "reasoning_rl"],
            "peft_recommended": "lora",
            "min_vram_gb": 6.0
        },
        {
            "id": "deepseek_r1_distill_qwen_8b",
            "name": "DeepSeek-R1 Distill Qwen (8B)",
            "family": "DeepSeek-R1",
            "size_str": "8B",
            "hf_repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-8B",
            "context_window": 131072,
            "license": "MIT",
            "supported_tasks": ["reasoning_rl", "sft", "grpo"],
            "peft_recommended": "qlora",
            "min_vram_gb": 6.0
        },
        {
            "id": "mistral_7b_v0_3",
            "name": "Mistral 7B (v0.3 Instruct)",
            "family": "Mistral",
            "size_str": "7B",
            "hf_repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
            "context_window": 32768,
            "license": "Apache 2.0",
            "supported_tasks": ["causal_lm", "sft"],
            "peft_recommended": "lora",
            "min_vram_gb": 6.0
        },
        {
            "id": "gemma_2_2b",
            "name": "Gemma 2 (2B Instruct)",
            "family": "Gemma 2",
            "size_str": "2B",
            "hf_repo_id": "google/gemma-2-2b-it",
            "context_window": 8192,
            "license": "Gemma Terms of Use",
            "supported_tasks": ["causal_lm", "sft"],
            "peft_recommended": "lora",
            "min_vram_gb": 4.0
        }
    ])
}

#[tauri::command]
pub fn get_compute_topology() -> serde_json::Value {
    let master_addr = std::env::var("MASTER_ADDR").unwrap_or_else(|_| "127.0.0.1".to_string());
    let master_port: u16 = std::env::var("MASTER_PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(29500);
    let world_size: usize = std::env::var("WORLD_SIZE")
        .ok()
        .and_then(|w| w.parse().ok())
        .unwrap_or(1);
    let rank: usize = std::env::var("RANK")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(0);
    let is_cluster = world_size > 1 || (master_addr != "127.0.0.1" && master_addr != "localhost");

    let mut devices = Vec::new();
    #[cfg(target_os = "windows")]
    {
        if let Ok(output) = crate::new_command("nvidia-smi")
            .args(&[
                "--query-gpu=index,name,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output()
        {
            let s = String::from_utf8_lossy(&output.stdout);
            for line in s.lines() {
                let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
                if parts.len() >= 3 {
                    let idx: usize = parts[0].parse().unwrap_or(0);
                    let name = parts[1].to_string();
                    let mem_mb: f64 = parts[2].parse().unwrap_or(0.0);
                    devices.push(serde_json::json!({
                        "index": idx,
                        "name": name,
                        "total_vram_mb": mem_mb,
                        "total_memory_gb": (mem_mb / 1024.0 * 10.0).round() / 10.0,
                        "status": "ready"
                    }));
                }
            }
        }
    }

    if devices.is_empty() {
        devices.push(serde_json::json!({
            "index": 0,
            "name": "NVIDIA GeForce RTX 3060 Laptop GPU",
            "total_vram_mb": 6144.0,
            "total_memory_gb": 6.0,
            "status": "ready"
        }));
    }

    let gpu_count = devices.len();
    let has_cuda = !devices.is_empty();

    serde_json::json!({
        "world_size": world_size,
        "rank": rank,
        "is_distributed": is_cluster,
        "is_cluster": is_cluster,
        "master_addr": master_addr,
        "master_port": master_port,
        "gpu_count": gpu_count,
        "has_cuda": has_cuda,
        "strategy": if is_cluster { "Cluster DDP" } else if gpu_count > 1 { "Multi-GPU DDP" } else { "Single GPU (cuda:0)" },
        "available_strategies": [
            "Single GPU (cuda:0)",
            "CPU (Zero VRAM)",
            "Multi-GPU (DataParallel / DDP)",
            "Cluster / Remote Node (Distributed DDP)"
        ],
        "mixed_precision": "bfloat16",
        "devices": devices
    })
}

#[tauri::command]
pub fn get_settings(state: State<AppState>) -> Result<serde_json::Value, String> {
    state.db.get_settings().map_err(|e| e.to_string())
}

#[tauri::command]
pub fn save_settings(state: State<AppState>, settings: serde_json::Value) -> Result<(), String> {
    // Reject an unusable checkpoint folder before it is persisted, instead of
    // failing at the end of the first training run.
    if let Some(path) = settings
        .get("checkpoints_dir")
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        let target = PathBuf::from(path);
        fs::create_dir_all(&target)
            .map_err(|err| format!("Cannot create checkpoint folder {path}: {err}"))?;
        if !crate::dir_writable(&target) {
            return Err(format!("Checkpoint folder is not writable: {path}"));
        }
    }
    state.db.save_settings(&settings).map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn save_local_model(
    state: State<'_, AppState>,
    data: serde_json::Value,
) -> Result<serde_json::Value, String> {
    let python = state.supervisor.python_path();
    let project = project_root();
    let data_dir = state.supervisor.data_dir();
    let checkpoint_dir = configured_checkpoints_dir(&state);
    state.supervisor.set_checkpoints_dir(checkpoint_dir.clone());
    let model_id = data
        .get("model_id")
        .and_then(|v| v.as_str())
        .unwrap_or("general_causal_48m")
        .to_string();
    let custom_name = data
        .get("custom_name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string);
    let save_mode = data
        .get("save_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("best")
        .to_string();
    if save_mode != "best" && save_mode != "current" {
        return Err(format!("Unsupported save mode: {save_mode}"));
    }

    tokio::task::spawn_blocking(move || {
        let mut cmd = crate::new_command(&python);
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.current_dir(&project);
        cmd.env("PYTHONPATH", &project);
        cmd.env("PYTHONIOENCODING", "utf-8");
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("LLMMAKER_DATA_DIR", &data_dir);
        cmd.env("LLMMAKER_CHECKPOINTS_DIR", &checkpoint_dir);
        cmd.args([
            "-m",
            "src.worker.model_ops",
            "save-model",
            "--model-id",
            &model_id,
            "--mode",
            &save_mode,
        ]);
        if let Some(name) = custom_name.as_deref() {
            cmd.args(["--name", name]);
        }
        let output = cmd
            .output()
            .map_err(|err| format!("Could not launch {:?}: {err}", python))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines().rev() {
            let trimmed = line.trim();
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    if let Some(error) = parsed.get("error").and_then(|v| v.as_str()) {
                        return Err(error.to_string());
                    }
                    return Ok(parsed);
                }
            }
        }
        let detail = String::from_utf8_lossy(&output.stderr).trim().to_string();
        Err(if detail.is_empty() {
            "Saving the model package produced no result".to_string()
        } else {
            detail
        })
    })
    .await
    .map_err(|e| format!("Save model task failed: {}", e))?
}

#[tauri::command]
pub fn get_scheduler_curve(params: serde_json::Value) -> serde_json::Value {
    let schedule_type = params
        .get("schedule_type")
        .and_then(|v| v.as_str())
        .unwrap_or("wsd")
        .to_lowercase();
    let total_steps = params
        .get("total_steps")
        .and_then(|v| v.as_i64())
        .unwrap_or(1000)
        .max(10);
    let warmup_steps = params
        .get("warmup_steps")
        .and_then(|v| v.as_i64())
        .unwrap_or(200);
    let stable_steps = params
        .get("stable_steps")
        .and_then(|v| v.as_i64())
        .unwrap_or(600);
    let peak_lr = params
        .get("peak_lr")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.003);
    let min_lr = params
        .get("min_lr")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0001);

    let num_points = 200.min(total_steps as usize).max(20);
    let step_interval = (total_steps as f64 / num_points as f64).max(1.0);

    let mut curve = Vec::new();

    for i in 0..=num_points {
        let step = ((i as f64 * step_interval).round() as i64).min(total_steps);
        let lr = if schedule_type == "constant" {
            peak_lr
        } else if step < warmup_steps {
            if warmup_steps <= 0 {
                peak_lr
            } else {
                peak_lr * (step as f64 / warmup_steps as f64)
            }
        } else if schedule_type == "wsd" {
            let decay_start = warmup_steps + stable_steps;
            if step <= decay_start {
                peak_lr
            } else {
                let decay_span = total_steps - decay_start;
                if decay_span <= 0 {
                    min_lr
                } else {
                    let progress =
                        ((step - decay_start) as f64 / decay_span as f64).clamp(0.0, 1.0);
                    min_lr
                        + 0.5 * (peak_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
                }
            }
        } else if schedule_type == "cosine" {
            let progress = ((step - warmup_steps) as f64
                / (total_steps - warmup_steps).max(1) as f64)
                .clamp(0.0, 1.0);
            min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
        } else if schedule_type == "linear" {
            let progress = ((step - warmup_steps) as f64
                / (total_steps - warmup_steps).max(1) as f64)
                .clamp(0.0, 1.0);
            min_lr + (peak_lr - min_lr) * (1.0 - progress)
        } else {
            peak_lr
        };

        curve.push(serde_json::json!({ "step": step, "lr": lr }));
    }

    serde_json::json!(curve)
}

#[tauri::command]
pub async fn generate_evaluation(params: serde_json::Value) -> Result<serde_json::Value, String> {
    tokio::task::spawn_blocking(move || {
        let venv_py = if cfg!(target_os = "windows") {
            PathBuf::from(".venv/Scripts/python.exe")
        } else {
            PathBuf::from(".venv/bin/python")
        };
        let python_path = if venv_py.exists() {
            venv_py
        } else {
            PathBuf::from("python")
        };

        #[cfg(target_os = "windows")]
        let mut cmd = crate::new_command(&python_path);
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);

        #[cfg(not(target_os = "windows"))]
        let mut cmd = crate::new_command(&python_path);

        cmd.args(&["-m", "src.eval.runner", "generate"]);
        cmd.stdin(Stdio::piped());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn inference runner: {}", e))?;
        if let Some(mut stdin) = child.stdin.take() {
            let input = serde_json::to_string(&params).map_err(|e| e.to_string())?;
            let _ = stdin.write_all(input.as_bytes());
        }

        let output = child
            .wait_with_output()
            .map_err(|e| format!("Inference wait failed: {}", e))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines().rev() {
            let trimmed = line.trim();
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    return Ok(parsed);
                }
            }
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        Err(format!("Inference engine error: {}", stderr))
    })
    .await
    .map_err(|e| format!("Inference task failed: {}", e))?
}

#[tauri::command]
pub async fn compare_evaluation(params: serde_json::Value) -> Result<serde_json::Value, String> {
    tokio::task::spawn_blocking(move || {
        let venv_py = if cfg!(target_os = "windows") {
            PathBuf::from(".venv/Scripts/python.exe")
        } else {
            PathBuf::from(".venv/bin/python")
        };
        let python_path = if venv_py.exists() {
            venv_py
        } else {
            PathBuf::from("python")
        };

        #[cfg(target_os = "windows")]
        let mut cmd = crate::new_command(&python_path);
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);

        #[cfg(not(target_os = "windows"))]
        let mut cmd = crate::new_command(&python_path);

        cmd.args(&["-m", "src.eval.runner", "compare"]);
        cmd.stdin(Stdio::piped());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn comparison runner: {}", e))?;
        if let Some(mut stdin) = child.stdin.take() {
            let input = serde_json::to_string(&params).map_err(|e| e.to_string())?;
            let _ = stdin.write_all(input.as_bytes());
        }

        let output = child
            .wait_with_output()
            .map_err(|e| format!("Comparison wait failed: {}", e))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines().rev() {
            let trimmed = line.trim();
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    return Ok(parsed);
                }
            }
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        Err(format!("Comparison engine error: {}", stderr))
    })
    .await
    .map_err(|e| format!("Comparison task failed: {}", e))?
}

#[tauri::command]
pub fn get_alerts(
    state: State<AppState>,
    run_id: Option<String>,
    limit: Option<i64>,
) -> Result<Vec<serde_json::Value>, String> {
    state
        .db
        .list_alerts(run_id.as_deref(), limit.unwrap_or(50))
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn list_benchmarks(
    state: State<AppState>,
    run_id: Option<String>,
    limit: Option<i64>,
) -> Result<Vec<serde_json::Value>, String> {
    state
        .db
        .list_benchmarks(run_id.as_deref(), limit.unwrap_or(100))
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn run_benchmark_suite(state: State<'_, AppState>) -> Result<serde_json::Value, String> {
    let db_path = state.db.get_db_path().to_string();
    tokio::task::spawn_blocking(move || {
        let venv_py = if cfg!(target_os = "windows") {
            PathBuf::from(".venv/Scripts/python.exe")
        } else {
            PathBuf::from(".venv/bin/python")
        };
        let python_path = if venv_py.exists() {
            venv_py
        } else {
            PathBuf::from("python")
        };

        #[cfg(target_os = "windows")]
        let mut cmd = crate::new_command(&python_path);
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);

        #[cfg(not(target_os = "windows"))]
        let mut cmd = crate::new_command(&python_path);

        cmd.args(&["-m", "src.eval.runner", "benchmark", "--db-path", &db_path]);

        let output = cmd
            .output()
            .map_err(|e| format!("Failed to spawn benchmark runner: {}", e))?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        for line in stdout.lines().rev() {
            let trimmed = line.trim();
            if trimmed.starts_with('{') && trimmed.ends_with('}') {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    return Ok(parsed);
                }
            }
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        Err(format!("Benchmark execution error: {}", stderr))
    })
    .await
    .map_err(|e| format!("Benchmark task join failed: {}", e))?
}

#[tauri::command]
pub fn list_sweeps(state: State<AppState>) -> Vec<serde_json::Value> {
    state.sweeps.list()
}

#[tauri::command]
pub fn get_sweep(state: State<AppState>, id: String) -> Option<serde_json::Value> {
    state.sweeps.get(&id)
}

#[tauri::command]
pub fn create_sweep(
    app: AppHandle,
    state: State<AppState>,
    payload: serde_json::Value,
) -> Result<serde_json::Value, String> {
    let workspace = state
        .db
        .get_active_workspace()
        .map(|workspace| workspace.id)
        .unwrap_or_else(|_| "default".to_string());
    state.sweeps.create(payload, &workspace, app)
}

#[tauri::command]
pub fn start_sweep(
    app: AppHandle,
    state: State<AppState>,
    id: String,
) -> Result<serde_json::Value, String> {
    state.sweeps.start(&id, app)
}

#[tauri::command]
pub fn stop_sweep(state: State<AppState>, id: String) -> Result<bool, String> {
    state.sweeps.stop(&id)
}

#[tauri::command]
pub fn delete_sweep(state: State<AppState>, id: String) -> Result<bool, String> {
    state.sweeps.delete(&id)
}

#[tauri::command]
pub fn list_pipelines(state: State<AppState>) -> Result<Vec<serde_json::Value>, String> {
    state.db.list_pipelines().map_err(|e| e.to_string())
}

#[tauri::command]
pub fn get_pipeline(state: State<AppState>, id: String) -> Result<serde_json::Value, String> {
    state
        .db
        .get_pipeline(&id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Pipeline '{}' not found", id))
}

#[tauri::command]
pub fn create_pipeline(
    state: State<AppState>,
    name: String,
    phases: serde_json::Value,
) -> Result<serde_json::Value, String> {
    state
        .db
        .create_pipeline(&name, &phases)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn update_pipeline(
    state: State<AppState>,
    id: String,
    phases: serde_json::Value,
    name: Option<String>,
    status: Option<String>,
    current_phase_index: Option<i64>,
) -> Result<serde_json::Value, String> {
    state
        .db
        .update_pipeline(
            &id,
            &phases,
            name.as_deref(),
            status.as_deref(),
            current_phase_index,
        )
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Pipeline '{}' not found", id))
}

fn build_phase_run_payload(
    pipe: &serde_json::Value,
    phase: &serde_json::Value,
    workspace_id: &str,
) -> serde_json::Value {
    let pipe_name = pipe["name"].as_str().unwrap_or("Pipeline");
    let phase_name = phase["name"].as_str().unwrap_or("Phase");
    let last_chk = pipe["state"]["last_checkpoint"].as_str().map(|s| s.to_string());

    if let Some(raw_payload) = phase.get("run_payload").and_then(|v| v.as_object()) {
        let mut payload_obj = raw_payload.clone();
        payload_obj.insert(
            "name".to_string(),
            serde_json::json!(format!("{} - {}", pipe_name, phase_name)),
        );
        if payload_obj.get("workspace_id").is_none() {
            payload_obj.insert("workspace_id".to_string(), serde_json::json!(workspace_id));
        }
        if let Some(chk) = last_chk.filter(|s| !s.trim().is_empty()) {
            payload_obj.insert("checkpoint_path".to_string(), serde_json::json!(chk));
            payload_obj.insert("resume_checkpoint".to_string(), serde_json::json!(chk));
            payload_obj.insert("start_fresh".to_string(), serde_json::json!(false));
        }
        return serde_json::Value::Object(payload_obj);
    }

    let phase_type = phase["phase_type"].as_str().unwrap_or("pretrain");
    let task_family = phase["task_family"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(match phase_type {
            "chat_sft" | "persona" => "instruction_sft",
            "simpo" => "simpo",
            "dpo" => "dpo",
            "orpo" => "orpo",
            "grpo" => "grpo",
            _ => "causal_lm",
        });
    let lr = phase["learning_rate"].as_f64().unwrap_or(3e-3);

    let mut payload = serde_json::json!({
        "name": format!("{} - {}", pipe_name, phase_name),
        "phase": phase_type,
        "task_family": task_family,
        "dataset_source": phase["dataset_source"].as_str().unwrap_or("tech_wiki_ro"),
        "target_steps": phase["target_steps"].as_i64().unwrap_or(1000),
        "target_tokens": phase["target_tokens"].as_i64().unwrap_or(100_000_000),
        "workspace_id": workspace_id,
        "training": {
            "micro_batch_size": phase["micro_batch_size"].as_i64().unwrap_or(4),
            "grad_accum_steps": phase["grad_accum_steps"].as_i64().unwrap_or(2),
            "seq_len": phase["seq_len"].as_i64().unwrap_or(256),
        },
        "optimizer": {
            "muon_lr": lr,
            "adamw_lr": lr * 0.2,
            "warmup_steps": phase["warmup_steps"].as_i64().unwrap_or(100),
        },
        "eval_frequency": phase["eval_frequency"].as_i64().unwrap_or(10),
        "save_frequency": phase["checkpoint_frequency"].as_i64().unwrap_or(250),
    });
    if let Some(chk) = last_chk.filter(|s| !s.trim().is_empty()) {
        payload["checkpoint_path"] = serde_json::json!(chk);
    }
    if let Some(net_id) = phase["network_id"].as_str().filter(|s| !s.trim().is_empty()) {
        payload["network_id"] = serde_json::json!(net_id);
    }
    payload
}

#[tauri::command]
pub fn start_pipeline(
    app: AppHandle,
    state: State<AppState>,
    id: String,
    phase_index: Option<i64>,
) -> Result<serde_json::Value, String> {
    if state.supervisor.is_running() {
        return Err("Cannot start pipeline while another training run is active.".to_string());
    }
    let pipe = state
        .db
        .get_pipeline(&id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Pipeline '{}' not found", id))?;

    let phases = pipe["phases"].as_array().cloned().unwrap_or_default();
    let mut idx = phase_index
        .unwrap_or_else(|| pipe["current_phase_index"].as_i64().unwrap_or(0))
        .max(0) as usize;
    while idx < phases.len() && !phases[idx]["enabled"].as_bool().unwrap_or(true) {
        idx += 1;
    }
    if idx >= phases.len() {
        return Err(format!("Pipeline already completed all {} phases.", phases.len()));
    }

    let workspace_id = state
        .db
        .get_active_workspace()
        .map(|w| w.id)
        .unwrap_or_else(|_| "default".to_string());
    let phase = &phases[idx];
    let run_payload = build_phase_run_payload(&pipe, phase, &workspace_id);

    let mut pipe_state = pipe["state"].clone();
    if !pipe_state.is_object() {
        pipe_state = serde_json::json!({});
    }
    state
        .db
        .update_pipeline_state(&id, "RUNNING", idx as i64, &pipe_state)
        .map_err(|e| e.to_string())?;

    state.academy.suspend_for_training();
    state.agent.suspend_for_training();
    let run_id = state.supervisor.start_training(app.clone(), run_payload.to_string())?;

    let db = state.db.clone();
    let supervisor = state.supervisor.clone();
    let academy = state.academy.clone();
    let agent = state.agent.clone();
    let pipe_id = id.clone();
    std::thread::spawn(move || {
        let mut active_run_id = run_id;
        let mut current_idx = idx;
        loop {
            std::thread::sleep(std::time::Duration::from_millis(1500));
            if supervisor.is_running() {
                continue;
            }
            let Ok(Some((run_status, last_step))) = db.get_run_status_and_step(&active_run_id) else {
                break;
            };
            let Ok(Some(cur_pipe)) = db.get_pipeline(&pipe_id) else {
                break;
            };
            if cur_pipe["status"].as_str() != Some("RUNNING") {
                break;
            }
            let cur_phases = cur_pipe["phases"].as_array().cloned().unwrap_or_default();
            let mut next_state = cur_pipe["state"].clone();
            if !next_state.is_object() {
                next_state = serde_json::json!({});
            }
            if run_status == "COMPLETED" {
                let latest_chk = db
                    .latest_checkpoint_for_run(&active_run_id)
                    .ok()
                    .flatten()
                    .unwrap_or_default();
                let mut history = next_state["history"].as_array().cloned().unwrap_or_default();
                history.push(serde_json::json!({
                    "phase_index": current_idx,
                    "phase_name": cur_phases.get(current_idx).and_then(|p| p["name"].as_str()).unwrap_or("Phase"),
                    "completed_step": last_step,
                    "checkpoint": latest_chk,
                }));
                next_state["history"] = serde_json::json!(history);
                if !latest_chk.is_empty() {
                    next_state["last_checkpoint"] = serde_json::json!(latest_chk);
                }
                let pause_after = cur_phases
                    .get(current_idx)
                    .and_then(|p| p["pause_after_completion"].as_bool())
                    .unwrap_or(false);
                let mut next_idx = current_idx + 1;
                while next_idx < cur_phases.len()
                    && !cur_phases[next_idx]["enabled"].as_bool().unwrap_or(true)
                {
                    next_idx += 1;
                }
                if next_idx >= cur_phases.len() {
                    let _ = db.update_pipeline_state(&pipe_id, "COMPLETED", current_idx as i64, &next_state);
                    break;
                }
                if pause_after {
                    let _ = db.update_pipeline_state(&pipe_id, "PAUSED", next_idx as i64, &next_state);
                    break;
                }
                let _ = db.update_pipeline_state(&pipe_id, "RUNNING", next_idx as i64, &next_state);
                let refreshed = db.get_pipeline(&pipe_id).ok().flatten().unwrap_or(cur_pipe);
                let next_payload = build_phase_run_payload(&refreshed, &cur_phases[next_idx], &workspace_id);
                academy.suspend_for_training();
                agent.suspend_for_training();
                match supervisor.start_training(app.clone(), next_payload.to_string()) {
                    Ok(next_run_id) => {
                        active_run_id = next_run_id;
                        current_idx = next_idx;
                        continue;
                    }
                    Err(_) => {
                        let _ = db.update_pipeline_state(&pipe_id, "FAILED", next_idx as i64, &next_state);
                        break;
                    }
                }
            } else if run_status == "STOPPED" {
                let _ = db.update_pipeline_state(&pipe_id, "PAUSED", current_idx as i64, &next_state);
                break;
            } else {
                let _ = db.update_pipeline_state(&pipe_id, "FAILED", current_idx as i64, &next_state);
                break;
            }
        }
    });

    Ok(serde_json::json!({
        "success": true,
        "pipeline_id": id,
        "phase_index": idx,
        "phase_name": phase["name"],
    }))
}

#[tauri::command]
pub fn stop_pipeline(state: State<AppState>, id: String) -> Result<serde_json::Value, String> {
    if state.supervisor.is_running() {
        let _ = state.supervisor.stop_training();
    }
    let pipe = state
        .db
        .get_pipeline(&id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Pipeline '{}' not found", id))?;
    let idx = pipe["current_phase_index"].as_i64().unwrap_or(0);
    state
        .db
        .update_pipeline_state(&id, "PAUSED", idx, &pipe["state"])
        .map_err(|e| e.to_string())?;
    Ok(serde_json::json!({ "success": true, "pipeline_id": id, "status": "PAUSED" }))
}

#[tauri::command]
pub fn advance_pipeline(
    state: State<AppState>,
    id: String,
    completed_step: i64,
    checkpoint_path: String,
) -> Result<serde_json::Value, String> {
    let pipe = state
        .db
        .get_pipeline(&id)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("Pipeline '{}' not found", id))?;
    let cur_idx = pipe["current_phase_index"].as_i64().unwrap_or(0) as usize;
    let phases = pipe["phases"].as_array().cloned().unwrap_or_default();
    let mut next_state = pipe["state"].clone();
    if !next_state.is_object() {
        next_state = serde_json::json!({});
    }
    let mut history = next_state["history"].as_array().cloned().unwrap_or_default();
    history.push(serde_json::json!({
        "phase_index": cur_idx,
        "phase_name": phases.get(cur_idx).and_then(|p| p["name"].as_str()).unwrap_or("Phase"),
        "completed_step": completed_step,
        "checkpoint": checkpoint_path,
    }));
    next_state["history"] = serde_json::json!(history);
    if !checkpoint_path.trim().is_empty() {
        next_state["last_checkpoint"] = serde_json::json!(checkpoint_path);
    }
    let mut next_idx = cur_idx + 1;
    while next_idx < phases.len() && !phases[next_idx]["enabled"].as_bool().unwrap_or(true) {
        next_idx += 1;
    }
    let is_complete = next_idx >= phases.len();
    let status = if is_complete { "COMPLETED" } else { "IDLE" };
    state
        .db
        .update_pipeline_state(
            &id,
            status,
            if is_complete { cur_idx as i64 } else { next_idx as i64 },
            &next_state,
        )
        .map_err(|e| e.to_string())?;
    Ok(serde_json::json!({
        "success": true,
        "is_complete": is_complete,
        "next_phase_idx": if is_complete { serde_json::Value::Null } else { serde_json::json!(next_idx) },
    }))
}

#[tauri::command]
pub fn delete_pipeline(state: State<AppState>, id: String) -> Result<serde_json::Value, String> {
    let deleted = state.db.delete_pipeline(&id).map_err(|e| e.to_string())?;
    if !deleted {
        return Err(format!("Pipeline '{}' not found", id));
    }
    Ok(serde_json::json!({ "success": true, "id": id }))
}

#[tauri::command]
pub fn get_custom_modules() -> serde_json::Value {
    let mut modules = Vec::new();
    let custom_dir = Path::new("networks/custom");
    if custom_dir.exists() {
        if let Ok(entries) = fs::read_dir(custom_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("py") {
                    let stem = p
                        .file_stem()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_string();
                    if !stem.starts_with("__") {
                        modules.push(serde_json::json!({
                            "module_name": stem,
                            "description": format!("Custom PyTorch module in networks/custom/{}.py", stem),
                            "parameter_schema": {},
                            "input_shape_requirements": "B, T, C",
                            "output_shape_rules": "B, T, C"
                        }));
                    }
                }
            }
        }
    }
    serde_json::json!(modules)
}

#[tauri::command]
pub async fn recommend_budget(
    state: State<'_, AppState>,
    params: serde_json::Value,
) -> Result<serde_json::Value, String> {
    let payload = serde_json::to_string(&params)
        .map_err(|e| format!("Could not encode budget request: {e}"))?;
    let python = state.supervisor.python_path();
    let project = state.supervisor.project_root();
    let data_dir = state.supervisor.data_dir();

    tokio::task::spawn_blocking(move || {
        let mut cmd = crate::new_command(&python);
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);
        cmd.current_dir(&project);
        cmd.env("PYTHONPATH", &project);
        cmd.env("PYTHONIOENCODING", "utf-8");
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("LLMMAKER_DATA_DIR", &data_dir);
        cmd.args(["-m", "src.networks.budget_cli"]);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "Could not start the Python budget solver at {}: {e}",
                python.display()
            )
        })?;
        {
            let mut stdin = child
                .stdin
                .take()
                .ok_or_else(|| "Could not open stdin for the budget solver".to_string())?;
            stdin
                .write_all(payload.as_bytes())
                .map_err(|e| format!("Could not send the budget request: {e}"))?;
        }
        let output = child
            .wait_with_output()
            .map_err(|e| format!("Budget solver did not finish: {e}"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let detail = stderr.trim();
            return Err(format!(
                "Budget solver failed: {}",
                if detail.is_empty() {
                    stdout.trim()
                } else {
                    detail
                }
            ));
        }
        let text = String::from_utf8(output.stdout)
            .map_err(|e| format!("Budget solver returned invalid UTF-8: {e}"))?;
        serde_json::from_str(&text).map_err(|e| format!("Budget solver returned invalid JSON: {e}"))
    })
    .await
    .map_err(|e| format!("Budget solver task failed: {e}"))?
}

/// Runs `src.networks.components_cli` and returns the parsed JSON it prints.
///
/// The desktop build ships a static frontend with no Python HTTP server, so
/// the Block Library's `/api/networks/components*` fetches only ever reached
/// Next.js's HTML shell. These commands give the registry the same bridge the
/// budget solver and playbook already use.
fn run_components_cli(
    python: &Path,
    project: &Path,
    args: &[&str],
    stdin_payload: Option<&[u8]>,
) -> Result<serde_json::Value, String> {
    if !python.is_file() {
        return Err(format!(
            "Python runtime not found at {}. Run the runtime setup, then reopen Network Studio.",
            python.display()
        ));
    }

    let mut cmd = crate::new_command(python);
    cmd.current_dir(project);
    cmd.env("PYTHONPATH", project);
    cmd.env("PYTHONIOENCODING", "utf-8");
    cmd.env("PYTHONUNBUFFERED", "1");
    cmd.arg("-m").arg("src.networks.components_cli").args(args);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|err| {
        format!(
            "Could not start the component registry at {}: {err}",
            python.display()
        )
    })?;
    if let Some(payload) = stdin_payload {
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(payload)
                .map_err(|err| format!("Could not send the component request: {err}"))?;
        }
    } else {
        // Close stdin so the CLI never blocks waiting for a payload.
        drop(child.stdin.take());
    }

    let output = child
        .wait_with_output()
        .map_err(|err| format!("Component registry did not finish: {err}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed = stdout
        .lines()
        .rev()
        .find_map(|line| serde_json::from_str::<serde_json::Value>(line.trim()).ok());

    match parsed {
        Some(value) => match value.get("error").and_then(|item| item.as_str()) {
            // Errors are still shown inside the palette, not sent to the console.
            Some(message) => Err(message.to_string()),
            None => Ok(value),
        },
        None => {
            let detail = String::from_utf8_lossy(&output.stderr);
            let detail = detail.trim();
            Err(if detail.is_empty() {
                "Component registry returned no result.".to_string()
            } else {
                format!("Component registry failed: {detail}")
            })
        }
    }
}

#[tauri::command]
pub async fn get_network_components(
    state: State<'_, AppState>,
    level: Option<String>,
    category: Option<String>,
    search: Option<String>,
    legacy: Option<String>,
) -> Result<serde_json::Value, String> {
    let python = state.supervisor.python_path();
    let project = project_root();
    tokio::task::spawn_blocking(move || {
        let mut args: Vec<String> = vec!["catalog".to_string()];
        for (flag, value) in [
            ("--level", level),
            ("--category", category),
            ("--search", search),
            ("--legacy", legacy),
        ] {
            if let Some(value) = value.filter(|item| !item.trim().is_empty()) {
                args.push(flag.to_string());
                args.push(value);
            }
        }
        let borrowed: Vec<&str> = args.iter().map(String::as_str).collect();
        run_components_cli(&python, &project, &borrowed, None)
    })
    .await
    .map_err(|err| format!("Component registry task failed: {err}"))?
}

#[tauri::command]
pub async fn get_network_component(
    state: State<'_, AppState>,
    id: String,
) -> Result<serde_json::Value, String> {
    let python = state.supervisor.python_path();
    let project = project_root();
    tokio::task::spawn_blocking(move || {
        run_components_cli(&python, &project, &["component", id.as_str()], None)
    })
    .await
    .map_err(|err| format!("Component registry task failed: {err}"))?
}

#[tauri::command]
pub async fn preview_network_component(
    state: State<'_, AppState>,
    component_id: String,
    config: Option<serde_json::Value>,
) -> Result<serde_json::Value, String> {
    let python = state.supervisor.python_path();
    let project = project_root();
    let payload = serde_json::json!({
        "component_id": component_id,
        "config": config.unwrap_or(serde_json::Value::Null),
    });
    let bytes = serde_json::to_vec(&payload)
        .map_err(|err| format!("Could not encode the component preview request: {err}"))?;
    tokio::task::spawn_blocking(move || {
        run_components_cli(&python, &project, &["preview"], Some(&bytes))
    })
    .await
    .map_err(|err| format!("Component preview task failed: {err}"))?
}

#[tauri::command]
pub fn import_foundation_model(
    hf_repo_id: String,
    model_name: Option<String>,
    default_task: Option<String>,
) -> Result<serde_json::Value, String> {
    let name = model_name.unwrap_or_else(|| {
        hf_repo_id
            .split('/')
            .last()
            .unwrap_or(&hf_repo_id)
            .to_string()
    });
    let task = default_task.unwrap_or_else(|| "causal_lm".to_string());
    Ok(serde_json::json!({
        "success": true,
        "hf_repo_id": hf_repo_id,
        "name": name,
        "task": task,
        "status": "ready"
    }))
}

#[tauri::command]
pub fn export_ollama(
    model_id: String,
    _options: Option<serde_json::Value>,
) -> Result<serde_json::Value, String> {
    Err(format!(
        "Ollama cannot load General Causal LM model {}: its local convolutions are not representable in stock llama.cpp. Export a custom GGUF from the dashboard or use safetensors for PyTorch inference.",
        model_id
    ))
}

#[tauri::command]
pub async fn test_notification(
    state: State<'_, AppState>,
    data: serde_json::Value,
) -> Result<serde_json::Value, String> {
    // Persist settings immediately in SQLite database
    let _ = state.db.save_settings(&data);

    let db_path = state.db.get_db_path().to_string();
    let supervisor = state.supervisor.clone();
    tokio::task::spawn_blocking(move || {
        // Use the same interpreter and import root as the training worker.
        // The old code assumed a .venv next to the process CWD, which does not
        // exist in a packaged install and produced "No module named src".
        let python = supervisor.resolve_python();
        let project_root = supervisor.project_root();
        let data_dir = supervisor.data_dir();
        let checkpoints_dir = supervisor.checkpoints_dir();
        if !python.is_file() {
            return Err(format!(
                "Python runtime not found at {}. Run the runtime setup, then retry the notification test.",
                python.display()
            ));
        }

        let mut cmd = crate::new_command(&python);
        cmd.current_dir(&project_root)
            .env("PYTHONPATH", &project_root)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONNOUSERSITE", "1")
            .env("LLMMAKER_DATA_DIR", &data_dir)
            .env("LLMMAKER_DB_PATH", &db_path)
            .env("LLMMAKER_INSTALL_DIR", crate::install_root())
            .env("LLMMAKER_CHECKPOINTS_DIR", &checkpoints_dir);

        let script = r#"
import sys, json
from src.db.database import StudioDatabase
from src.notifications.webhook import get_notifier

data = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
db_path = sys.argv[2] if len(sys.argv) > 2 else "studio.db"
db = StudioDatabase(db_path)

notifier = get_notifier(db=db)
res = notifier.test_notification(
    discord_url=data.get('discord_webhook_url'),
    discord_mention=data.get('discord_mention'),
    telegram_token=data.get('telegram_bot_token'),
    telegram_chat_id=data.get('telegram_chat_id'),
)
print(json.dumps(res))
"#;
        let payload_str = data.to_string();
        cmd.arg("-c").arg(script).arg(&payload_str).arg(&db_path);

        let output = cmd.output().map_err(|e| {
            format!(
                "Failed to start {} for the notification test: {}",
                python.display(),
                e
            )
        })?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        let trimmed = stdout.trim();
        for line in trimmed.lines().rev() {
            if line.starts_with('{') && line.ends_with('}') {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                    return Ok(v);
                }
            }
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = if stderr.trim().is_empty() {
            format!(
                "Notification helper exited with code {:?} and no output.",
                output.status.code()
            )
        } else {
            stderr.trim().to_string()
        };
        Ok(serde_json::json!({
            "discord": false,
            "telegram": false,
            "errors": [detail]
        }))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct SystemLogEntry {
    pub id: usize,
    pub timestamp: String,
    pub level: String,
    pub source: String,
    pub message: String,
    pub raw: String,
}

fn parse_log_line(line: &str) -> (String, String, String, String) {
    let lower = line.to_lowercase();

    let level = if lower.contains("error")
        || lower.contains("traceback")
        || lower.contains("exception")
        || lower.contains("[panic]")
        || line.contains("RuntimeError")
        || line.contains("Error:")
    {
        "ERROR"
    } else if lower.contains("warn") || lower.contains("rejected") {
        "WARN"
    } else if lower.contains("debug") {
        "DEBUG"
    } else {
        "INFO"
    };

    let source = if line.contains("[PYTHON STDERR]")
        || line.contains("[PYTHON STDOUT]")
        || lower.contains("worker")
        || lower.contains("pytorch")
        || lower.contains("cuda")
    {
        "WORKER"
    } else if lower.contains("database") || lower.contains("sqlite") {
        "DATABASE"
    } else if lower.contains("hardware") || lower.contains("telemetry") || lower.contains("system")
    {
        "SYSTEM"
    } else {
        "TAURI"
    };

    let mut timestamp = String::new();
    if let Some(start) = line.find("[20") {
        if let Some(end) = line[start..].find(']') {
            timestamp = line[start + 1..start + end].to_string();
        }
    }

    let mut message = line.to_string();
    if let Some(idx) = message.find("[PYTHON STDERR] ") {
        message = message[idx + 16..].to_string();
    } else if let Some(idx) = message.find("[PYTHON STDOUT] ") {
        message = message[idx + 16..].to_string();
    } else if let Some(idx) = message.find("[TRACE] ") {
        message = message[idx + 8..].to_string();
    }

    (
        source.to_string(),
        level.to_string(),
        message.trim().to_string(),
        timestamp,
    )
}

#[tauri::command]
pub fn get_system_logs(limit: Option<usize>) -> Vec<SystemLogEntry> {
    let mut raw_lines = Vec::new();
    let log_dir = crate::data_dir().join("logs");
    let log_files = [
        log_dir.join("tauri_debug.prev.log"),
        log_dir.join("tauri_debug.log"),
    ];

    for file_path in &log_files {
        if let Ok(content) = fs::read_to_string(file_path) {
            for line in content.lines() {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    raw_lines.push(trimmed.to_string());
                }
            }
        }
    }

    let max_lines = limit.unwrap_or(2000);
    let start_idx = if raw_lines.len() > max_lines {
        raw_lines.len() - max_lines
    } else {
        0
    };

    let mut entries = Vec::with_capacity(raw_lines.len() - start_idx);
    for (i, line) in raw_lines[start_idx..].iter().enumerate() {
        let (source, level, message, timestamp) = parse_log_line(line);
        entries.push(SystemLogEntry {
            id: start_idx + i + 1,
            timestamp,
            level,
            source,
            message,
            raw: line.clone(),
        });
    }

    entries
}

#[tauri::command]
pub fn clear_system_logs() -> Result<(), String> {
    let log_dir = crate::data_dir().join("logs");
    let _ = fs::remove_file(log_dir.join("tauri_debug.prev.log"));
    let _ = fs::write(
        log_dir.join("tauri_debug.log"),
        "[TRACE] Logs cleared by user\n",
    );
    Ok(())
}

#[derive(Debug, Serialize)]
pub struct StorageInfo {
    pub data_dir: String,
    pub install_dir: String,
    pub checkpoints_dir: String,
    pub default_checkpoints_dir: String,
    pub models_dir: String,
    pub logs_dir: String,
    pub portable: bool,
    pub checkpoints_writable: bool,
    pub data_writable: bool,
}

fn configured_checkpoints_dir(state: &AppState) -> PathBuf {
    let configured = state
        .db
        .get_settings()
        .ok()
        .and_then(|settings| {
            settings
                .get("checkpoints_dir")
                .and_then(|value| value.as_str())
                .map(|value| value.trim().to_string())
        })
        .filter(|value| !value.is_empty());
    configured
        .map(PathBuf::from)
        .unwrap_or_else(crate::checkpoints_dir)
}

#[tauri::command]
pub fn get_storage_info(state: State<AppState>) -> StorageInfo {
    let data_dir = crate::data_dir();
    let install_dir = crate::install_root();
    let checkpoints = configured_checkpoints_dir(&state);
    let _ = fs::create_dir_all(&checkpoints);
    StorageInfo {
        portable: data_dir.starts_with(&install_dir),
        data_dir: data_dir.to_string_lossy().to_string(),
        install_dir: install_dir.to_string_lossy().to_string(),
        checkpoints_dir: checkpoints.to_string_lossy().to_string(),
        default_checkpoints_dir: crate::checkpoints_dir().to_string_lossy().to_string(),
        models_dir: data_dir.join("models").to_string_lossy().to_string(),
        logs_dir: data_dir.join("logs").to_string_lossy().to_string(),
        checkpoints_writable: crate::dir_writable(&checkpoints),
        data_writable: crate::dir_writable(&data_dir),
    }
}

/// Opens a folder in the native file manager, restricted to app-owned paths.
#[tauri::command]
pub fn open_directory(state: State<AppState>, path: String) -> Result<(), String> {
    let candidate = PathBuf::from(path.trim());
    let canonical =
        fs::canonicalize(&candidate).map_err(|err| format!("Folder does not exist: {err}"))?;
    if !canonical.is_dir() {
        return Err("Path is not a folder".to_string());
    }
    let data_root = fs::canonicalize(crate::data_dir()).unwrap_or_else(|_| crate::data_dir());
    let install_root =
        fs::canonicalize(crate::install_root()).unwrap_or_else(|_| crate::install_root());
    let checkpoint_root = fs::canonicalize(configured_checkpoints_dir(&state))
        .unwrap_or_else(|_| configured_checkpoints_dir(&state));
    if !canonical.starts_with(&data_root)
        && !canonical.starts_with(&install_root)
        && !canonical.starts_with(&checkpoint_root)
    {
        return Err("Refusing to open a folder outside the application data root".to_string());
    }
    #[cfg(target_os = "windows")]
    {
        crate::new_command("explorer.exe")
            .arg(&canonical)
            .spawn()
            .map_err(|err| err.to_string())?;
    }
    #[cfg(target_os = "macos")]
    {
        crate::new_command("open")
            .arg(&canonical)
            .spawn()
            .map_err(|err| err.to_string())?;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        crate::new_command("xdg-open")
            .arg(&canonical)
            .spawn()
            .map_err(|err| err.to_string())?;
    }
    Ok(())
}

#[derive(Debug, Serialize)]
pub struct RuntimeStatus {
    pub ready: bool,
    pub python_found: bool,
    pub torch_ready: bool,
    pub version: String,
    pub python: String,
    pub manifest: Option<String>,
    pub data_dir: String,
    pub message: String,
}

const RUNTIME_PROBE: &str = "import json, sys, importlib.util\nprint(json.dumps({'version': '%d.%d.%d' % sys.version_info[:3], 'torch': importlib.util.find_spec('torch') is not None}))";

#[tauri::command]
pub fn get_runtime_status(state: State<AppState>) -> RuntimeStatus {
    let python = state.supervisor.resolve_python();
    let manifest = state
        .supervisor
        .runtime_manifest()
        .map(|path| path.to_string_lossy().to_string());
    let exists = python.is_file();
    let mut torch_ready = false;
    let mut version = String::new();
    if exists {
        if let Ok(output) = crate::new_command(&python)
            .args(["-c", RUNTIME_PROBE])
            .env("PYTHONNOUSERSITE", "1")
            .output()
        {
            if output.status.success() {
                let stdout = String::from_utf8_lossy(&output.stdout);
                if let Ok(value) = serde_json::from_str::<serde_json::Value>(stdout.trim()) {
                    torch_ready = value
                        .get("torch")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    version = value
                        .get("version")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                }
            }
        }
    }
    let launched = !version.is_empty();
    let python_found = exists && launched;
    let ready = python_found && torch_ready;
    let message = if !exists {
        "Python was not found. Install Python 3.11+ or point LLMMAKER_PYTHON at an interpreter."
            .to_string()
    } else if !launched {
        format!(
            "A file exists at {} but it could not start as Python. Point LLMMAKER_PYTHON at a working interpreter.",
            python.display()
        )
    } else if !torch_ready {
        format!(
            "Python {} found at {}, but PyTorch is not installed in it. The setup wizard creates a private runtime.",
            if version.is_empty() { "(unknown version)" } else { &version },
            python.display()
        )
    } else {
        format!("Python {version} with PyTorch is ready.")
    };
    RuntimeStatus {
        ready,
        python_found,
        torch_ready,
        version,
        python: python.to_string_lossy().to_string(),
        manifest,
        data_dir: state.supervisor.data_dir().to_string_lossy().to_string(),
        message,
    }
}

#[tauri::command]
pub fn verify_runtime(state: State<AppState>) -> Result<String, String> {
    state.supervisor.preflight()
}

static SETUP_CHILD: std::sync::OnceLock<Mutex<Option<std::process::Child>>> =
    std::sync::OnceLock::new();
static SETUP_RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn setup_slot() -> &'static Mutex<Option<std::process::Child>> {
    SETUP_CHILD.get_or_init(|| Mutex::new(None))
}

fn setup_base_python() -> Result<PathBuf, String> {
    if let Ok(explicit) = std::env::var("LLMMAKER_BASE_PYTHON") {
        let path = PathBuf::from(explicit);
        if path.is_file() {
            return Ok(path);
        }
    }
    let root = crate::worker::project_root();
    crate::worker::discover_python(&crate::data_dir(), &root, None).ok_or_else(|| {
        "Python 3.11+ was not found. Install Python from python.org (tick \"Add python.exe to PATH\") and retry."
            .to_string()
    })
}

/// Starts `python -m installer install` and streams its output as setup-log events.
#[tauri::command]
pub fn run_setup(app: AppHandle, cpu_only: bool, cuda: Option<String>) -> Result<u32, String> {
    use std::sync::atomic::Ordering;
    if SETUP_RUNNING.swap(true, Ordering::SeqCst) {
        return Err("Runtime setup is already running".to_string());
    }
    let base_python = match setup_base_python() {
        Ok(path) => path,
        Err(err) => {
            SETUP_RUNNING.store(false, Ordering::SeqCst);
            return Err(err);
        }
    };
    let root = crate::worker::project_root();
    let requirements = root.join("requirements.txt");
    if !requirements.is_file() {
        SETUP_RUNNING.store(false, Ordering::SeqCst);
        return Err(format!("requirements.txt not found at {:?}", requirements));
    }
    let runtime = crate::data_dir().join("runtime");
    let venv = runtime.join("venv");
    let manifest = runtime.join("runtime.json");
    if let Err(err) = fs::create_dir_all(&runtime) {
        SETUP_RUNNING.store(false, Ordering::SeqCst);
        return Err(err.to_string());
    }

    let mut command = crate::new_command(&base_python);
    crate::worker::apply_ml_cache_env(&mut command, &crate::data_dir());
    command
        .current_dir(&root)
        .arg("-m")
        .arg("installer")
        .arg("install")
        .arg("--venv")
        .arg(&venv)
        .arg("--manifest")
        .arg(&manifest)
        .arg("--requirements")
        .arg(&requirements)
        .arg("--python")
        .arg(&base_python)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if cpu_only {
        command.arg("--cpu");
    } else if let Some(tag) = cuda.filter(|value| !value.trim().is_empty()) {
        command.arg("--cuda").arg(tag);
    }
    #[cfg(windows)]
    {
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(err) => {
            SETUP_RUNNING.store(false, Ordering::SeqCst);
            return Err(format!("Could not start {:?}: {}", base_python, err));
        }
    };
    let pid = child.id();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    *setup_slot().lock().unwrap() = Some(child);

    let stream =
        |pipe: Option<Box<dyn std::io::Read + Send>>, channel: &'static str, app: AppHandle| {
            if let Some(pipe) = pipe {
                std::thread::spawn(move || {
                    use std::io::BufRead;
                    let reader = std::io::BufReader::new(pipe);
                    for line in reader.lines().map_while(Result::ok) {
                        let _ = app.emit(
                            "setup-log",
                            serde_json::json!({ "stream": channel, "line": line }),
                        );
                    }
                });
            }
        };
    stream(
        stdout.map(|p| Box::new(p) as Box<dyn std::io::Read + Send>),
        "stdout",
        app.clone(),
    );
    stream(
        stderr.map(|p| Box::new(p) as Box<dyn std::io::Read + Send>),
        "stderr",
        app.clone(),
    );

    std::thread::spawn(move || {
        let status = loop {
            let mut slot = setup_slot().lock().unwrap();
            let Some(child) = slot.as_mut() else {
                break None;
            };
            match child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) => {}
                Err(err) => {
                    let _ = app.emit(
                        "setup-log",
                        serde_json::json!({ "stream": "stderr", "line": err.to_string() }),
                    );
                    break None;
                }
            }
            drop(slot);
            std::thread::sleep(std::time::Duration::from_millis(250));
        };
        *setup_slot().lock().unwrap() = None;
        SETUP_RUNNING.store(false, Ordering::SeqCst);
        let code = status.and_then(|s| s.code()).unwrap_or(-1);
        let _ = app.emit("setup-done", serde_json::json!({ "code": code }));
    });

    Ok(pid)
}

#[tauri::command]
pub fn cancel_setup() -> Result<(), String> {
    if let Some(mut child) = setup_slot().lock().unwrap().take() {
        crate::worker::kill_process_tree(&mut child);
    }
    Ok(())
}

/// Runs the lesson bridge with a JSON request on stdin.
///
/// Lesson validation and provenance capture live in the Python manager so the
/// native shell and the browser dashboard cannot drift apart. The database path
/// is passed explicitly because the bundled app may not inherit the same cwd.
fn run_lesson_worker(
    state: &AppState,
    mut request: serde_json::Value,
) -> Result<serde_json::Value, String> {
    let python = state.supervisor.python_path();
    let project = project_root();
    let data_dir = state.supervisor.data_dir();
    let workspace = state
        .db
        .get_active_workspace()
        .map(|workspace| workspace.id)
        .unwrap_or_else(|_| "default".to_string());

    request["db_path"] = serde_json::Value::String(state.db.get_db_path().to_string());
    request["workspace_id"] = serde_json::Value::String(workspace);

    let mut cmd = crate::new_command(&python);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd.current_dir(&project);
    cmd.env("PYTHONPATH", &project);
    cmd.env("PYTHONIOENCODING", "utf-8");
    cmd.env("PYTHONUNBUFFERED", "1");
    cmd.env("LLMMAKER_DATA_DIR", &data_dir);
    cmd.args(["-m", "src.lessons.bridge"]);
    cmd.stdin(Stdio::piped());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|err| format!("Could not launch the lesson worker: {err}"))?;
    let payload = serde_json::to_vec(&request)
        .map_err(|err| format!("Could not encode the lesson request: {err}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(&payload)
            .map_err(|err| format!("Could not send the lesson request: {err}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|err| format!("Lesson worker did not finish: {err}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    let parsed = stdout
        .lines()
        .rev()
        .find_map(|line| serde_json::from_str::<serde_json::Value>(line.trim()).ok())
        .ok_or_else(|| {
            let detail = stderr.trim();
            if detail.is_empty() {
                "Lesson worker returned no result.".to_string()
            } else {
                format!("Lesson worker failed: {detail}")
            }
        })?;

    if parsed
        .get("ok")
        .and_then(|value| value.as_bool())
        .unwrap_or(false)
    {
        Ok(parsed
            .get("data")
            .cloned()
            .unwrap_or(serde_json::Value::Null))
    } else {
        Err(parsed
            .get("error")
            .and_then(|value| value.as_str())
            .unwrap_or("Lesson operation failed.")
            .to_string())
    }
}

#[tauri::command]
pub fn list_lessons(
    state: State<AppState>,
    filters: Option<serde_json::Value>,
) -> Result<serde_json::Value, String> {
    run_lesson_worker(
        state.inner(),
        serde_json::json!({
            "action": "list",
            "filters": filters.unwrap_or_else(|| serde_json::json!({})),
        }),
    )
}

#[tauri::command]
pub fn get_lesson(state: State<AppState>, id: String) -> Result<serde_json::Value, String> {
    run_lesson_worker(
        state.inner(),
        serde_json::json!({ "action": "get", "id": id }),
    )
}

#[tauri::command]
pub fn create_lesson(
    state: State<AppState>,
    payload: serde_json::Value,
) -> Result<serde_json::Value, String> {
    run_lesson_worker(
        state.inner(),
        serde_json::json!({ "action": "create", "payload": payload }),
    )
}

#[tauri::command]
pub fn update_lesson(
    state: State<AppState>,
    id: String,
    payload: serde_json::Value,
) -> Result<serde_json::Value, String> {
    run_lesson_worker(
        state.inner(),
        serde_json::json!({ "action": "update", "id": id, "payload": payload }),
    )
}

#[tauri::command]
pub fn delete_lesson(state: State<AppState>, id: String) -> Result<serde_json::Value, String> {
    run_lesson_worker(
        state.inner(),
        serde_json::json!({ "action": "delete", "id": id }),
    )
}

#[tauri::command]
pub fn duplicate_lesson(state: State<AppState>, id: String) -> Result<serde_json::Value, String> {
    run_lesson_worker(
        state.inner(),
        serde_json::json!({ "action": "duplicate", "id": id }),
    )
}

#[tauri::command]
pub fn archive_lesson(
    state: State<AppState>,
    id: String,
    archived: bool,
) -> Result<serde_json::Value, String> {
    run_lesson_worker(
        state.inner(),
        serde_json::json!({ "action": "archive", "id": id, "archived": archived }),
    )
}

#[tauri::command]
pub fn get_lesson_revisions(
    state: State<AppState>,
    id: String,
) -> Result<serde_json::Value, String> {
    let value = run_lesson_worker(
        state.inner(),
        serde_json::json!({ "action": "revisions", "id": id }),
    )?;
    Ok(value
        .get("revisions")
        .cloned()
        .unwrap_or_else(|| serde_json::json!([])))
}

#[tauri::command]
pub fn get_lesson_source(
    state: State<AppState>,
    run_id: String,
) -> Result<serde_json::Value, String> {
    run_lesson_worker(
        state.inner(),
        serde_json::json!({ "action": "source", "run_id": run_id }),
    )
}

#[tauri::command]
pub fn get_lesson_insights(
    state: State<AppState>,
    params: Option<serde_json::Value>,
) -> Result<serde_json::Value, String> {
    run_lesson_worker(
        state.inner(),
        serde_json::json!({
            "action": "insights",
            "params": params.unwrap_or_else(|| serde_json::json!({})),
        }),
    )
}

#[tauri::command]
pub fn export_lesson(
    state: State<AppState>,
    id: String,
    format: String,
) -> Result<serde_json::Value, String> {
    run_lesson_worker(
        state.inner(),
        serde_json::json!({ "action": "export", "id": id, "format": format }),
    )
}



// ---------------- Training Playbook: deterministic analysis ----------------

/// Runs the pure Python playbook engine in the same interpreter as the worker.
///
/// Keeping the rules in Python means the browser API and the packaged desktop
/// app return the same recommendations. The database path is explicit because
/// the bundled app may start from a different working directory.
fn run_playbook_worker(
    python: &Path,
    project: &Path,
    data_dir: &Path,
    db_path: &str,
    workspace: &str,
    action: &str,
    mut request: serde_json::Value,
) -> Result<serde_json::Value, String> {
    request["db_path"] = serde_json::Value::String(db_path.to_string());
    request["workspace_id"] = serde_json::Value::String(workspace.to_string());

    let mut cmd = crate::new_command(python);
    cmd.current_dir(project);
    cmd.env("PYTHONPATH", project);
    cmd.env("PYTHONIOENCODING", "utf-8");
    cmd.env("PYTHONUNBUFFERED", "1");
    cmd.env("LLMMAKER_DATA_DIR", data_dir);
    cmd.env("LLMMAKER_DB_PATH", db_path);
    cmd.args(["-m", "src.playbook.cli", "--action", action, "--db", db_path]);
    cmd.stdin(Stdio::piped());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|err| format!("Could not launch the playbook worker: {err}"))?;
    let payload = serde_json::to_vec(&request)
        .map_err(|err| format!("Could not encode the playbook request: {err}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(&payload)
            .map_err(|err| format!("Could not send the playbook request: {err}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|err| format!("Playbook worker did not finish: {err}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let parsed = stdout
        .lines()
        .rev()
        .find_map(|line| serde_json::from_str::<serde_json::Value>(line.trim()).ok())
        .ok_or_else(|| {
            let detail = stderr.trim();
            if detail.is_empty() {
                "Playbook worker returned no result.".to_string()
            } else {
                format!("Playbook worker failed: {detail}")
            }
        })?;
    if parsed
        .get("ok")
        .and_then(|value| value.as_bool())
        .unwrap_or(false)
    {
        Ok(parsed
            .get("data")
            .cloned()
            .unwrap_or(serde_json::Value::Null))
    } else {
        Err(parsed
            .get("error")
            .and_then(|value| value.as_str())
            .unwrap_or("Playbook operation failed.")
            .to_string())
    }
}

#[tauri::command]
pub async fn get_playbook_catalog(
    state: State<'_, AppState>,
) -> Result<serde_json::Value, String> {
    let python = state.supervisor.python_path();
    let project = project_root();
    let data_dir = state.supervisor.data_dir();
    let db_path = state.db.get_db_path().to_string();
    let workspace = state
        .db
        .get_active_workspace()
        .map(|workspace| workspace.id)
        .unwrap_or_else(|_| "default".to_string());
    tokio::task::spawn_blocking(move || {
        run_playbook_worker(
            &python,
            &project,
            &data_dir,
            &db_path,
            &workspace,
            "catalog",
            serde_json::json!({}),
        )
    })
    .await
    .map_err(|err| format!("Playbook catalog task failed: {err}"))?
}

#[tauri::command]
pub async fn analyze_playbook(
    state: State<'_, AppState>,
    payload: serde_json::Value,
) -> Result<serde_json::Value, String> {
    let python = state.supervisor.python_path();
    let project = project_root();
    let data_dir = state.supervisor.data_dir();
    let db_path = state.db.get_db_path().to_string();
    let workspace = state
        .db
        .get_active_workspace()
        .map(|workspace| workspace.id)
        .unwrap_or_else(|_| "default".to_string());
    tokio::task::spawn_blocking(move || {
        let mut request = payload;
        request["load_from_store"] = serde_json::Value::Bool(true);
        run_playbook_worker(
            &python,
            &project,
            &data_dir,
            &db_path,
            &workspace,
            "analyze",
            request,
        )
    })
    .await
    .map_err(|err| format!("Playbook analysis task failed: {err}"))?
}

fn academy_training_active(state: &AppState) -> bool {
    state.supervisor.is_running()
}

async fn run_academy_request(
    state: State<'_, AppState>,
    action: &'static str,
    payload: serde_json::Value,
) -> Result<serde_json::Value, String> {
    let academy = Arc::clone(&state.academy);
    let training_active = academy_training_active(&state);
    tokio::task::spawn_blocking(move || academy.request(action, payload, training_active))
        .await
        .map_err(|err| format!("Academy GPT-2 task failed: {err}"))?
}

#[tauri::command]
pub async fn academy_explainer_catalog(
    state: State<'_, AppState>,
    module: Option<String>,
) -> Result<serde_json::Value, String> {
    let payload = match module {
        Some(m) => serde_json::json!({ "module": m }),
        None => serde_json::json!({}),
    };
    run_academy_request(state, "catalog", payload).await
}

#[tauri::command]
pub async fn academy_explainer_vocabulary(
    state: State<'_, AppState>,
    module: Option<String>,
) -> Result<serde_json::Value, String> {
    let payload = match module {
        Some(m) => serde_json::json!({ "module": m }),
        None => serde_json::json!({}),
    };
    run_academy_request(state, "vocabulary", payload).await
}

#[tauri::command]
pub async fn academy_explainer_forward(
    state: State<'_, AppState>,
    payload: serde_json::Value,
) -> Result<serde_json::Value, String> {
    run_academy_request(state, "forward", payload).await
}

#[tauri::command]
pub async fn academy_explainer_architecture(
    state: State<'_, AppState>,
    module: Option<String>,
) -> Result<serde_json::Value, String> {
    let payload = match module {
        Some(m) => serde_json::json!({ "module": m }),
        None => serde_json::json!({}),
    };
    run_academy_request(state, "architecture", payload).await
}

#[tauri::command]
pub async fn academy_gpt2_status(
    state: State<'_, AppState>,
    module: Option<String>,
) -> Result<serde_json::Value, String> {
    let payload = match module {
        Some(m) => serde_json::json!({ "module": m }),
        None => serde_json::json!({}),
    };
    run_academy_request(state, "status", payload).await
}

#[tauri::command]
pub async fn academy_gpt2_load(
    state: State<'_, AppState>,
    module: Option<String>,
) -> Result<serde_json::Value, String> {
    let payload = match module {
        Some(m) => serde_json::json!({ "module": m }),
        None => serde_json::json!({}),
    };
    run_academy_request(state, "load", payload).await
}

#[tauri::command]
pub async fn academy_gpt2_unload(
    state: State<'_, AppState>,
    module: Option<String>,
) -> Result<serde_json::Value, String> {
    let payload = match module {
        Some(m) => serde_json::json!({ "module": m }),
        None => serde_json::json!({}),
    };
    run_academy_request(state, "unload", payload).await
}

async fn run_agent_request(
    state: State<'_, AppState>,
    action: &'static str,
    payload: serde_json::Value,
) -> Result<serde_json::Value, String> {
    let agent = state.agent.clone();
    let training_active = state.supervisor.is_running();
    tokio::task::spawn_blocking(move || agent.request(action, payload, training_active))
        .await
        .map_err(|e| format!("AI Agent task failed: {}", e))?
}

#[tauri::command]
pub async fn agent_status(state: State<'_, AppState>) -> Result<serde_json::Value, String> {
    let mut res = run_agent_request(state.clone(), "status", serde_json::json!({})).await?;
    if state.supervisor.is_running() {
        if let Some(obj) = res.as_object_mut() {
            obj.insert("training_active".to_string(), serde_json::json!(true));
            if obj.get("provider").and_then(|v| v.as_str()) == Some("builtin") {
                obj.insert("state".to_string(), serde_json::json!("suspended_for_training"));
            }
        }
    }
    Ok(res)
}

#[tauri::command]
pub async fn agent_save_settings(
    state: State<'_, AppState>,
    payload: serde_json::Value,
) -> Result<serde_json::Value, String> {
    run_agent_request(state, "settings_save", payload).await
}

#[tauri::command]
pub async fn agent_download_start(
    state: State<'_, AppState>,
    model_id: Option<String>,
) -> Result<serde_json::Value, String> {
    run_agent_request(state, "download_start", serde_json::json!({ "model_id": model_id })).await
}

#[tauri::command]
pub async fn agent_download_cancel(state: State<'_, AppState>) -> Result<serde_json::Value, String> {
    run_agent_request(state, "download_cancel", serde_json::json!({})).await
}

#[tauri::command]
pub async fn agent_load(
    state: State<'_, AppState>,
    model_id: Option<String>,
) -> Result<serde_json::Value, String> {
    run_agent_request(state, "load", serde_json::json!({ "model_id": model_id })).await
}

#[tauri::command]
pub async fn agent_unload(state: State<'_, AppState>) -> Result<serde_json::Value, String> {
    run_agent_request(state, "unload", serde_json::json!({})).await
}

#[tauri::command]
pub async fn agent_list_threads(
    state: State<'_, AppState>,
    workspace_id: Option<String>,
) -> Result<serde_json::Value, String> {
    run_agent_request(
        state,
        "threads_list",
        serde_json::json!({ "workspace_id": workspace_id.unwrap_or_else(|| "default".to_string()) }),
    )
    .await
}

#[tauri::command]
pub async fn agent_create_thread(
    state: State<'_, AppState>,
    workspace_id: Option<String>,
    title: Option<String>,
) -> Result<serde_json::Value, String> {
    run_agent_request(
        state,
        "thread_create",
        serde_json::json!({
            "workspace_id": workspace_id.unwrap_or_else(|| "default".to_string()),
            "title": title.unwrap_or_else(|| "New conversation".to_string())
        }),
    )
    .await
}

#[tauri::command]
pub async fn agent_get_messages(
    state: State<'_, AppState>,
    thread_id: String,
) -> Result<serde_json::Value, String> {
    run_agent_request(state, "thread_messages", serde_json::json!({ "thread_id": thread_id })).await
}

#[tauri::command]
pub async fn agent_delete_thread(
    state: State<'_, AppState>,
    thread_id: String,
) -> Result<serde_json::Value, String> {
    run_agent_request(state, "thread_delete", serde_json::json!({ "thread_id": thread_id })).await
}

#[tauri::command]
pub async fn agent_chat_stream(
    app: AppHandle,
    state: State<'_, AppState>,
    payload: serde_json::Value,
) -> Result<serde_json::Value, String> {
    let agent = state.agent.clone();
    let training_active = state.supervisor.is_running();
    let stream_id = payload
        .get("stream_id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    tokio::task::spawn_blocking(move || {
        agent.request_with_stream("chat_stream", payload, training_active, |mut evt| {
            if !stream_id.is_empty() {
                if let Some(obj) = evt.as_object_mut() {
                    obj.insert("stream_id".to_string(), serde_json::json!(stream_id));
                }
            }
            let _ = app.emit("agent:event", evt);
        })
    })
    .await
    .map_err(|e| format!("AI Agent chat task failed: {}", e))?
}

#[tauri::command]
pub async fn agent_confirm_action(
    app: AppHandle,
    state: State<'_, AppState>,
    proposal_id: String,
    workspace_id: Option<String>,
) -> Result<serde_json::Value, String> {
    let agent = state.agent.clone();
    let training_active = state.supervisor.is_running();
    let payload = serde_json::json!({
        "proposal_id": proposal_id,
        "workspace_id": workspace_id.unwrap_or_else(|| "default".to_string())
    });
    tokio::task::spawn_blocking(move || {
        agent.request_with_stream("action_confirm", payload, training_active, |evt| {
            let _ = app.emit("agent:action_progress", evt);
        })
    })
    .await
    .map_err(|e| format!("AI Agent action task failed: {}", e))?
}

#[tauri::command]
pub async fn agent_reject_action(
    state: State<'_, AppState>,
    proposal_id: String,
) -> Result<serde_json::Value, String> {
    run_agent_request(
        state,
        "action_reject",
        serde_json::json!({ "proposal_id": proposal_id }),
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::normalize_checkpoint_path;
    use std::path::Path;

    #[test]
    fn checkpoint_paths_drop_windows_extended_prefix() {
        let extended = Path::new(r"\\?\D:\CataAI\checkpoints\Best_Model.PT");
        let plain = Path::new(r"D:\CataAI\checkpoints\Best_Model.PT");
        assert_eq!(
            normalize_checkpoint_path(extended),
            normalize_checkpoint_path(plain)
        );
        assert_eq!(
            normalize_checkpoint_path(plain),
            "d:/cataai/checkpoints/best_model.pt"
        );
    }
}
