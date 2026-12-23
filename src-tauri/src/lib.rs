//! src-tauri/src/lib.rs
//! NeuralFoundry Tauri 2 Application Entrypoint

pub mod academy;
pub mod agent;
pub mod commands;
pub mod database;
pub mod hardware;
pub mod secrets;
pub mod sweeps;
pub mod worker;

use academy::AcademyBridge;
use agent::AgentBridge;
use commands::*;
use database::DatabaseManager;
use hardware::HardwareMonitor;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};
use sweeps::SweepManager;
use worker::WorkerSupervisor;

use tauri::Manager;

const ICON_RGBA_128: &[u8] = include_bytes!("../icons/icon_128.rgba");

/// Creates a child process without a console window.
///
/// A GUI-subsystem parent still gets a flash of cmd.exe for every console
/// child unless CREATE_NO_WINDOW is set, which is what users saw when a
/// training run started.
pub fn new_command(program: impl AsRef<std::ffi::OsStr>) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Directory that contains the executable (or the source checkout).
pub fn install_root() -> PathBuf {
    if cfg!(debug_assertions) {
        return worker::project_root();
    }
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|parent| parent.to_path_buf()))
        .unwrap_or_else(worker::project_root)
}

/// Legacy per-user application-data location used by 0.1.0 builds.
fn platform_data_root() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        if let Ok(base) = std::env::var("LOCALAPPDATA") {
            if !base.trim().is_empty() {
                return Some(PathBuf::from(base).join("LLMMaker"));
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = std::env::var_os("HOME") {
            return Some(PathBuf::from(home).join("Library/Application Support/LLMMaker"));
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Some(base) = std::env::var_os("XDG_DATA_HOME") {
            return Some(PathBuf::from(base).join("llm-maker"));
        }
        if let Some(home) = std::env::var_os("HOME") {
            return Some(PathBuf::from(home).join(".local/share/llm-maker"));
        }
    }
    None
}

/// True when the directory can be created and written to.
pub(crate) fn dir_writable(path: &Path) -> bool {
    if std::fs::create_dir_all(path).is_err() {
        return false;
    }
    let probe = path.join(".llmmaker-write-probe");
    match std::fs::write(&probe, b"ok") {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Writable data root.
///
/// Priority: LLMMAKER_DATA_DIR override -> portable `<install>/data` when that
/// folder is writable -> legacy per-user folder. Models, checkpoints, datasets,
/// logs and the SQLite database therefore stay beside the installation instead
/// of filling the system drive.
pub fn data_dir() -> PathBuf {
    if let Ok(explicit) = std::env::var("LLMMAKER_DATA_DIR") {
        if !explicit.trim().is_empty() {
            let path = PathBuf::from(explicit);
            let _ = std::fs::create_dir_all(&path);
            return path;
        }
    }

    let portable = install_root().join("data");
    if dir_writable(&portable) {
        return portable;
    }
    log_trace(&format!(
        "Portable data directory {:?} is not writable; falling back to the per-user folder",
        portable
    ));
    if let Some(path) = platform_data_root() {
        let _ = std::fs::create_dir_all(&path);
        return path;
    }
    let path = std::env::temp_dir().join("LLMMaker");
    let _ = std::fs::create_dir_all(&path);
    path
}

/// Default checkpoint folder: `<install>/checkpoints`.
pub fn checkpoints_dir() -> PathBuf {
    if let Ok(explicit) = std::env::var("LLMMAKER_CHECKPOINTS_DIR") {
        if !explicit.trim().is_empty() {
            let path = PathBuf::from(explicit);
            let _ = std::fs::create_dir_all(&path);
            return path;
        }
    }
    let path = install_root().join("checkpoints");
    let _ = std::fs::create_dir_all(&path);
    path
}

fn log_path() -> &'static PathBuf {
    static LOG_PATH: OnceLock<PathBuf> = OnceLock::new();
    LOG_PATH.get_or_init(|| {
        let dir = data_dir().join("logs");
        let _ = std::fs::create_dir_all(&dir);
        dir.join("tauri_debug.log")
    })
}

fn migrate_legacy_secrets_key(source_db: &Path, target_db: &Path) {
    let source_key = source_db
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(".secrets.key");
    let target_key = target_db
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(".secrets.key");
    if source_key.exists() && !target_key.exists() {
        match std::fs::copy(&source_key, &target_key) {
            Ok(_) => log_trace(&format!(
                "Migrated legacy encryption key {:?} -> {:?}",
                source_key, target_key
            )),
            Err(err) => log_trace(&format!("Legacy encryption key migration failed: {}", err)),
        }
    }
}

fn migrate_legacy_database(target: &Path) {
    if target.exists() {
        // Recover from earlier migrations that copied studio.db without its sibling .secrets.key.
        let marker = target.with_extension("migrated-from.txt");
        if let Ok(source) = std::fs::read_to_string(marker) {
            let source_path = PathBuf::from(source.trim());
            if source_path.exists() {
                migrate_legacy_secrets_key(&source_path, target);
            }
        }
        return;
    }
    let root = worker::project_root();
    let mut candidates = vec![
        root.join("studio.db"),
        root.join("data").join("neuralfoundry.db"),
    ];
    if let Some(legacy_root) = platform_data_root() {
        candidates.insert(0, legacy_root.join("studio.db"));
    }
    for candidate in candidates {
        if candidate.exists() && candidate != target {
            if let Some(parent) = target.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            match std::fs::copy(&candidate, target) {
                Ok(_) => {
                    let _ = std::fs::write(
                        target.with_extension("migrated-from.txt"),
                        candidate.to_string_lossy().as_bytes(),
                    );
                    log_trace(&format!(
                        "Migrated legacy database {:?} -> {:?}",
                        candidate, target
                    ));
                    migrate_legacy_secrets_key(&candidate, target);
                }
                Err(err) => log_trace(&format!("Legacy database migration failed: {}", err)),
            }
            return;
        }
    }
}

pub fn log_trace(msg: &str) {
    if let Ok(mut f) = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path())
    {
        let _ = writeln!(f, "[TRACE] {}", msg);
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // Keep Python from writing __pycache__ into the read-only packaged resource
    // tree; NSIS cannot remove files it did not install.
    std::env::set_var("PYTHONDONTWRITEBYTECODE", "1");
    let root = worker::project_root();
    let run_data_dir = data_dir();
    let _ = std::fs::create_dir_all(run_data_dir.join("logs"));
    let debug_log = log_path().clone();
    if debug_log.exists() {
        let _ = std::fs::rename(&debug_log, debug_log.with_extension("prev.log"));
    }
    std::panic::set_hook(Box::new(|info| {
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path())
        {
            let _ = writeln!(f, "[PANIC] {:?}", info);
        }
    }));

    log_trace("Application starting...");
    log_trace(&format!("Resolved project root: {:?}", root));
    log_trace(&format!("Resolved data root: {:?}", run_data_dir));
    let _ = env_logger::try_init();

    // Absolute database path: a relative one silently created a fresh database
    // (losing every run) whenever the process working directory changed.
    let db_path = std::env::var("LLMMAKER_DB_PATH")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| run_data_dir.join("studio.db"));
    migrate_legacy_database(&db_path);
    log_trace(&format!("Initializing DatabaseManager at {:?}...", db_path));
    let db = Arc::new(
        DatabaseManager::new(&db_path.to_string_lossy()).unwrap_or_else(|err| {
            log_trace(&format!("FATAL: database initialization failed: {}", err));
            panic!("database initialization failed: {}", err);
        }),
    );

    match db.recover_stale_runs() {
        Ok(0) => {}
        Ok(count) => log_trace(&format!(
            "Recovered {} stale run(s) from a previous session",
            count
        )),
        Err(err) => log_trace(&format!("Stale run recovery failed: {}", err)),
    }

    log_trace("Initializing HardwareMonitor...");
    let hw = Mutex::new(HardwareMonitor::new());

    log_trace("Initializing WorkerSupervisor...");
    let sup = Arc::new(WorkerSupervisor::new(db_path, run_data_dir.clone()));
    log_trace("Initializing native sweep coordinator...");
    let sweeps = Arc::new(SweepManager::new(
        run_data_dir.join("sweeps"),
        db.clone(),
        sup.clone(),
    ));

    log_trace("Initializing AcademyBridge...");
    let academy = Arc::new(AcademyBridge::new(run_data_dir.clone()));

    log_trace("Initializing AgentBridge...");
    let agent = Arc::new(AgentBridge::new(run_data_dir.clone()));

    let state = AppState {
        db,
        hardware: hw,
        supervisor: sup,
        sweeps,
        academy,
        agent,
    };

    log_trace("Building Tauri application...");
    let builder = tauri::Builder::default()
        .plugin(tauri_plugin_updater::Builder::new().build())
        .setup(|app| {
            if let Some(window) = app.get_webview_window("main") {
                let img = tauri::image::Image::new(ICON_RGBA_128, 128, 128);
                let _ = window.set_icon(img);
            }
            Ok(())
        })
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            get_hardware_telemetry,
            get_runtime_status,
            get_storage_info,
            open_directory,
            verify_runtime,
            run_setup,
            cancel_setup,
            list_workspaces,
            get_active_workspace,
            set_active_workspace,
            create_workspace,
            delete_workspace,
            list_runs,
            get_run_metrics,
            get_worker_status,
            start_training,
            stop_training,
            pause_run,
            resume_run,
            checkpoint_run,
            validate_run,
            update_lr,
            list_datasets,
            upload_dataset,
            tokenize_dataset,
            curate_dataset,
            clean_dataset,
            audit_dataset_quality,
            get_dataset_operation,
            list_models,
            save_checkpoint_model,
            export_gguf,
            delete_dataset,
            get_dataset_stats,
            inspect_tokenizer,
            list_checkpoints,
            delete_checkpoint,
            list_networks,
            get_network,
            get_network_templates,
            clone_network,
            delete_network,
            save_network,
            estimate_network,
            validate_network,
            get_foundation_presets,
            get_network_components,
            get_network_component,
            preview_network_component,
            get_compute_topology,
            get_settings,
            save_settings,
            save_local_model,
            get_scheduler_curve,
            generate_evaluation,
            compare_evaluation,
            get_alerts,
            list_benchmarks,
            list_lessons,
            get_lesson,
            create_lesson,
            update_lesson,
            delete_lesson,
            duplicate_lesson,
            archive_lesson,
            get_lesson_revisions,
            get_lesson_source,
            get_lesson_insights,
            export_lesson,
            get_playbook_catalog,
            analyze_playbook,
            run_benchmark_suite,
            list_sweeps,
            get_sweep,
            create_sweep,
            start_sweep,
            stop_sweep,
            delete_sweep,
            list_pipelines,
            get_pipeline,
            create_pipeline,
            update_pipeline,
            start_pipeline,
            stop_pipeline,
            advance_pipeline,
            delete_pipeline,
            get_custom_modules,
            recommend_budget,
            import_foundation_model,
            export_ollama,
            test_notification,
            get_system_logs,
            clear_system_logs,
            academy_explainer_catalog,
            academy_explainer_vocabulary,
            academy_explainer_forward,
            academy_explainer_architecture,
            academy_gpt2_status,
            academy_gpt2_load,
            academy_gpt2_unload,
            agent_status,
            agent_save_settings,
            agent_download_start,
            agent_download_cancel,
            agent_load,
            agent_unload,
            agent_list_threads,
            agent_create_thread,
            agent_get_messages,
            agent_delete_thread,
            agent_chat_stream,
            agent_confirm_action,
            agent_reject_action
        ]);

    log_trace("Running Tauri context...");
    let app = match builder.build(tauri::generate_context!()) {
        Ok(app) => app,
        Err(e) => {
            log_trace(&format!("Tauri build error: {:?}", e));
            return;
        }
    };

    // Never leave an orphaned Python/CUDA process behind when the window closes.
    app.run(|app_handle, event| {
        if matches!(
            event,
            tauri::RunEvent::ExitRequested { .. } | tauri::RunEvent::Exit
        ) {
            if let Some(state) = app_handle.try_state::<AppState>() {
                state.supervisor.shutdown();
                state.academy.shutdown();
                state.agent.shutdown();
            }
        }
    });
}
