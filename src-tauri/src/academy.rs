use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

struct AcademyProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

/// Manages the lazy persistent Python GPT-2 runtime process for Tauri desktop Academy.
pub struct AcademyBridge {
    data_dir: PathBuf,
    process: Mutex<Option<AcademyProcess>>,
    suspended_for_training: AtomicBool,
    next_id: Mutex<u64>,
}

impl AcademyBridge {
    pub fn new(data_dir: PathBuf) -> Self {
        Self {
            data_dir,
            process: Mutex::new(None),
            suspended_for_training: AtomicBool::new(false),
            next_id: Mutex::new(1),
        }
    }

    fn spawn_process(&self) -> Result<AcademyProcess, String> {
        let root = crate::worker::project_root();
        let python = crate::worker::discover_python(&self.data_dir, &root, None)
            .ok_or_else(|| "Python runtime is not configured yet. Complete runtime setup first.".to_string())?;
        let mut cmd = crate::new_command(&python);
        cmd.current_dir(&root)
            .args(["-u", "-m", "src.academy.gpt2.bridge"])
            .env("PYTHONPATH", &root)
            .env("LLMMAKER_DATA_DIR", &self.data_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        crate::worker::apply_ml_cache_env(&mut cmd, &self.data_dir);
        #[cfg(target_os = "windows")]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to start Academy GPT-2 bridge: {}", e))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Failed to capture Academy bridge stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Failed to capture Academy bridge stdout".to_string())?;

        Ok(AcademyProcess {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    pub fn request(
        &self,
        action: &str,
        payload: serde_json::Value,
        training_active: bool,
    ) -> Result<serde_json::Value, String> {
        if training_active && matches!(action, "load" | "forward") {
            return Err("Academy GPT-2 is suspended while training is running.".to_string());
        }
        if !training_active {
            self.suspended_for_training.store(false, Ordering::SeqCst);
        }

        let req_id = {
            let mut id_guard = self.next_id.lock().unwrap();
            let id = *id_guard;
            *id_guard += 1;
            id
        };

        let mut proc_guard = self.process.lock().unwrap();
        if proc_guard.is_none() {
            if action == "unload" {
                return Ok(serde_json::json!({
                    "status": {
                        "state": if training_active { "suspended_for_training" } else { "unloaded" },
                        "loaded": false,
                        "training_active": training_active,
                        "reload_available": true,
                    }
                }));
            }
            *proc_guard = Some(self.spawn_process()?);
        }

        let req_line = serde_json::json!({
            "id": req_id,
            "action": action,
            "payload": payload,
        })
        .to_string();

        let proc_ref = proc_guard.as_mut().unwrap();
        if writeln!(proc_ref.stdin, "{}", req_line).is_err() || proc_ref.stdin.flush().is_err() {
            if let Some(mut old) = proc_guard.take() {
                crate::worker::kill_process_tree(&mut old.child);
            }
            *proc_guard = Some(self.spawn_process()?);
            let proc_retry = proc_guard.as_mut().unwrap();
            writeln!(proc_retry.stdin, "{}", req_line)
                .and_then(|_| proc_retry.stdin.flush())
                .map_err(|e| format!("Academy bridge write error: {}", e))?;
        }

        let proc_ref = proc_guard.as_mut().unwrap();
        let mut resp_line = String::new();
        let bytes = proc_ref
            .stdout
            .read_line(&mut resp_line)
            .map_err(|e| format!("Academy bridge read error: {}", e))?;
        if bytes == 0 {
            if let Some(mut old) = proc_guard.take() {
                crate::worker::kill_process_tree(&mut old.child);
            }
            return Err("Academy GPT-2 bridge exited unexpectedly.".to_string());
        }

        let parsed: serde_json::Value = serde_json::from_str(resp_line.trim())
            .map_err(|e| format!("Invalid Academy bridge JSON: {}", e))?;
        if parsed.get("ok").and_then(|v| v.as_bool()) == Some(true) {
            Ok(parsed.get("data").cloned().unwrap_or(serde_json::Value::Null))
        } else {
            let err = parsed
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("Academy GPT-2 request failed");
            Err(err.to_string())
        }
    }

    /// Releases Academy's Python/CUDA process before any training job reserves GPU memory.
    pub fn suspend_for_training(&self) {
        self.suspended_for_training.store(true, Ordering::SeqCst);
        self.shutdown();
    }

    pub fn shutdown(&self) {
        let mut proc_guard = self.process.lock().unwrap();
        if let Some(mut proc_inst) = proc_guard.take() {
            let _ = writeln!(
                proc_inst.stdin,
                "{{\"id\":0,\"action\":\"shutdown\",\"payload\":{{}}}}"
            );
            let _ = proc_inst.stdin.flush();
            crate::worker::kill_process_tree(&mut proc_inst.child);
        }
    }
}
