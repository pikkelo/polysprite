//! Background async job manager with FIFO mutating queue and immediate read execution.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use futures_util::future::BoxFuture;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Notify;

use crate::errors::{KernelError, KernelResult};
use crate::events::EventBus;
use crate::gpu::{CancelToken, ProgressFn};
use crate::project::{atomic_write_bytes, is_link, utc_now_iso};
use crate::registry::Effect;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Running,
    #[serde(rename = "succeeded", alias = "done")]
    Done,
    #[serde(rename = "failed", alias = "error")]
    Error,
    Interrupted,
    Cancelled,
}

/// Structured job progress reported to UI and MCP clients.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct JobProgress {
    pub fraction: f32,
    pub stage: String,
}

/// Public summary of a background job.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobSummary {
    pub id: String,
    pub job_id: String,
    pub action: String,
    pub tool: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub owner: String,
    pub effect: Effect,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<Value>,
    pub status: JobStatus,
    #[serde(default)]
    pub cancel_requested: bool,
    pub progress: JobProgress,
    pub stage: String,
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub output: serde_json::Map<String, Value>,
    pub elapsed_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub queue_position: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<Value>,
    pub created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<String>,
}

fn job_error(error: &KernelError) -> Value {
    let mut result = error.to_json(None);
    result["status_code"] = json!(error.status);
    result["message"] = result["detail"].clone();
    if error.code == crate::errors::ErrorCode::OutOfMemory && crate::gpu::is_worker_oom(&error.message) {
        result["retryable"] = json!(true);
        result["kind"] = json!("oom");
        result["fix"] = json!({"tool": "free_gpu_memory", "args": {}, "needs_user_ok": false});
        result["detail"] = json!(format!("{} Next: free_gpu_memory {{}}.", error.message));
    }
    result
}

/// Execution handle passed to job tasks.
#[derive(Clone)]
pub struct JobContext {
    pub id: String,
    pub cancel: CancelToken,
    pub progress: ProgressFn,
    manager: Arc<JobManager>,
}

impl JobContext {
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    pub fn set_progress(&self, fraction: f32, stage: &str) {
        (self.progress)(fraction, stage);
    }

    pub fn store_file(&self, name: &str, bytes: &[u8]) -> KernelResult<String> {
        self.manager.store_job_file(&self.id, name, bytes)
    }
}

pub type JobTaskFn = Box<dyn FnOnce(JobContext) -> BoxFuture<'static, KernelResult<Value>> + Send>;

#[derive(Default)]
pub(crate) struct JobDetails {
    pub actor: Option<String>,
    pub args: Option<Value>,
}

struct JobEntry {
    summary: JobSummary,
    started_instant: Instant,
    finished_elapsed: Option<f64>,
    cancel: CancelToken,
    cancel_hook: Option<Arc<dyn Fn() + Send + Sync>>,
    done_notify: Arc<Notify>,
    file_paths: HashMap<String, PathBuf>,
    parent: Option<String>,
}

impl JobEntry {
    fn snapshot(&self) -> JobSummary {
        let mut s = self.summary.clone();
        s.cancel_requested = self.cancel.load(Ordering::SeqCst);
        let secs = self
            .finished_elapsed
            .unwrap_or_else(|| self.started_instant.elapsed().as_secs_f64());
        s.elapsed_s = (secs * 1000.0).round() / 1000.0;
        s
    }

    fn freeze_elapsed(&mut self) {
        if self.finished_elapsed.is_none() {
            let secs = (self.started_instant.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
            self.finished_elapsed = Some(secs);
            self.summary.elapsed_s = secs;
        }
    }
}

struct QueuedMutating {
    id: String,
    task: JobTaskFn,
}

struct JobState {
    jobs: HashMap<String, JobEntry>,
    order: VecDeque<String>,
    mutating_queue: VecDeque<QueuedMutating>,
    mutating_running: bool,
}

const MAX_JOBS_RETAINED: usize = 200;

/// Manages concurrent read/global jobs and FIFO-serialized project-mutating jobs.
pub struct JobManager {
    events: Arc<EventBus>,
    files_root: PathBuf,
    /// Distinguishes this run's job ids from earlier runs' (`job-<run>-<n>`).
    run_tag: String,
    next_id: AtomicU64,
    state: Mutex<JobState>,
}

impl JobManager {
    /// Job files under `<data>/jobs/` belong to jobs of this run only: earlier runs' are removed.
    pub fn new(events: Arc<EventBus>, data_dir: PathBuf) -> Arc<Self> {
        let files_root = data_dir.join("jobs");
        if files_root.is_dir() && !is_link(&files_root) {
            if let Ok(rd) = fs::read_dir(&files_root) {
                for e in rd.flatten() {
                    let p = e.path();
                    if is_link(&p) {
                        let _ = fs::remove_file(&p).or_else(|_| fs::remove_dir(&p));
                    } else if p.is_dir() {
                        let _ = fs::remove_dir_all(&p);
                    }
                }
            }
        }
        let run_tag = format!(
            "{:x}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0)
        );
        Arc::new(Self {
            events,
            files_root,
            run_tag,
            next_id: AtomicU64::new(1),
            state: Mutex::new(JobState {
                jobs: HashMap::new(),
                order: VecDeque::new(),
                mutating_queue: VecDeque::new(),
                mutating_running: false,
            }),
        })
    }

    /// Resolve a job from its private cancellation token, never from a caller-supplied id.
    pub(crate) fn id_for_token(&self, token: &CancelToken) -> Option<String> {
        let state = self.state.lock().unwrap();
        state.jobs.iter().find_map(|(id, job)| {
            (job.summary.status == JobStatus::Running && Arc::ptr_eq(&job.cancel, token)).then(|| id.clone())
        })
    }

    pub(crate) fn link_child(&self, id: &str, parent: Option<String>) {
        if let Some(job) = self.state.lock().unwrap().jobs.get_mut(id) {
            job.parent = parent;
        }
    }

    pub(crate) fn owns_output(&self, owner: &str, id: &str) -> bool {
        let state = self.state.lock().unwrap();
        let mut current = state.jobs.get(id);
        while let Some(job) = current {
            if job.summary.owner == owner { return true; }
            current = job.parent.as_ref().and_then(|parent| state.jobs.get(parent));
        }
        false
    }

    pub(crate) fn publish(&self, id: &str, channel: &str, value: Value) -> KernelResult<()> {
        if channel.is_empty() || channel.len() > 40 || serde_json::to_vec(&value).map_err(|_| KernelError::internal("Could not encode job output."))?.len() > 1024 * 1024 {
            return Err(KernelError::bad_request("Job output is too large."));
        }
        let mut state = self.state.lock().unwrap();
        let entry = state.jobs.get_mut(id).filter(|job| job.summary.status == JobStatus::Running)
            .ok_or_else(|| KernelError::not_found("No running job."))?;
        if entry.summary.output.len() >= 4 && !entry.summary.output.contains_key(channel) {
            return Err(KernelError::bad_request("Too many job output channels."));
        }
        entry.summary.output.insert(channel.into(), value);
        Ok(())
    }

    /// Submit a job. `Effect::Project` runs FIFO one-at-a-time; `Effect::Read` and `Effect::Global`
    /// start immediately without blocking behind the mutating queue.
    pub fn start(
        self: &Arc<Self>,
        action: impl Into<String>,
        owner: impl Into<String>,
        effect: Effect,
        cancel_hook: Option<Arc<dyn Fn() + Send + Sync>>,
        task: JobTaskFn,
    ) -> JobSummary {
        let action_s = action.into();
        self.start_with_tool(action_s.clone(), action_s, None, owner, effect, JobDetails::default(), cancel_hook, task)
    }

    /// Submit an action job with its MCP/HTTP tool name and display title.
    pub(crate) fn start_with_tool(
        self: &Arc<Self>,
        action: impl Into<String>,
        tool: impl Into<String>,
        title: Option<String>,
        owner: impl Into<String>,
        effect: Effect,
        details: JobDetails,
        cancel_hook: Option<Arc<dyn Fn() + Send + Sync>>,
        task: JobTaskFn,
    ) -> JobSummary {
        let seq = self.next_id.fetch_add(1, Ordering::SeqCst);
        let id = format!("job-{}-{seq}", self.run_tag);
        let cancel = Arc::new(AtomicBool::new(false));
        let done_notify = Arc::new(Notify::new());

        let summary = {
            let mut st = self.state.lock().unwrap();
            let initial_status = if effect == Effect::Project {
                JobStatus::Queued
            } else {
                JobStatus::Running
            };
            let queue_position = if effect == Effect::Project {
                Some(st.mutating_queue.len() + usize::from(st.mutating_running))
            } else {
                None
            };
            let summary = JobSummary {
                id: id.clone(),
                job_id: id.clone(),
                action: action.into(),
                tool: tool.into(),
                title,
                owner: owner.into(),
                effect,
                actor: details.actor,
                args: details.args,
                status: initial_status,
                cancel_requested: false,
                progress: JobProgress::default(),
                stage: String::new(),
                output: Default::default(),
                elapsed_s: 0.0,
                queue_position,
                result: None,
                error: None,
                created_at: utc_now_iso(),
                started_at: if initial_status == JobStatus::Running {
                    Some(utc_now_iso())
                } else {
                    None
                },
                finished_at: None,
                files: Vec::new(),
            };
            st.jobs.insert(
                id.clone(),
                JobEntry {
                    summary: summary.clone(),
                    started_instant: Instant::now(),
                    finished_elapsed: None,
                    cancel: Arc::clone(&cancel),
                    cancel_hook,
                    done_notify,
                    file_paths: HashMap::new(),
                    parent: None,
                },
            );
            st.order.push_back(id.clone());
            for gone in prune_old_jobs(&mut st) {
                let dir = self.files_root.join(&gone);
                if dir.is_dir() && !is_link(&dir) {
                    let _ = fs::remove_dir_all(dir);
                }
            }

            if effect == Effect::Project {
                st.mutating_queue.push_back(QueuedMutating {
                    id: id.clone(),
                    task,
                });
                update_queue_positions(&mut st);
                let out = st.jobs.get(&id).unwrap().snapshot();
                let start_pump = !st.mutating_running;
                if start_pump {
                    st.mutating_running = true;
                }
                drop(st);
                self.events.emit_job(json!(out));
                if start_pump {
                    self.spawn_mutating_pump();
                }
                return out;
            } else {
                drop(st);
                self.events.emit_job(json!(summary));
                self.spawn_single_job(id, cancel, task);
                summary
            }
        };
        summary
    }

    fn spawn_mutating_pump(self: &Arc<Self>) {
        let mgr = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                let next = {
                    let mut st = mgr.state.lock().unwrap();
                    let popped = st.mutating_queue.pop_front();
                    update_queue_positions(&mut st);
                    match popped {
                        Some(item) => {
                            let cancel = st.jobs.get(&item.id).map(|e| Arc::clone(&e.cancel));
                            let already_cancelled = cancel
                                .as_ref()
                                .map(|c| c.load(Ordering::SeqCst))
                                .unwrap_or(true);
                            if already_cancelled {
                                if let Some(entry) = st.jobs.get_mut(&item.id) {
                                    entry.summary.status = JobStatus::Cancelled;
                                    entry.summary.queue_position = None;
                                    entry.summary.finished_at = Some(utc_now_iso());
                                    entry.freeze_elapsed();
                                    entry.done_notify.notify_waiters();
                                    let snap = entry.snapshot();
                                    drop(st);
                                    mgr.events.emit_job(json!(snap));
                                }
                                continue;
                            }
                            if let Some(entry) = st.jobs.get_mut(&item.id) {
                                entry.summary.status = JobStatus::Running;
                                entry.summary.queue_position = None;
                                entry.summary.started_at = Some(utc_now_iso());
                                entry.started_instant = Instant::now();
                                let snap = entry.snapshot();
                                mgr.events.emit_job(json!(snap));
                            }
                            Some((item.id, cancel.unwrap(), item.task))
                        }
                        None => {
                            st.mutating_running = false;
                            None
                        }
                    }
                };

                let Some((id, cancel, task)) = next else {
                    break;
                };
                mgr.run_job_body(id, cancel, task).await;
            }
        });
    }

    fn spawn_single_job(self: &Arc<Self>, id: String, cancel: CancelToken, task: JobTaskFn) {
        let mgr = Arc::clone(self);
        tokio::spawn(async move {
            mgr.run_job_body(id, cancel, task).await;
        });
    }

    async fn run_job_body(self: &Arc<Self>, id: String, cancel: CancelToken, task: JobTaskFn) {
        let mgr_prog = Arc::clone(self);
        let id_prog = id.clone();
        let progress: ProgressFn = Arc::new(move |frac: f32, stage: &str| {
            mgr_prog.update_progress(&id_prog, frac, stage);
        });
        let ctx = JobContext {
            id: id.clone(),
            cancel: Arc::clone(&cancel),
            progress,
            manager: Arc::clone(self),
        };
        // The body runs as its own task: a panic fails this job only, never the queue behind it.
        let outcome = match tokio::spawn(task(ctx)).await {
            Ok(out) => out,
            Err(e) => Err(KernelError::internal(if e.is_panic() {
                "The job stopped unexpectedly (an internal error). Try again.".to_string()
            } else {
                "The job was stopped.".to_string()
            })),
        };
        let snap = {
            let mut st = self.state.lock().unwrap();
            let Some(entry) = st.jobs.get_mut(&id) else {
                return;
            };
            entry.summary.queue_position = None;
            entry.summary.finished_at = Some(utc_now_iso());
            entry.freeze_elapsed();
            match outcome {
                Ok(val) => {
                    if cancel.load(Ordering::SeqCst) {
                        entry.summary.status = JobStatus::Cancelled;
                        entry.summary.error = Some(job_error(&KernelError::cancelled("Stopped.")));
                    } else if val["interrupted"] == true {
                        entry.summary.status = JobStatus::Interrupted;
                        entry.summary.error = Some(json!({
                            "detail": "Stopped (the Stop button or another interrupt).",
                            "code": "interrupted",
                            "status_code": 409,
                            "retryable": false,
                            "state_changed": val["state_changed"] == true,
                        }));
                        entry.summary.result = Some(val);
                    } else {
                        entry.summary.status = JobStatus::Done;
                        entry.summary.progress.fraction = 1.0;
                        entry.summary.result = Some(val);
                    }
                }
                Err(err) => {
                    if cancel.load(Ordering::SeqCst)
                        || err.code == crate::errors::ErrorCode::Cancelled
                    {
                        entry.summary.status = JobStatus::Cancelled;
                    } else {
                        entry.summary.status = JobStatus::Error;
                    }
                    entry.summary.error = Some(job_error(&err));
                }
            }
            entry.done_notify.notify_waiters();
            entry.snapshot()
        };
        self.events.emit_job(json!(snap));
    }

    pub fn update_progress(&self, id: &str, fraction: f32, stage: &str) {
        let clamped = if fraction.is_finite() {
            fraction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let snap = {
            let mut st = self.state.lock().unwrap();
            let Some(entry) = st.jobs.get_mut(id) else {
                return;
            };
            if entry.summary.status != JobStatus::Running {
                return;
            }
            entry.summary.progress.fraction = clamped;
            entry.summary.progress.stage = stage.to_string();
            entry.summary.stage = stage.to_string();
            entry.snapshot()
        };
        self.events.emit_job(json!(snap));
    }

    pub fn get(&self, id: &str) -> Option<JobSummary> {
        self.state
            .lock()
            .unwrap()
            .jobs
            .get(id)
            .map(JobEntry::snapshot)
    }

    pub fn list(&self) -> Vec<JobSummary> {
        let st = self.state.lock().unwrap();
        st.order
            .iter()
            .rev()
            .filter_map(|id| st.jobs.get(id).map(JobEntry::snapshot))
            .collect()
    }

    /// Wait until job `id` reaches a terminal state (`Done`, `Error`, `Cancelled`).
    pub async fn wait(&self, id: &str) -> KernelResult<JobSummary> {
        let notify = {
            let st = self.state.lock().unwrap();
            let entry = st
                .jobs
                .get(id)
                .ok_or_else(|| KernelError::not_found(format!("Unknown job '{id}'.")))?;
            Arc::clone(&entry.done_notify)
        };
        loop {
            // Register for the wake-up before looking at the status: a job that finishes in
            // between still wakes this waiter.
            let notified = notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let st = self.state.lock().unwrap();
                let entry = st
                    .jobs
                    .get(id)
                    .ok_or_else(|| KernelError::not_found(format!("Unknown job '{id}'.")))?;
                if is_terminal(entry.summary.status) {
                    return Ok(entry.snapshot());
                }
            }
            notified.await;
        }
    }

    /// Cancel a queued or running job by id.
    pub fn cancel(&self, id: &str) -> KernelResult<JobSummary> {
        let (snap, hook) = {
            let mut st = self.state.lock().unwrap();
            let entry = st
                .jobs
                .get_mut(id)
                .ok_or_else(|| KernelError::not_found(format!("Unknown job '{id}'.")))?;
            if !matches!(entry.summary.status, JobStatus::Queued | JobStatus::Running)
                || entry.cancel.swap(true, Ordering::SeqCst)
            {
                return Ok(entry.snapshot());
            }
            let hook = (entry.summary.status == JobStatus::Running)
                .then(|| entry.cancel_hook.clone()).flatten();
            if entry.summary.status == JobStatus::Queued {
                entry.summary.status = JobStatus::Cancelled;
                entry.summary.queue_position = None;
                entry.summary.finished_at = Some(utc_now_iso());
                entry.freeze_elapsed();
                entry.summary.error = Some(job_error(&KernelError::cancelled("Cancelled before it started.")));
                entry.done_notify.notify_waiters();
            }
            let snap = entry.snapshot();
            update_queue_positions(&mut st);
            (snap, hook)
        };
        if let Some(h) = hook {
            h();
        }
        self.events.emit_job(json!(snap));
        Ok(snap)
    }

    /// Cancel all active/queued jobs owned by `owner` (e.g. on plugin disable).
    pub fn cancel_owner(&self, owner: &str) -> usize {
        let ids: Vec<String> = {
            let st = self.state.lock().unwrap();
            st.jobs
                .iter()
                .filter(|(_, e)| {
                    e.summary.owner == owner
                        && matches!(e.summary.status, JobStatus::Queued | JobStatus::Running)
                })
                .map(|(id, _)| id.clone())
                .collect()
        };
        let mut count = 0;
        for id in ids {
            if self.cancel(&id).is_ok() {
                count += 1;
            }
        }
        count
    }

    /// Cancel all queued/running jobs on shutdown.
    pub fn cancel_all(&self) {
        let ids: Vec<String> = {
            let st = self.state.lock().unwrap();
            st.jobs
                .iter()
                .filter(|(_, e)| matches!(e.summary.status, JobStatus::Queued | JobStatus::Running))
                .map(|(id, _)| id.clone())
                .collect()
        };
        for id in ids {
            let _ = self.cancel(&id);
        }
    }

    /// Persist a temporary output artefact belonging to job `id`.
    pub fn store_job_file(&self, id: &str, name: &str, bytes: &[u8]) -> KernelResult<String> {
        validate_safe_job_id(id)?;
        validate_safe_file_name(name)?;
        let dir = self.files_root.join(id);
        let path = dir.join(name);
        atomic_write_bytes(&path, bytes)?;
        let mut st = self.state.lock().unwrap();
        if let Some(entry) = st.jobs.get_mut(id) {
            entry.file_paths.insert(name.to_string(), path);
            if !entry.summary.files.iter().any(|f| f == name) {
                entry.summary.files.push(name.to_string());
            }
        }
        Ok(name.to_string())
    }

    /// Read a previously stored job artefact, refusing traversal or symlinks.
    pub fn read_job_file(&self, id: &str, name: &str) -> KernelResult<Vec<u8>> {
        validate_safe_job_id(id)?;
        validate_safe_file_name(name)?;
        let path = {
            let st = self.state.lock().unwrap();
            let entry = st
                .jobs
                .get(id)
                .ok_or_else(|| KernelError::not_found(format!("Unknown job '{id}'.")))?;
            entry
                .file_paths
                .get(name)
                .cloned()
                .ok_or_else(|| KernelError::not_found(format!("Job file '{name}' not found.")))?
        };
        if is_link(&path) {
            return Err(KernelError::forbidden("Refused to read linked job file."));
        }
        fs::read(&path).map_err(|e| KernelError::from_io(&e, Some(&path), None))
    }
}

fn validate_safe_job_id(id: &str) -> KernelResult<()> {
    let ok = !id.is_empty()
        && id.len() <= 48
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if !ok {
        return Err(KernelError::bad_request("Invalid job id."));
    }
    Ok(())
}

fn validate_safe_file_name(name: &str) -> KernelResult<()> {
    let ok = !name.is_empty()
        && name.len() <= 128
        && !name.starts_with('.')
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'));
    if !ok {
        return Err(KernelError::bad_request("Invalid job artefact file name."));
    }
    Ok(())
}

fn update_queue_positions(st: &mut JobState) {
    let mut pos = 1usize;
    for item in &st.mutating_queue {
        if let Some(entry) = st.jobs.get_mut(&item.id) {
            if entry.summary.status == JobStatus::Queued {
                entry.summary.queue_position = Some(pos);
                pos += 1;
            }
        }
    }
}

fn is_terminal(status: JobStatus) -> bool {
    matches!(status, JobStatus::Done | JobStatus::Error | JobStatus::Interrupted | JobStatus::Cancelled)
}

/// Forget the oldest finished jobs beyond `MAX_JOBS_RETAINED`; answers their ids.
fn prune_old_jobs(st: &mut JobState) -> Vec<String> {
    let mut gone = Vec::new();
    while st.order.len() > MAX_JOBS_RETAINED {
        let Some(oldest) = st.order.front().cloned() else {
            break;
        };
        let terminal = st
            .jobs
            .get(&oldest)
            .map(|e| {
                matches!(
                    e.summary.status,
                    JobStatus::Done | JobStatus::Error | JobStatus::Cancelled
                )
            })
            .unwrap_or(true);
        if !terminal {
            break;
        }
        st.order.pop_front();
        st.jobs.remove(&oldest);
        gone.push(oldest);
    }
    gone
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn mutating_jobs_run_fifo_while_read_jobs_do_not_wait() {
        let dir = std::env::temp_dir().join(format!("ps_jobs_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bus = Arc::new(EventBus::new());
        let mgr = JobManager::new(bus, dir.clone());
        let order = Arc::new(Mutex::new(Vec::<String>::new()));

        let o1 = Arc::clone(&order);
        let j1 = mgr.start(
            "demo.m1",
            "plugin:demo",
            Effect::Project,
            None,
            Box::new(move |ctx| {
                Box::pin(async move {
                    ctx.set_progress(0.5, "working");
                    tokio::time::sleep(Duration::from_millis(60)).await;
                    o1.lock().unwrap().push("m1".into());
                    Ok(json!({ "seq": 1 }))
                })
            }),
        );

        let o2 = Arc::clone(&order);
        let j2 = mgr.start(
            "demo.m2",
            "plugin:demo",
            Effect::Project,
            None,
            Box::new(move |_ctx| {
                Box::pin(async move {
                    o2.lock().unwrap().push("m2".into());
                    Ok(json!({ "seq": 2 }))
                })
            }),
        );

        let or = Arc::clone(&order);
        let jr = mgr.start(
            "demo.read",
            "plugin:demo",
            Effect::Read,
            None,
            Box::new(move |_ctx| {
                Box::pin(async move {
                    or.lock().unwrap().push("read".into());
                    Ok(json!({ "ok": true }))
                })
            }),
        );

        let r_read = mgr.wait(&jr.id).await.unwrap();
        assert_eq!(r_read.status, JobStatus::Done);
        let r1 = mgr.wait(&j1.id).await.unwrap();
        let r2 = mgr.wait(&j2.id).await.unwrap();
        assert_eq!(r1.status, JobStatus::Done);
        assert_eq!(r2.status, JobStatus::Done);

        let log = order.lock().unwrap().clone();
        assert_eq!(log[0], "read");
        assert_eq!(log[1], "m1");
        assert_eq!(log[2], "m2");

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn a_panicking_job_fails_alone_and_the_queue_goes_on() {
        let dir = std::env::temp_dir().join(format!("ps_jobs_panic_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mgr = JobManager::new(Arc::new(EventBus::new()), dir.clone());
        let bad = mgr.start(
            "demo.bad",
            "plugin:demo",
            Effect::Project,
            None,
            Box::new(|_ctx| Box::pin(async move { panic!("boom") })),
        );
        let good = mgr.start(
            "demo.good",
            "plugin:demo",
            Effect::Project,
            None,
            Box::new(|_ctx| Box::pin(async move { Ok(json!({ "ok": true })) })),
        );
        let wait = |id: String| {
            let m = Arc::clone(&mgr);
            async move {
                tokio::time::timeout(Duration::from_secs(5), m.wait(&id))
                    .await
                    .expect("job never finished")
                    .unwrap()
            }
        };
        assert_eq!(wait(bad.id.clone()).await.status, JobStatus::Error);
        assert_eq!(wait(good.id.clone()).await.status, JobStatus::Done);
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn waiting_never_misses_a_finish_and_ids_and_files_do_not_outlive_a_run() {
        let dir = std::env::temp_dir().join(format!("ps_jobs_wait_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let stale = dir.join("jobs").join("job-1");
        fs::create_dir_all(&stale).unwrap();
        fs::write(stale.join("shot.png"), b"old").unwrap();
        let mgr = JobManager::new(Arc::new(EventBus::new()), dir.clone());
        assert!(!stale.exists(), "an earlier run's job files are removed");
        for _ in 0..200 {
            let j = mgr.start(
                "demo.fast",
                "plugin:demo",
                Effect::Read,
                None,
                Box::new(|_ctx| Box::pin(async move { Ok(json!(1)) })),
            );
            assert!(j.id.starts_with("job-") && j.id != "job-1");
            let done = tokio::time::timeout(Duration::from_secs(5), mgr.wait(&j.id))
                .await
                .expect("a finished job's waiter was never woken")
                .unwrap();
            assert_eq!(done.status, JobStatus::Done);
        }
        let mgr2 = JobManager::new(Arc::new(EventBus::new()), dir.clone());
        let a = mgr.start("x", "o", Effect::Read, None, Box::new(|_c| Box::pin(async { Ok(json!(1)) })));
        tokio::time::sleep(Duration::from_millis(5)).await;
        let b = mgr2.start("x", "o", Effect::Read, None, Box::new(|_c| Box::pin(async { Ok(json!(1)) })));
        assert_ne!(a.id, b.id, "a new run reuses no job id");
        let _ = fs::remove_dir_all(&dir);
    }
}
