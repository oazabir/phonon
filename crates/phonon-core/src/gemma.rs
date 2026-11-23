//! The Gemma host: meeting spans in languages Parakeet cannot do, and text completions
//! (`llm_complete`), on one local `llama-server` serving Gemma 4 E2B (`phonon-gemma`).
//!
//! The engine's poll loop never waits on HTTP or on audio decoding: every job goes to one worker
//! thread over a channel, and its answers come back over another that `poll()` drains. The worker
//! runs one job at a time (spans and completions share the server), starts the server lazily on
//! the first job that needs it (after the memory gate), pauses it (SIGSTOP) between requests
//! while a dictation is under way, never in the middle of one, and stops it on `release`, after
//! `IDLE_STOP` without a job, and when the host is shut down or dropped.
//!
//! Logs carry ids, counts and timings only: no prompt, transcript or completion text.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use phonon_gemma::clips::{blank, plan_clips, ClipOptions};
use phonon_gemma::server::{self, GemmaServer};
use phonon_gemma::{asr_prompt, assets, client, guard, language, sentences, Script, AUTO};
use serde_json::{json, Value};

use crate::meeting::{SpanEngine, SpanRequest};

/// The model as a meeting transcript names it.
pub const MODEL_LABEL: &str = "gemma-4-e2b-it-q4_0";
/// Macs with less physical memory get no Gemma features (an "8 GB" Mac).
pub const MIN_PHYSICAL_MEMORY: u64 = 12 << 30;
/// What loading Gemma needs, in RAM and swap together: llama-server peaked at 3,409 MB resident
/// over a 6.5 minute call on a 16 GB M3 (2026-11-23, five runs 2,295-3,409 MB), plus about 0.2 GB
/// of margin.
pub const GEMMA_NEED_BYTES: u64 = 3_600_000_000;
/// The least reclaimable RAM a job starts with, whatever the swap: the model's working set must
/// sit in RAM to run, and swap alone never rescues a job.
pub const RAM_HARD_FLOOR_BYTES: u64 = 1_000_000_000;
/// Free disk always left alone when counting on new swap (macOS grows swap on demand while the
/// boot volume has room) ...
pub const SWAP_GROWTH_RESERVE_BYTES: u64 = 5 << 30;
/// ... and the most new swap the gate counts on.
pub const SWAP_GROWTH_CAP_BYTES: u64 = 4 << 30;
/// `kern.memorystatus_vm_pressure_level`: normal, warn and critical. A job never starts at
/// critical; at warn it may (the `gemma` status carries the level).
pub const PRESSURE_NORMAL: u32 = 1;
pub const PRESSURE_WARN: u32 = 2;
pub const PRESSURE_CRITICAL: u32 = 4;
/// While a job waits or runs, the memory state goes out this often in the `gemma` status.
const MEMORY_REPORT: Duration = Duration::from_secs(2);
/// How long a job waits for memory before it fails with `not_enough_memory`.
pub const MEMORY_WAIT: Duration = Duration::from_secs(30 * 60);
/// How often the memory gate looks again.
const MEMORY_POLL: Duration = Duration::from_secs(1);
/// The server stops after this long without a job.
pub const IDLE_STOP: Duration = Duration::from_secs(5 * 60);

/// The error of a job that waited `MEMORY_WAIT` for memory: `have` is the reclaimable RAM plus
/// the swap the gate counted on.
pub fn not_enough_memory(have: u64) -> String {
    format!(
        "Not enough free memory and swap to load the language model (needs about {:.1} GB, has \
         about {:.1} GB). Close some apps and tap Retry.",
        GEMMA_NEED_BYTES as f64 / 1e9,
        have as f64 / 1e9
    )
}
pub const TOO_SMALL: &str = "Needs a Mac with 16 GB of memory";
/// The state message of a host with no usable data root (`HOME` unset): no worker, no files.
pub const NO_DATA_ROOT: &str =
    "The meeting model is unavailable: Phonon could not find its Application Support folder";
/// The answer of every job a `gemma_release` cut short (in flight or still queued): the bar
/// puts the item back while its user paused or stopped the processing (spec section 16).
pub const RELEASED: &str = "meeting model released";

/// Clip audio: 16 kHz mono, 20 ms analysis frames, the speech gate of `phonon_gemma::clips`.
const RATE: u32 = 16_000;
const FRAME: usize = (RATE / 50) as usize;
const GATE_DBFS: f32 = -50.0;
/// `plan_clips` starts a clip at the first speech frame: about 150 ms either side keeps onsets
/// and word ends, clamped to the span and never into a neighbouring clip.
const PAD: usize = 2_400;
/// A clip with fewer speech frames than this after blanking (a click, a breath) is not sent.
const MIN_SPEECH_FRAMES: usize = 5;
/// An internal pause of 0.5 s or more is cut to 0.2 s before sending (half at each side).
const LONG_PAUSE_FRAMES: usize = 25;
const KEEP_PAUSE_FRAMES: usize = 5;
/// Longest span the host decodes (10 minutes at 48 kHz): a bar bug, not a real span.
const MAX_SPAN_SAMPLES: i64 = 48_000 * 600;

/// What the bar shows for Gemma (`{"type":"gemma","state":..}`).
#[derive(Debug, Clone, PartialEq)]
pub enum GemmaState {
    Absent,
    Downloading(f32),
    Ready,
    Loading,
    Error(String),
    TooSmall,
}

impl GemmaState {
    fn name(&self) -> &'static str {
        match self {
            GemmaState::Absent => "absent",
            GemmaState::Downloading(_) => "downloading",
            GemmaState::Ready => "ready",
            GemmaState::Loading => "loading",
            GemmaState::Error(_) => "error",
            GemmaState::TooSmall => "too_small",
        }
    }
}

/// What `poll()` hands the engine.
#[derive(Debug, Clone)]
pub enum GemmaEvent {
    /// `{"type":"gemma",...}`, ready to emit.
    Status(Value),
    /// A span answered: `sentences`, `quiet`, `audio_seconds`, `seconds`, `model`, or `error`.
    Span { id: String, body: Value },
    LlmComplete {
        id: String,
        result: Result<String, String>,
    },
}

impl GemmaEvent {
    pub fn into_engine_event(self) -> crate::EngineEvent {
        match self {
            GemmaEvent::Status(body) => crate::EngineEvent::Gemma { body },
            GemmaEvent::Span { id, body } => crate::EngineEvent::MeetingSpan { id, body },
            GemmaEvent::LlmComplete { id, result } => {
                crate::EngineEvent::LlmComplete { id, result }
            }
        }
    }
}

/// The memory gate's clock, injected so a test can wait 30 minutes at once.
pub struct Clock {
    pub now: Box<dyn Fn() -> Instant + Send>,
    pub sleep: Box<dyn Fn(Duration) + Send>,
}

impl Clock {
    pub fn real() -> Clock {
        Clock {
            now: Box::new(Instant::now),
            sleep: Box::new(std::thread::sleep),
        }
    }
}

pub struct HostConfig {
    /// None when unknown: then the Mac is not treated as too small.
    pub physical_memory: Option<u64>,
    /// Reclaimable RAM (free, speculative, inactive, purgeable); None when it cannot be read
    /// (the gate then does not start a job: fail closed).
    pub available_memory: Box<dyn Fn() -> Option<u64> + Send>,
    /// The memory-pressure level (`PRESSURE_*`); None when unknown (fail closed too).
    pub memory_pressure: Box<dyn Fn() -> Option<u32> + Send>,
    /// Free bytes of the swap files that exist now (`vm.swapusage` free); None counts as 0.
    pub swap_free: Box<dyn Fn() -> Option<u64> + Send>,
    /// Free bytes on the boot volume (`statvfs("/")`), for swap macOS can still grow; None
    /// counts as 0.
    pub disk_free: Box<dyn Fn() -> Option<u64> + Send>,
    /// false: no memory gate at all (`PHONON_GEMMA_MEMORY_GATE=off`, a developer switch).
    pub memory_gate: bool,
    pub clock: Clock,
    /// None: a free port on 127.0.0.1 for each start.
    pub port: Option<u16>,
    pub ready_timeout: Duration,
    pub request_timeout: Duration,
    pub idle_stop: Duration,
    /// Where the host's own log lines go (ids, counts and timings only).
    pub log: Arc<dyn Fn(&str) + Send + Sync>,
    /// Downloads one component (`phonon_fetch::fetch_component`; a stand-in in tests).
    pub fetch: FetchFn,
}

/// The shape of `phonon_fetch::fetch_component`.
pub type FetchFn = fn(
    &phonon_fetch::Component,
    &Path,
    &ureq::Agent,
    &mut dyn FnMut(&phonon_fetch::Progress),
) -> Result<PathBuf>;

impl HostConfig {
    /// This Mac: its memory, the real clock, stderr (the engine log).
    /// `PHONON_GEMMA_MEMORY_GATE` (developer switches, never set by the app): `off` turns the
    /// memory gate off; `fake` reads the gate's inputs from `PHONON_GEMMA_FAKE_MEMORY`
    /// (`ram=..,swap=..,disk=..,pressure=..`, or `@<file>` holding that line, read at every
    /// check so a test can change it); a missing key is an unreadable input.
    pub fn this_mac() -> HostConfig {
        let mode = std::env::var("PHONON_GEMMA_MEMORY_GATE").ok();
        let log: Arc<dyn Fn(&str) + Send + Sync> =
            Arc::new(|line: &str| eprintln!("phonon engine: gemma: {line}"));
        if let Some(notice) = memory_gate_notice(mode.as_deref()) {
            log(&notice);
        }
        let gate_off = memory_gate_off(mode.as_deref());
        let fake = mode.as_deref() == Some("fake");
        let fake_read = |key: &'static str| {
            move || -> Option<u64> {
                fake_memory_value(&std::env::var("PHONON_GEMMA_FAKE_MEMORY").ok()?, key)
            }
        };
        HostConfig {
            physical_memory: crate::physical_memory_bytes(),
            available_memory: if fake {
                Box::new(fake_read("ram"))
            } else {
                Box::new(available_memory_bytes)
            },
            memory_pressure: if fake {
                Box::new(|| fake_pressure(&std::env::var("PHONON_GEMMA_FAKE_MEMORY").ok()?))
            } else {
                Box::new(memory_pressure_level)
            },
            swap_free: if fake {
                Box::new(fake_read("swap"))
            } else {
                Box::new(swap_free_bytes)
            },
            disk_free: if fake {
                Box::new(fake_read("disk"))
            } else {
                Box::new(disk_free_bytes)
            },
            memory_gate: !gate_off,
            clock: Clock::real(),
            port: None,
            // Loading 3.2 GB from a cold disk.
            ready_timeout: Duration::from_secs(180),
            // One clip of at most 15 s, or one cleanup chunk.
            request_timeout: Duration::from_secs(180),
            idle_stop: IDLE_STOP,
            log,
            fetch: phonon_fetch::fetch_component,
        }
    }
}

enum Job {
    Span(SpanRequest),
    Complete {
        id: String,
        system: String,
        user: String,
        max_tokens: u32,
    },
    Fetch,
    Release,
}

enum WorkerEvent {
    /// A new host state; None: from the files on disk (ready or absent).
    State {
        state: Option<GemmaState>,
        msg: String,
    },
    Span {
        id: String,
        body: Value,
    },
    Complete {
        id: String,
        result: Result<String, String>,
    },
    FetchDone,
}

/// The memory readings the gate and the status share.
struct MemoryProbe {
    available: Box<dyn Fn() -> Option<u64> + Send>,
    pressure: Box<dyn Fn() -> Option<u32> + Send>,
    swap: Box<dyn Fn() -> Option<u64> + Send>,
    disk: Box<dyn Fn() -> Option<u64> + Send>,
}

/// The memory gate's inputs at one moment (None: could not be read).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryInputs {
    pub pressure: Option<u32>,
    pub reclaimable_ram_bytes: Option<u64>,
    pub swap_free_bytes: Option<u64>,
    pub disk_free_bytes: Option<u64>,
    pub need_bytes: u64,
}

/// Whether a Gemma job may start the server now, and why not.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GateDecision {
    pub ok: bool,
    /// `unknown`, `pressure_critical`, `low_ram` or `low_ram_and_swap`; None when ok.
    pub reason: Option<&'static str>,
    /// The swap counted on: free swap plus what macOS can still grow (capped).
    pub effective_swap_bytes: u64,
    /// Reclaimable RAM plus `effective_swap_bytes`.
    pub have_bytes: u64,
}

/// The memory gate (pure: everything it looks at is in `inputs`). A job starts only when the
/// pressure level and the reclaimable RAM could be read, the pressure is not critical, the RAM is
/// at least `RAM_HARD_FLOOR_BYTES`, and RAM plus effective swap is at least `need_bytes`.
/// Effective swap: free swap + min(`SWAP_GROWTH_CAP_BYTES`, disk free above
/// `SWAP_GROWTH_RESERVE_BYTES`); an unreadable swap or disk figure counts as 0.
pub fn memory_gate_decision(inputs: &MemoryInputs) -> GateDecision {
    let growth = SWAP_GROWTH_CAP_BYTES.min(
        inputs
            .disk_free_bytes
            .unwrap_or(0)
            .saturating_sub(SWAP_GROWTH_RESERVE_BYTES),
    );
    let effective_swap = inputs.swap_free_bytes.unwrap_or(0).saturating_add(growth);
    let ram = inputs.reclaimable_ram_bytes.unwrap_or(0);
    let have = ram.saturating_add(effective_swap);
    let reason = match (inputs.pressure, inputs.reclaimable_ram_bytes) {
        (None, _) | (_, None) => Some("unknown"),
        // a level macOS does not define is not "normal": fail closed
        (Some(level), _) if memory_name(Some(level)).is_none() => Some("unknown"),
        (Some(PRESSURE_CRITICAL), _) => Some("pressure_critical"),
        (_, Some(ram)) if ram < RAM_HARD_FLOOR_BYTES => Some("low_ram"),
        _ if have < inputs.need_bytes => Some("low_ram_and_swap"),
        _ => None,
    };
    GateDecision {
        ok: reason.is_none(),
        reason,
        effective_swap_bytes: effective_swap,
        have_bytes: have,
    }
}

/// One memory reading and the gate's decision on it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryReading {
    pub inputs: MemoryInputs,
    pub decision: GateDecision,
}

impl MemoryProbe {
    fn read(&self) -> MemoryReading {
        let inputs = MemoryInputs {
            pressure: (self.pressure)(),
            reclaimable_ram_bytes: (self.available)(),
            swap_free_bytes: (self.swap)(),
            disk_free_bytes: (self.disk)(),
            need_bytes: GEMMA_NEED_BYTES,
        };
        MemoryReading {
            inputs,
            decision: memory_gate_decision(&inputs),
        }
    }
}

/// The `memory` object of the `gemma` status.
pub fn memory_json(reading: &MemoryReading) -> Value {
    let i = &reading.inputs;
    json!({
        "level": memory_name(i.pressure),
        "reclaimable_bytes": i.reclaimable_ram_bytes,
        "swap_free_bytes": i.swap_free_bytes,
        "disk_free_bytes": i.disk_free_bytes,
        "need_bytes": i.need_bytes,
        "ok": reading.decision.ok,
        "reason": reading.decision.reason,
    })
}

/// `"normal"`, `"warning"` or `"critical"` for a pressure level; None when unknown (unread, or
/// a level outside 1, 2 and 4).
pub fn memory_name(pressure: Option<u32>) -> Option<&'static str> {
    match pressure? {
        PRESSURE_CRITICAL => Some("critical"),
        PRESSURE_WARN => Some("warning"),
        PRESSURE_NORMAL => Some("normal"),
        _ => None,
    }
}

/// State the host and its worker share.
struct Shared {
    /// Memory readings, for the worker's gate and the host's status sampler.
    probe: Mutex<MemoryProbe>,
    /// A job is with the worker (waiting for memory or running): the sampler reports memory.
    /// Changed only through `set_busy`, which wakes the parked sampler.
    busy: AtomicBool,
    busy_gate: Mutex<()>,
    busy_changed: Condvar,
    /// Timed wake-ups of the worker and the sampler (an idle host has none).
    wakeups: AtomicU64,
    paused: Mutex<bool>,
    unpaused: Condvar,
    stop: AtomicBool,
    done: AtomicBool,
    /// The running server's pid, 0 when none.
    server_pid: AtomicU32,
    /// Counts `release` calls: a job sent before the latest one is answered `RELEASED`.
    release_epoch: AtomicU64,
    /// Nudged (an empty line) whenever the worker queues an event: the serve loop's channel.
    waker: Mutex<Option<mpsc::Sender<String>>>,
}

impl Shared {
    fn stopping(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    fn set_busy(&self, busy: bool) {
        let _gate = lock(&self.busy_gate);
        self.busy.store(busy, Ordering::SeqCst);
        self.busy_changed.notify_all();
    }

    /// Stop the worker's and the sampler's loops (a parked sampler wakes for it).
    fn request_stop(&self) {
        let _gate = lock(&self.busy_gate);
        self.stop.store(true, Ordering::SeqCst);
        self.busy_changed.notify_all();
    }

    /// Park until a job is with the worker or the host stops; true when busy.
    fn wait_busy(&self) -> bool {
        let mut gate = lock(&self.busy_gate);
        while !self.busy.load(Ordering::SeqCst) && !self.stopping() {
            gate = self
                .busy_changed
                .wait(gate)
                .unwrap_or_else(PoisonError::into_inner);
        }
        !self.stopping()
    }
}

/// A lock that survives a job that panicked while holding it.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A job the worker owes an answer for.
#[derive(Debug, Clone, PartialEq)]
enum Pending {
    Span(String),
    Complete(String),
    Fetch,
}

impl Pending {
    fn of(job: &Job) -> Option<Pending> {
        match job {
            Job::Span(request) => Some(Pending::Span(request.id.clone())),
            Job::Complete { id, .. } => Some(Pending::Complete(id.clone())),
            Job::Fetch => Some(Pending::Fetch),
            Job::Release => None,
        }
    }
}

/// The answer for a job that could not run to its end (the worker panicked or is gone).
const WORKER_FAILED: &str = "the meeting model stopped unexpectedly; tap Retry";

pub struct GemmaHost {
    root: PathBuf,
    too_small: bool,
    /// The data root is not an absolute path (no home folder): every path under it would be
    /// relative to the working directory, so the host runs nothing and writes nothing.
    no_root: bool,
    /// Each job with the release epoch it was sent in.
    jobs: Option<mpsc::Sender<(Job, u64)>>,
    events: mpsc::Receiver<WorkerEvent>,
    worker: Option<JoinHandle<()>>,
    shared: Arc<Shared>,
    /// Jobs sent to the worker and not yet answered, by id: each gets an answer, even when the
    /// worker dies.
    outstanding: Vec<Pending>,
    log: Arc<dyn Fn(&str) + Send + Sync>,
    /// The state the worker last reported; None: from the files on disk.
    state: Option<GemmaState>,
    msg: String,
    /// Answers decided without the worker (a Mac too small), for the next `poll`.
    ready: Vec<GemmaEvent>,
    /// Memory readings from the sampler thread (every `MEMORY_REPORT` while busy).
    memory_events: mpsc::Receiver<MemoryReading>,
    /// The last memory reading, shown in the status.
    memory: Option<MemoryReading>,
    /// The memory sampler thread (only when the worker started and the gate is on).
    sampler: Option<JoinHandle<()>>,
}

impl GemmaHost {
    /// The host for this Mac, with its Gemma files under `data_root` (Application Support/Phonon).
    pub fn new(data_root: PathBuf) -> GemmaHost {
        GemmaHost::with_config(data_root, HostConfig::this_mac())
    }

    pub fn with_config(data_root: PathBuf, mut config: HostConfig) -> GemmaHost {
        let too_small = config
            .physical_memory
            .is_some_and(|bytes| bytes < MIN_PHYSICAL_MEMORY);
        let no_root = !data_root.is_absolute();
        if no_root {
            (config.log)("no data root (HOME unset?): the meeting model is unavailable");
        }
        let probe = MemoryProbe {
            available: std::mem::replace(&mut config.available_memory, Box::new(|| None)),
            pressure: std::mem::replace(&mut config.memory_pressure, Box::new(|| None)),
            swap: std::mem::replace(&mut config.swap_free, Box::new(|| None)),
            disk: std::mem::replace(&mut config.disk_free, Box::new(|| None)),
        };
        let gate = config.memory_gate;
        let shared = Arc::new(Shared {
            probe: Mutex::new(probe),
            busy: AtomicBool::new(false),
            busy_gate: Mutex::new(()),
            busy_changed: Condvar::new(),
            wakeups: AtomicU64::new(0),
            paused: Mutex::new(false),
            unpaused: Condvar::new(),
            stop: AtomicBool::new(false),
            done: AtomicBool::new(false),
            server_pid: AtomicU32::new(0),
            release_epoch: AtomicU64::new(0),
            waker: Mutex::new(None),
        });
        let (jobs_tx, jobs_rx) = mpsc::channel();
        let (events_tx, events_rx) = mpsc::channel();
        let log = Arc::clone(&config.log);
        let (memory_tx, memory_rx) = mpsc::channel();
        let worker = Worker {
            memory: memory_tx.clone(),
            root: data_root.clone(),
            config,
            shared: Arc::clone(&shared),
            events: events_tx,
            server: None,
            server_paused: false,
            last_job: Instant::now(),
            epoch: 0,
        };
        let handle = if no_root {
            None
        } else {
            std::thread::Builder::new()
                .name("phonon-gemma".into())
                .spawn(move || worker.run(jobs_rx))
                .ok()
        };
        // the sampler reports for the worker's jobs: none without a worker
        let sampler = {
            let shared = Arc::clone(&shared);
            if gate && handle.is_some() {
                std::thread::Builder::new()
                    .name("phonon-gemma-memory".into())
                    .spawn(move || sample_memory(&shared, &memory_tx))
                    .ok()
            } else {
                None
            }
        };
        GemmaHost {
            root: data_root,
            too_small,
            no_root,
            jobs: handle.as_ref().map(|_| jobs_tx),
            events: events_rx,
            worker: handle,
            shared,
            outstanding: Vec::new(),
            log,
            state: None,
            msg: String::new(),
            ready: Vec::new(),
            memory_events: memory_rx,
            memory: None,
            sampler,
        }
    }

    /// Have the worker nudge `sender` (an empty line) whenever it has an event for `poll`.
    pub fn set_waker(&self, sender: mpsc::Sender<String>) {
        *lock(&self.shared.waker) = Some(sender);
    }

    /// A job (span, completion or download) is with the worker.
    pub fn busy(&self) -> bool {
        !self.outstanding.is_empty()
    }

    /// Transcribe one meeting span on the worker: read its chunks, blank `mute`, plan clips,
    /// one request per clip. Answered by a `GemmaEvent::Span` with the same id.
    pub fn start_span(&mut self, request: SpanRequest) {
        if let Some(error) = self.refusal() {
            self.ready.push(GemmaEvent::Span {
                id: request.id,
                body: json!({ "error": error }),
            });
            return;
        }
        let id = request.id.clone();
        if !self.send(Job::Span(request)) {
            self.ready.push(GemmaEvent::Span {
                id,
                body: json!({"error": "the meeting model worker is not running"}),
            });
        }
    }

    /// `llm_complete`: a text-only completion on the same server, after any job before it.
    pub fn complete(&mut self, id: String, system: String, user: String, max_tokens: u32) {
        if let Some(error) = self.refusal() {
            self.ready.push(GemmaEvent::LlmComplete {
                id,
                result: Err(error.into()),
            });
            return;
        }
        let job = Job::Complete {
            id: id.clone(),
            system,
            user,
            max_tokens,
        };
        if !self.send(job) {
            self.ready.push(GemmaEvent::LlmComplete {
                id,
                result: Err("the meeting model worker is not running".into()),
            });
        }
    }

    /// Why this host takes no job at all (a Mac too small, no data root).
    fn refusal(&self) -> Option<&'static str> {
        if self.too_small {
            Some(TOO_SMALL)
        } else if self.no_root {
            Some(NO_DATA_ROOT)
        } else {
            None
        }
    }

    pub fn status(&self) -> GemmaState {
        if self.too_small {
            return GemmaState::TooSmall;
        }
        if self.no_root {
            return GemmaState::Error(NO_DATA_ROOT.into());
        }
        match &self.state {
            Some(state) => state.clone(),
            None if assets::installed_paths(&self.root).is_some() => GemmaState::Ready,
            None => GemmaState::Absent,
        }
    }

    /// `{"type":"gemma","state":..,"pct":..,"bytes":..,"msg":..}` for the current state.
    pub fn status_json(&self) -> Value {
        let state = self.status();
        let pct = match state {
            GemmaState::Downloading(pct) => pct,
            GemmaState::Ready => 1.0,
            _ => 0.0,
        };
        let msg = match &state {
            GemmaState::Error(msg) => msg.clone(),
            GemmaState::TooSmall => TOO_SMALL.to_string(),
            _ => self.msg.clone(),
        };
        let mut out = json!({
            "type": "gemma",
            "state": state.name(),
            "pct": (pct as f64 * 1000.0).round() / 1000.0,
            "bytes": assets::total_download_bytes(),
            "msg": msg,
        });
        // the last memory reading while a job waits or runs: the bar can say "memory is tight".
        // None while the host is idle, so an old `ok:false` never lingers in later statuses.
        if let Some(reading) = self.memory.as_ref().filter(|_| self.busy()) {
            out["memory"] = memory_json(reading);
        }
        out
    }

    /// Download whatever of the runtime and model is missing (after the user agreed), reporting
    /// progress as `gemma` events. Never on a Mac too small for Gemma.
    pub fn fetch(&mut self) {
        if self.refusal().is_some() || self.outstanding.contains(&Pending::Fetch) {
            self.ready.push(GemmaEvent::Status(self.status_json()));
            return;
        }
        self.send(Job::Fetch);
    }

    /// Stop the server now, freeing its memory: the bar is done with Gemma, or its user paused
    /// or stopped the processing. A request in flight is cut short (the server is stopped,
    /// SIGCONT, SIGTERM, SIGKILL after 3 s) and answered `RELEASED`, as is every job queued
    /// before this call; a job sent after it starts the server again.
    pub fn release(&mut self) {
        let epoch = self.shared.release_epoch.fetch_add(1, Ordering::SeqCst) + 1;
        if let Some(jobs) = &self.jobs {
            let _ = jobs.send((Job::Release, epoch));
        }
    }

    /// `gemma_release` from the bar: `release`, and every Gemma span still queued in the engine
    /// (held back by a dictation, or behind a busy host) is answered `RELEASED` too, so none
    /// starts the model again after the hold ends.
    pub fn release_queued(&mut self, spans: &mut crate::meeting::MeetingSpans) -> Vec<GemmaEvent> {
        self.release();
        spans
            .drain_gemma()
            .into_iter()
            .map(|request| GemmaEvent::Span {
                id: request.id,
                body: json!({ "error": RELEASED }),
            })
            .collect()
    }

    /// While a dictation is under way: no new request goes to the server, and it is paused
    /// (SIGSTOP) once a request already in it has finished.
    pub fn set_paused(&mut self, paused: bool) {
        let mut flag = lock(&self.shared.paused);
        if *flag != paused {
            *flag = paused;
            self.shared.unpaused.notify_all();
        }
    }

    /// The running server's pid.
    pub fn server_pid(&self) -> Option<u32> {
        match self.shared.server_pid.load(Ordering::SeqCst) {
            0 => None,
            pid => Some(pid),
        }
    }

    pub fn poll(&mut self) -> Vec<GemmaEvent> {
        let mut out = std::mem::take(&mut self.ready);
        let mut reading = None;
        while let Ok(latest) = self.memory_events.try_recv() {
            reading = Some(latest);
        }
        if let Some(reading) = reading.filter(|_| self.busy()) {
            self.memory = Some(reading);
            out.push(GemmaEvent::Status(self.status_json()));
        }
        loop {
            let event = match self.events.try_recv() {
                Ok(event) => event,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    // the worker is gone: so is the sampler's reason to run
                    self.shared.request_stop();
                    if self.jobs.take().is_some() {
                        (self.log)("worker thread ended; failing the jobs it owed");
                    }
                    for pending in std::mem::take(&mut self.outstanding) {
                        out.extend(failed(pending));
                    }
                    break;
                }
            };
            match event {
                WorkerEvent::State { state, msg } => {
                    self.state = state;
                    self.msg = msg;
                    out.push(GemmaEvent::Status(self.status_json()));
                }
                WorkerEvent::Span { id, body } => {
                    self.answered(&Pending::Span(id.clone()));
                    out.push(GemmaEvent::Span { id, body });
                }
                WorkerEvent::Complete { id, result } => {
                    self.answered(&Pending::Complete(id.clone()));
                    out.push(GemmaEvent::LlmComplete { id, result });
                }
                WorkerEvent::FetchDone => self.answered(&Pending::Fetch),
            }
        }
        out
    }

    fn answered(&mut self, pending: &Pending) {
        if let Some(at) = self.outstanding.iter().position(|p| p == pending) {
            self.outstanding.remove(at);
        }
        self.shared.set_busy(!self.outstanding.is_empty());
        if self.outstanding.is_empty() {
            self.memory = None;
        }
    }

    /// Stop the worker and the server, returning within about 6 s whatever the worker is
    /// doing. A server start or a memory wait gives up at once; a request in flight gets 5 s,
    /// then the server is killed, which ends it; a download still running then is left to the
    /// process exit (its staged file is safe to abandon). Also run on drop.
    pub fn shutdown(&mut self) {
        // set first, on every path: it also ends the memory sampler (parked, or within its
        // 100 ms step)
        self.shared.request_stop();
        if let Some(sampler) = self.sampler.take() {
            let _ = sampler.join();
        }
        let Some(worker) = self.worker.take() else {
            return;
        };
        {
            let _paused = lock(&self.shared.paused);
            self.shared.unpaused.notify_all();
        }
        self.jobs = None; // the worker's channel closes
        let finished = |worker: &JoinHandle<()>, within: Duration| {
            let deadline = Instant::now() + within;
            while !worker.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(20));
            }
            worker.is_finished()
        };
        let done = finished(&worker, Duration::from_secs(5));
        #[cfg(unix)]
        let done = done || {
            if let Some(pid) = self.server_pid() {
                // Our own child, still owned by the worker: it reaps it once the request fails.
                signal(pid, libc::SIGCONT);
                signal(pid, libc::SIGKILL);
            }
            finished(&worker, Duration::from_secs(1))
        };
        if done {
            let _ = worker.join();
        } else {
            (self.log)("worker still busy at shutdown (a download): not waiting for it");
        }
    }

    fn send(&mut self, job: Job) -> bool {
        let pending = Pending::of(&job);
        let epoch = self.shared.release_epoch.load(Ordering::SeqCst);
        let sent = self
            .jobs
            .as_ref()
            .is_some_and(|jobs| jobs.send((job, epoch)).is_ok());
        if sent {
            self.outstanding.extend(pending);
            self.shared.set_busy(!self.outstanding.is_empty());
        }
        sent
    }
}

/// The sampler thread: while a job is with the worker, one memory reading every
/// `MEMORY_REPORT` (and at once when a job arrives) for the host's status; parked while the
/// host is idle; ends with the host.
fn sample_memory(shared: &Shared, readings: &mpsc::Sender<MemoryReading>) {
    let step = Duration::from_millis(100);
    let mut since = MEMORY_REPORT;
    let mut was_busy = false;
    while !shared.stopping() {
        if !shared.busy.load(Ordering::SeqCst) {
            was_busy = false;
            if !shared.wait_busy() {
                return;
            }
        }
        let busy = shared.busy.load(Ordering::SeqCst);
        if busy && (since >= MEMORY_REPORT || !was_busy) {
            let reading = lock(&shared.probe).read();
            if readings.send(reading).is_err() {
                return;
            }
            if let Some(waker) = lock(&shared.waker).as_ref() {
                let _ = waker.send(String::new());
            }
            since = Duration::ZERO;
        }
        was_busy = busy;
        std::thread::sleep(step);
        shared.wakeups.fetch_add(1, Ordering::SeqCst);
        since += step;
    }
}

/// The error answer for a job the worker could not finish.
fn failed(pending: Pending) -> Option<GemmaEvent> {
    match pending {
        Pending::Span(id) => Some(GemmaEvent::Span {
            id,
            body: json!({ "error": WORKER_FAILED }),
        }),
        Pending::Complete(id) => Some(GemmaEvent::LlmComplete {
            id,
            result: Err(WORKER_FAILED.into()),
        }),
        Pending::Fetch => None,
    }
}

impl Drop for GemmaHost {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// The worker thread: one job at a time, and the server it owns.
struct Worker {
    root: PathBuf,
    config: HostConfig,
    shared: Arc<Shared>,
    events: mpsc::Sender<WorkerEvent>,
    /// The gate's memory readings, for the host's status (the sampler sends there too).
    memory: mpsc::Sender<MemoryReading>,
    server: Option<GemmaServer>,
    /// The server is SIGSTOPped (a dictation runs).
    server_paused: bool,
    last_job: Instant,
    /// The release epoch of the job being handled.
    epoch: u64,
}

impl Worker {
    fn run(mut self, jobs: mpsc::Receiver<(Job, u64)>) {
        // A server an earlier engine left running (it crashed, or was killed) holds 3.5 GB:
        // stop it now, not at the next Gemma job.
        self.kill_stale();
        while !self.shared.stopping() {
            // With no server there is nothing to follow or stop between jobs: block.
            let next = if self.server.is_none() {
                jobs.recv().map_err(|_| RecvTimeoutError::Disconnected)
            } else {
                jobs.recv_timeout(Duration::from_millis(200))
            };
            match next {
                Ok((job, epoch)) => {
                    #[cfg(test)]
                    test_hooks::check(&job, test_hooks::Point::Worker);
                    self.epoch = epoch;
                    let pending = Pending::of(&job);
                    if self.released() && matches!(job, Job::Span(_) | Job::Complete { .. }) {
                        // queued before a release: answered without touching the server
                        self.answer_released(pending);
                        continue;
                    }
                    let outcome =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.handle(job)));
                    if outcome.is_err() {
                        self.log("a job panicked; answering it with an error");
                        self.after_panic(pending);
                    }
                    self.last_job = Instant::now();
                }
                Err(RecvTimeoutError::Timeout) => {
                    self.shared.wakeups.fetch_add(1, Ordering::SeqCst);
                    self.idle_tick();
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        self.stop_server("shutdown");
        self.shared.done.store(true, Ordering::SeqCst);
    }

    fn log(&self, line: &str) {
        (self.config.log)(line);
    }

    /// After a job panicked: answer it, and keep the server only if it still runs unpaused.
    fn after_panic(&mut self, pending: Option<Pending>) {
        match pending {
            Some(Pending::Span(id)) => self.send(WorkerEvent::Span {
                id,
                body: json!({ "error": WORKER_FAILED }),
            }),
            Some(Pending::Complete(id)) => self.send(WorkerEvent::Complete {
                id,
                result: Err(WORKER_FAILED.into()),
            }),
            Some(Pending::Fetch) => {
                self.send_state(Some(GemmaState::Error(WORKER_FAILED.into())), "");
                self.send(WorkerEvent::FetchDone);
            }
            None => {}
        }
        if self.server.is_none() {
            // a panic between the pid publish and `self.server = Some` (the child itself was
            // dropped, so stopped, on the way out): no stale pid or pidfile may outlive it
            self.forget_server();
        } else if self.server_paused {
            self.stop_server("after a failed job");
        }
    }

    /// A `release` came after the job being handled was sent.
    fn released(&self) -> bool {
        self.shared.release_epoch.load(Ordering::SeqCst) != self.epoch
    }

    fn answer_released(&self, pending: Option<Pending>) {
        match pending {
            Some(Pending::Span(id)) => self.send(WorkerEvent::Span {
                id,
                body: json!({ "error": RELEASED }),
            }),
            Some(Pending::Complete(id)) => self.send(WorkerEvent::Complete {
                id,
                result: Err(RELEASED.into()),
            }),
            _ => {}
        }
    }

    /// Fails with `RELEASED` once a release came after the job being handled.
    fn check_released(&mut self) -> Result<()> {
        if self.released() {
            self.stop_server("released");
            bail!(RELEASED);
        }
        Ok(())
    }

    fn kill_stale(&self) {
        kill_stale_server(
            &self.pidfile(),
            &server_binary(&self.root),
            &*self.config.log,
        );
    }

    fn paused(&self) -> bool {
        *lock(&self.shared.paused)
    }

    fn send(&self, event: WorkerEvent) {
        let _ = self.events.send(event);
        if let Some(waker) = lock(&self.shared.waker).as_ref() {
            let _ = waker.send(String::new());
        }
    }

    fn send_state(&self, state: Option<GemmaState>, msg: &str) {
        self.send(WorkerEvent::State {
            state,
            msg: msg.to_string(),
        });
    }

    fn handle(&mut self, job: Job) {
        #[cfg(test)]
        test_hooks::check(&job, test_hooks::Point::Handle);
        match job {
            Job::Span(request) => {
                let id = request.id.clone();
                let started = Instant::now();
                let body = match self.run_span(&request, started) {
                    Ok(body) => body,
                    Err(error) => {
                        self.log(&format!(
                            "span {id} failed after {} ms",
                            started.elapsed().as_millis()
                        ));
                        json!({ "error": format!("{error:#}") })
                    }
                };
                self.send(WorkerEvent::Span { id, body });
            }
            Job::Complete {
                id,
                system,
                user,
                max_tokens,
            } => {
                let started = Instant::now();
                let result = self
                    .ask(move |base, timeout| {
                        client::complete_text(base, &system, &user, max_tokens, timeout)
                    })
                    .map_err(|error| format!("{error:#}"));
                self.log(&format!(
                    "llm_complete {id}: {} in {} ms",
                    match &result {
                        Ok(text) => format!("{} chars", text.chars().count()),
                        Err(_) => "failed".into(),
                    },
                    started.elapsed().as_millis()
                ));
                self.send(WorkerEvent::Complete { id, result });
            }
            Job::Fetch => {
                self.fetch();
                self.send(WorkerEvent::FetchDone);
            }
            Job::Release => self.stop_server("released"),
        }
    }

    /// Between jobs: follow the dictation pause, and stop an idle server.
    fn idle_tick(&mut self) {
        let paused = *lock(&self.shared.paused);
        if let Some(server) = &self.server {
            if paused != self.server_paused {
                server.set_paused(paused);
                self.server_paused = paused;
            }
        }
        if self.server.is_some() && self.last_job.elapsed() >= self.config.idle_stop {
            self.stop_server("idle");
        }
    }

    /// Wait while a dictation runs (the server paused meanwhile); resume the server after.
    fn wait_unpaused(&mut self) -> Result<()> {
        let shared = Arc::clone(&self.shared);
        let mut paused = lock(&shared.paused);
        while *paused && !shared.stopping() && !self.released() {
            if let Some(server) = &self.server {
                if !self.server_paused {
                    server.set_paused(true);
                    self.server_paused = true;
                }
            }
            paused = shared
                .unpaused
                .wait_timeout(paused, Duration::from_millis(100))
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        drop(paused);
        if shared.stopping() {
            bail!("the engine is shutting down");
        }
        self.check_released()?;
        if self.server_paused {
            if let Some(server) = &self.server {
                server.set_paused(false);
            }
            self.server_paused = false;
        }
        Ok(())
    }

    /// One request to the server: after any dictation, with the server started if need be.
    /// The request runs on its own thread so a `release` can cut it short: the server is then
    /// stopped (which ends the request) and the job fails with `RELEASED` at once.
    fn ask(
        &mut self,
        request: impl FnOnce(&str, Duration) -> Result<String> + Send + 'static,
    ) -> Result<String> {
        // A dictation can start while the server starts or waits for memory: look again after,
        // so no request (and no model load) runs beside it.
        let base = loop {
            self.check_released()?;
            self.wait_unpaused()?;
            match self.ensure_server()? {
                Some(base) if !self.paused() => break base,
                _ => continue,
            }
        };
        self.check_released()?;
        let timeout = self.config.request_timeout;
        let (answer_tx, answer_rx) = mpsc::channel();
        let asked = std::thread::Builder::new()
            .name("phonon-gemma-request".into())
            .spawn(move || {
                let _ = answer_tx.send(request(&base, timeout));
            });
        let outcome = match asked {
            Err(error) => Err(anyhow!("could not start the request thread: {error}")),
            Ok(_) => loop {
                match answer_rx.recv_timeout(Duration::from_millis(25)) {
                    Ok(outcome) => break outcome,
                    Err(RecvTimeoutError::Timeout) => {
                        // the abandoned thread ends when the stopped server drops its socket
                        self.check_released()?;
                    }
                    Err(RecvTimeoutError::Disconnected) => {
                        break Err(anyhow!("the request thread ended without an answer"))
                    }
                }
            },
        };
        match outcome {
            Ok(text) => Ok(text),
            Err(error) => {
                if let Some(server) = self.server.as_mut() {
                    if !server.is_running() {
                        self.log("llama-server exited during a request");
                        self.forget_server();
                    }
                }
                Err(error.context("meeting model request failed"))
            }
        }
    }

    fn pidfile(&self) -> PathBuf {
        self.root.join("logs").join("gemma-server.pid")
    }

    /// The server's base URL, starting it when none runs: memory gate, a stale server from a
    /// crashed run killed first, `/health`, then a check that our child is the one answering.
    /// None when a dictation started during the memory wait: nothing was spawned.
    fn ensure_server(&mut self) -> Result<Option<String>> {
        if let Some(server) = self.server.as_mut() {
            if server.is_running() {
                return Ok(Some(server.base_url()));
            }
            self.log("llama-server had exited; starting it again");
            self.forget_server();
        }
        let paths = assets::installed_paths(&self.root)
            .ok_or_else(|| anyhow!("The meeting model is not installed"))?;
        self.memory_gate()?;
        self.check_released()?;
        if self.paused() {
            return Ok(None);
        }
        self.kill_stale();
        self.send_state(Some(GemmaState::Loading), "Starting the meeting model");
        let started = Instant::now();
        let port = match self.config.port {
            Some(port) => port,
            None => server::free_port()?,
        };
        let mut server = match GemmaServer::spawn(&paths, port) {
            Ok(server) => server,
            Err(error) => return Err(self.start_failed(error, started)),
        };
        // Recorded before the model loads, so a crash or a shutdown during the load can find it.
        let pid = server.pid().unwrap_or(0);
        self.shared.server_pid.store(pid, Ordering::SeqCst);
        publish_server_pid(&EXIT_SIGNAL_SERVER_PID, pid);
        if let Some(dir) = self.pidfile().parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let _ = std::fs::write(self.pidfile(), format!("{pid} {port}\n"));
        #[cfg(test)]
        test_hooks::after_pid_publish(&self.root);
        let shared = Arc::clone(&self.shared);
        let epoch = self.epoch;
        let ready = server
            .wait_healthy(self.config.ready_timeout, &|| {
                shared.stopping() || shared.release_epoch.load(Ordering::SeqCst) != epoch
            })
            .and_then(|()| {
                if server.is_running() {
                    Ok(())
                } else {
                    bail!(
                        "llama-server exited right after it answered; see {}",
                        paths.log.display()
                    )
                }
            });
        if let Err(error) = ready {
            drop(server); // stops the child
            self.forget_server();
            if self.released() {
                // released while it loaded: no start failure, the bar asked for this
                self.log("server start cut short (released)");
                self.send_state(None, "");
                bail!(RELEASED);
            }
            return Err(self.start_failed(error, started));
        }
        self.log(&format!(
            "server ready (pid {pid}) in {} ms",
            started.elapsed().as_millis()
        ));
        let base = server.base_url();
        self.server = Some(server);
        self.server_paused = false;
        self.send_state(None, "");
        Ok(Some(base))
    }

    /// A start failure belongs to the job that asked (its answer carries `error`): the host
    /// goes back to the files on disk (`ready`), so the next job tries again. Only a failed
    /// download leaves a sticky `error` state.
    fn start_failed(&self, error: anyhow::Error, started: Instant) -> anyhow::Error {
        self.log(&format!(
            "server did not start after {} ms",
            started.elapsed().as_millis()
        ));
        self.send_state(None, "");
        error
    }

    /// Before every server start: wait while `memory_gate_decision` says no, looking again every
    /// `MEMORY_POLL`, for at most `MEMORY_WAIT`, then fail with `not_enough_memory`. Not run
    /// with the gate off; never in the middle of a request (only a start passes here).
    fn memory_gate(&mut self) -> Result<()> {
        if !self.config.memory_gate {
            return Ok(());
        }
        let clock = &self.config.clock;
        let began = (clock.now)();
        let mut waiting = false;
        loop {
            let reading = lock(&self.shared.probe).read();
            let _ = self.memory.send(reading);
            if reading.decision.ok {
                if waiting {
                    self.log("memory is free; starting");
                    self.send_state(None, "");
                }
                return Ok(());
            }
            if self.shared.stopping() {
                bail!("the engine is shutting down");
            }
            if self.released() {
                if waiting {
                    self.send_state(None, "");
                }
                bail!(RELEASED);
            }
            if (clock.now)().saturating_duration_since(began) >= MEMORY_WAIT {
                self.log("gave up waiting for memory");
                self.send_state(None, "");
                bail!(not_enough_memory(reading.decision.have_bytes));
            }
            if !waiting {
                waiting = true;
                let i = reading.inputs;
                let mb = |bytes: Option<u64>| {
                    bytes.map_or("unknown".to_string(), |b| (b / 1_000_000).to_string())
                };
                self.log(&format!(
                    "waiting for memory ({}: {} MB reclaimable, {} MB swap free, {} MB disk free, \
                     pressure level {})",
                    reading.decision.reason.unwrap_or("?"),
                    mb(i.reclaimable_ram_bytes),
                    mb(i.swap_free_bytes),
                    mb(i.disk_free_bytes),
                    i.pressure
                        .map_or("unknown".to_string(), |level| level.to_string())
                ));
                self.send_state(Some(GemmaState::Loading), "Waiting for memory");
            }
            (clock.sleep)(MEMORY_POLL);
        }
    }

    fn forget_server(&mut self) {
        self.server = None;
        self.server_paused = false;
        let pid = self.shared.server_pid.swap(0, Ordering::SeqCst);
        clear_server_pid(&EXIT_SIGNAL_SERVER_PID, pid);
        let _ = std::fs::remove_file(self.pidfile());
    }

    fn stop_server(&mut self, reason: &str) {
        let Some(mut server) = self.server.take() else {
            return;
        };
        server.stop();
        self.forget_server();
        self.log(&format!("server stopped ({reason})"));
        self.send_state(None, "");
    }

    fn run_span(&mut self, request: &SpanRequest, started: Instant) -> Result<Value> {
        let code = match &request.engine {
            SpanEngine::Gemma { language } => language.as_str(),
            SpanEngine::Parakeet => AUTO,
        };
        let audio = SpanAudio::read(request)?;
        let mut samples = audio.samples;
        blank(&mut samples, &audio.mute);
        let planned = plan_clips(&samples, &[], &ClipOptions::default());
        let clips = prepare_clips(&samples, &planned);
        let mut out = Vec::new();
        let mut suspect_count = 0;
        // Clips whose first answer failed a guard (and were asked again), by the guard's reason.
        let mut retried: std::collections::BTreeMap<&'static str, u32> = Default::default();
        for clip in &clips {
            let (text, suspect, retry) = self.transcribe(clip, code)?;
            if let Some(reason) = retry {
                *retried.entry(reason_name(reason)).or_default() += 1;
            }
            let Some(text) = text else { continue };
            let from = clip.start as f64 / RATE as f64;
            let to = clip.end as f64 / RATE as f64;
            for sentence in sentences::split(&text, from, to) {
                let mut row = json!({
                    "start": round3(sentence.start),
                    "end": round3(sentence.end),
                    "text": sentence.text,
                });
                if suspect {
                    row["suspect"] = json!(true);
                    suspect_count += 1;
                }
                out.push(row);
            }
        }
        self.log(&format!(
            "span {}: {} clips ({} retried), {} sentences ({} suspect), {:.1} s of audio in {} ms",
            request.id,
            clips.len(),
            retried.values().sum::<u32>(),
            out.len(),
            suspect_count,
            audio.seconds,
            started.elapsed().as_millis()
        ));
        Ok(json!({
            "sentences": out,
            "quiet": clips.is_empty(),
            "audio_seconds": audio.seconds,
            "seconds": started.elapsed().as_secs_f64(),
            "model": MODEL_LABEL,
            "language": code,
            "clips": clips.len(),
            "retried": retried.values().sum::<u32>(),
            "retry_reasons": retried,
        }))
    }

    /// One clip's text, whether it is suspect, and why its first answer was asked again (None:
    /// it passed): the guarded answer, or after a failed guard one retry with the stricter
    /// prompt, else what `kept_after_failed_retry` keeps.
    fn transcribe(
        &mut self,
        clip: &PreparedClip,
        code: &str,
    ) -> Result<(Option<String>, bool, Option<guard::Reason>)> {
        let script = language(code).map_or(Script::Latin, |l| l.script);
        let clip_s = (clip.end - clip.start) as f32 / RATE as f32;
        let max_tokens = ((clip_s * 12.0).ceil() as u32).max(1);
        let wav = Arc::new(client::encode_wav_16k_mono(&clip.audio));
        let prompt = asr_prompt(code);
        let first = {
            let wav = Arc::clone(&wav);
            self.ask(move |base, timeout| {
                client::transcribe_clip(base, &wav, &prompt, max_tokens, timeout)
            })?
        };
        let first_verdict = guard::check(&first, script, clip_s);
        if first_verdict.ok {
            return Ok((Some(first_verdict.text), false, None));
        }
        let reason = first_verdict.reason;
        let strict = strict_prompt(code);
        let retry = self.ask(move |base, timeout| {
            client::transcribe_clip(base, &wav, &strict, max_tokens, timeout)
        })?;
        let retry_verdict = guard::check(&retry, script, clip_s);
        if retry_verdict.ok {
            return Ok((Some(retry_verdict.text), false, reason));
        }
        let kept = kept_after_failed_retry(&first, &first_verdict)
            .or_else(|| kept_after_failed_retry(&retry, &retry_verdict));
        Ok((kept, true, reason))
    }

    /// Download the runtime and the model where missing, with `downloading` progress.
    fn fetch(&mut self) {
        let components = [&assets::LLAMA_RUNTIME_MAC_ARM64, &assets::GEMMA_MODEL];
        let needed: Vec<_> = components
            .into_iter()
            .filter(|component| !phonon_fetch::installed(component, &self.root))
            .collect();
        if needed.is_empty() {
            self.send_state(None, "");
            return;
        }
        let total: u64 = needed
            .iter()
            .map(|c| c.download_bytes())
            .sum::<u64>()
            .max(1);
        let started = Instant::now();
        self.log(&format!("downloading {} MB", total / 1_000_000));
        self.send_state(Some(GemmaState::Downloading(0.0)), "");
        let agent = download_agent(&*self.config.log);
        let events = self.events.clone();
        let shared = Arc::clone(&self.shared);
        let (mut done_before, mut file, mut file_total, mut last_pct) = (0u64, "", 0u64, -1i64);
        for component in needed {
            let mut progress = |p: &phonon_fetch::Progress| {
                if p.file != file {
                    done_before += file_total;
                    file = p.file;
                }
                file_total = p.total_bytes;
                let fraction = ((done_before + p.done_bytes) as f64 / total as f64).min(1.0);
                let pct = (fraction * 100.0) as i64;
                if pct != last_pct {
                    last_pct = pct;
                    let _ = events.send(WorkerEvent::State {
                        state: Some(GemmaState::Downloading(fraction as f32)),
                        msg: p.line(),
                    });
                    if let Some(waker) = lock(&shared.waker).as_ref() {
                        let _ = waker.send(String::new());
                    }
                }
            };
            if let Err(error) = (self.config.fetch)(component, &self.root, &agent, &mut progress) {
                self.log(&format!(
                    "download failed after {} s",
                    started.elapsed().as_secs()
                ));
                self.send_state(
                    Some(GemmaState::Error(format!("Download failed: {error:#}"))),
                    "",
                );
                return;
            }
            done_before += file_total;
            file_total = 0;
            file = "";
        }
        self.log(&format!("downloaded in {} s", started.elapsed().as_secs()));
        self.send_state(None, "");
    }
}

/// A guard reason as a span answer counts it (`retry_reasons`).
fn reason_name(reason: guard::Reason) -> &'static str {
    match reason {
        guard::Reason::Loop => "loop",
        guard::Reason::WrongScript => "wrong_script",
        guard::Reason::OverCap => "over_cap",
        guard::Reason::Empty => "empty",
    }
}

/// What to keep when the retry also failed the guard: the first answer as it came (the guard's
/// cut can turn "very very very very good" into "very"), except a loop whose cut text is
/// non-empty, which keeps the cut. Nothing for an empty answer.
fn kept_after_failed_retry(raw: &str, verdict: &guard::Verdict) -> Option<String> {
    let text = if verdict.reason == Some(guard::Reason::Loop) && !verdict.text.is_empty() {
        verdict.text.trim()
    } else {
        raw.trim()
    };
    (!text.is_empty()).then(|| text.to_string())
}

/// The retry prompt: the ASR prompt plus "Output only the transcript, in {Language} script, no
/// translation." (Auto and unknown codes name no script.)
fn strict_prompt(code: &str) -> String {
    match language(code).filter(|l| l.code != AUTO) {
        Some(l) => format!(
            "{} Output only the transcript, in {} script, no translation.",
            asr_prompt(code),
            l.prompt_name
        ),
        None => format!(
            "{} Output only the transcript, no translation.",
            asr_prompt(code)
        ),
    }
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// A span's audio at 16 kHz with its mute ranges converted to the same clock.
struct SpanAudio {
    samples: Vec<f32>,
    mute: Vec<Range<usize>>,
    /// The span's length on the track's own clock.
    seconds: f64,
}

impl SpanAudio {
    /// Track samples `start_sample..end_sample` from the chunk WAVs that cover them (as the
    /// Parakeet sidecar's `read_span`: a stretch no chunk covers is silence), resampled to
    /// 16 kHz, with the mute ranges (track samples, any bounds) clamped into the span and
    /// converted by the same ratio.
    fn read(request: &SpanRequest) -> Result<SpanAudio> {
        let (start, end) = (request.start_sample, request.end_sample);
        if end <= start {
            bail!("empty span");
        }
        if end - start > MAX_SPAN_SAMPLES {
            bail!("span is too long");
        }
        let len = (end - start) as usize;
        let mut chunks: Vec<(i64, PathBuf)> = request
            .chunks
            .as_array()
            .ok_or_else(|| anyhow!("meeting span chunks are not a list"))?
            .iter()
            .map(|chunk| {
                let path = chunk["path"]
                    .as_str()
                    .ok_or_else(|| anyhow!("chunk without a path"))?;
                let first = chunk["start_sample"].as_i64().unwrap_or(0);
                Ok((first, PathBuf::from(path)))
            })
            .collect::<Result<_>>()?;
        chunks.sort_by_key(|(first, _)| *first);
        let mut track = vec![0.0f32; len];
        let mut rate = None;
        for (first, path) in &chunks {
            let (chunk_rate, samples) = read_wav_mono(path)?;
            if rate.is_some_and(|r| r != chunk_rate) {
                bail!("meeting chunks disagree on the sample rate");
            }
            rate = Some(chunk_rate);
            let lo = start.max(*first);
            let hi = end.min(first.saturating_add(samples.len() as i64));
            if hi <= lo {
                continue;
            }
            let from = (lo - first) as usize;
            let at = (lo - start) as usize;
            let n = (hi - lo) as usize;
            track[at..at + n].copy_from_slice(&samples[from..from + n]);
        }
        let rate = rate.ok_or_else(|| anyhow!("no chunk covers the span"))?;
        let samples = resample_linear(&track, rate, RATE);
        let out_len = samples.len();
        let to_16k = |track_index: i64, round_up: bool| -> usize {
            let scaled = track_index as u128 * RATE as u128;
            let index = if round_up {
                scaled.div_ceil(rate as u128)
            } else {
                scaled / rate as u128
            };
            (index as usize).min(out_len)
        };
        let mute = request
            .mute
            .iter()
            .filter_map(|range| {
                let from = range.start.saturating_sub(start).clamp(0, len as i64);
                let to = range.end.saturating_sub(start).clamp(0, len as i64);
                let (from, to) = (to_16k(from, false), to_16k(to, true));
                (to > from).then_some(from..to)
            })
            .collect();
        Ok(SpanAudio {
            samples,
            mute,
            seconds: round3(len as f64 / rate as f64),
        })
    }
}

/// A 16-bit PCM WAV's rate and mono samples (channels averaged).
fn read_wav_mono(path: &Path) -> Result<(u32, Vec<f32>)> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        bail!("{} is not a WAV file", path.display());
    }
    let (mut cursor, mut format, mut data) = (12usize, None, None);
    while cursor + 8 <= bytes.len() {
        let id = &bytes[cursor..cursor + 4];
        let size = u32::from_le_bytes(bytes[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
        let body = cursor + 8;
        let end = body.saturating_add(size).min(bytes.len());
        if id == b"fmt " && end >= body + 16 {
            let u16_at = |i: usize| u16::from_le_bytes([bytes[body + i], bytes[body + i + 1]]);
            let rate = u32::from_le_bytes(bytes[body + 4..body + 8].try_into().unwrap());
            format = Some((u16_at(0), u16_at(2), rate, u16_at(14)));
        } else if id == b"data" {
            data = Some(&bytes[body..end]);
        }
        cursor = body.saturating_add(size).saturating_add(size % 2);
    }
    let (kind, channels, rate, bits) =
        format.ok_or_else(|| anyhow!("{} has no format chunk", path.display()))?;
    if kind != 1 || bits != 16 || channels == 0 || rate == 0 {
        bail!("meeting chunks must be 16-bit PCM");
    }
    let data = data.ok_or_else(|| anyhow!("{} has no data chunk", path.display()))?;
    let channels = channels as usize;
    let samples = data
        .chunks_exact(2 * channels)
        .map(|frame| {
            frame
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                .sum::<f32>()
                / channels as f32
        })
        .collect();
    Ok((rate, samples))
}

/// Linear resample, as the Parakeet sidecar's `resample_linear` (`np.interp` on a
/// `duration * rate` grid).
fn resample_linear(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    let n = (samples.len() as u64 * to as u64 / from as u64) as usize;
    let last = samples.len() - 1;
    (0..n)
        .map(|i| {
            let position = i as f64 * from as f64 / to as f64;
            let at = position.floor() as usize;
            if at >= last {
                return samples[last];
            }
            let frac = (position - at as f64) as f32;
            samples[at] + (samples[at + 1] - samples[at]) * frac
        })
        .collect()
}

/// One clip as sent: `start..end` on the span's 16 kHz clock, and its audio (long pauses cut).
#[derive(Debug)]
struct PreparedClip {
    start: usize,
    end: usize,
    audio: Vec<f32>,
}

fn frame_is_speech(frame: &[f32]) -> bool {
    let mean_sq = frame.iter().map(|x| x * x).sum::<f32>() / frame.len().max(1) as f32;
    20.0 * mean_sq.sqrt().log10() > GATE_DBFS
}

/// The planned clips, each tightened to its last speech frame, padded by `PAD` either side
/// (within the span and never into a neighbour), with long internal pauses cut; a clip with
/// fewer than `MIN_SPEECH_FRAMES` speech frames is dropped.
fn prepare_clips(samples: &[f32], planned: &[phonon_gemma::clips::Clip]) -> Vec<PreparedClip> {
    let mut out = Vec::new();
    let mut previous_end = 0usize;
    for (i, clip) in planned.iter().enumerate() {
        let frames: Vec<bool> = samples[clip.start..clip.end]
            .chunks(FRAME)
            .map(frame_is_speech)
            .collect();
        let speech = frames.iter().filter(|&&s| s).count();
        let last = frames.iter().rposition(|&s| s).unwrap_or(0);
        let tight_end = (clip.start + (last + 1) * FRAME).min(clip.end);
        let next_start = planned.get(i + 1).map_or(samples.len(), |n| n.start);
        let start = clip.start.saturating_sub(PAD).max(previous_end);
        let end = (tight_end + PAD).min(next_start).min(samples.len());
        previous_end = end;
        if speech < MIN_SPEECH_FRAMES || end <= start {
            continue;
        }
        out.push(PreparedClip {
            start,
            end,
            audio: cut_long_pauses(&samples[start..end]),
        });
    }
    out
}

/// Each run of `LONG_PAUSE_FRAMES` or more silent frames keeps only `KEEP_PAUSE_FRAMES` at
/// each end.
fn cut_long_pauses(audio: &[f32]) -> Vec<f32> {
    let frames: Vec<&[f32]> = audio.chunks(FRAME).collect();
    let silent: Vec<bool> = frames.iter().map(|f| !frame_is_speech(f)).collect();
    let mut out = Vec::with_capacity(audio.len());
    let mut i = 0;
    while i < frames.len() {
        if !silent[i] {
            out.extend_from_slice(frames[i]);
            i += 1;
            continue;
        }
        let run_end = (i..frames.len())
            .find(|&j| !silent[j])
            .unwrap_or(frames.len());
        let run = run_end - i;
        if run >= LONG_PAUSE_FRAMES {
            for frame in &frames[i..i + KEEP_PAUSE_FRAMES] {
                out.extend_from_slice(frame);
            }
            for frame in &frames[run_end - KEEP_PAUSE_FRAMES..run_end] {
                out.extend_from_slice(frame);
            }
        } else {
            for frame in &frames[i..run_end] {
                out.extend_from_slice(frame);
            }
        }
        i = run_end;
    }
    out
}

/// The https agent for the downloads: the system's TLS (Security.framework), and
/// `AgentBuilder::new()`, which reads no proxy settings from the environment.
fn download_agent(log: &dyn Fn(&str)) -> ureq::Agent {
    let mut builder = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(60))
        .user_agent(concat!("phonon/", env!("CARGO_PKG_VERSION")));
    match native_tls::TlsConnector::new() {
        Ok(connector) => builder = builder.tls_connector(Arc::new(connector)),
        Err(_) => log("system TLS is unavailable"),
    }
    builder.build()
}

/// The `llama-server` this host runs: the shared runtime's binary under the data root.
fn server_binary(root: &Path) -> PathBuf {
    root.join(assets::LLAMA_RUNTIME_MAC_ARM64.dir)
        .join(assets::LLAMA_RUNTIME_MAC_ARM64.sentinel)
}

/// Kill the `llama-server` an earlier, crashed engine left running (`pidfile`: "pid port"), so
/// two copies of the model never sit in memory. Only a process whose command line runs our
/// binary (`server`, the full path) with our `--port` is signalled: the bar's cleanup runtime
/// uses the same binary on another port, a user's own llama.cpp another path, and a pid since
/// reused by anything else matches neither.
fn kill_stale_server(pidfile: &Path, server: &Path, log: &dyn Fn(&str)) {
    let Ok(text) = std::fs::read_to_string(pidfile) else {
        return;
    };
    let _ = std::fs::remove_file(pidfile);
    #[cfg(unix)]
    {
        let mut fields = text.split_whitespace();
        let pid = fields.next().and_then(|f| f.parse::<u32>().ok());
        let port = fields.next().and_then(|f| f.parse::<u16>().ok());
        let (Some(pid), Some(port)) = (pid, port) else {
            return;
        };
        if pid <= 1 || pid == std::process::id() || !process_exists(pid) {
            return;
        }
        let command = std::process::Command::new("/bin/ps")
            .args(["-o", "command=", "-p", &pid.to_string()])
            .output()
            .map(|out| String::from_utf8_lossy(&out.stdout).into_owned())
            .unwrap_or_default();
        if !runs_our_server(&command, server, port) {
            log(&format!(
                "pidfile names pid {pid}, not our llama-server: left alone"
            ));
            return;
        }
        log(&format!(
            "stopping llama-server pid {pid} left by an earlier run"
        ));
        signal(pid, libc::SIGCONT);
        signal(pid, libc::SIGTERM);
        let deadline = Instant::now() + Duration::from_secs(3);
        while process_exists(pid) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(25));
        }
        if process_exists(pid) {
            signal(pid, libc::SIGKILL);
        }
    }
    #[cfg(not(unix))]
    let _ = (text, server, log);
}

/// `command` (a `ps -o command=` line) names `server` as a whole path and carries `--port <port>`.
#[cfg(any(unix, test))]
fn runs_our_server(command: &str, server: &Path, port: u16) -> bool {
    let path = server.to_string_lossy();
    let names_path = !path.is_empty()
        && command.match_indices(path.as_ref()).any(|(at, _)| {
            command[at + path.len()..]
                .chars()
                .next()
                .is_none_or(char::is_whitespace)
        });
    let port = port.to_string();
    let words: Vec<&str> = command.split_whitespace().collect();
    let on_port = words.windows(2).any(|w| w[0] == "--port" && w[1] == port);
    names_path && on_port
}

#[cfg(unix)]
fn process_exists(pid: u32) -> bool {
    // SAFETY: kill(2) with signal 0 only checks that the pid exists.
    unsafe { libc::kill(pid as i32, 0) == 0 }
}

#[cfg(unix)]
fn signal(pid: u32, sig: i32) {
    // SAFETY: kill(2) has no memory effects; callers check what the pid is first.
    unsafe {
        libc::kill(pid as i32, sig);
    }
}

/// The running server's pid for the engine's exit-signal handler, 0 when none: an engine killed
/// by SIGTERM (the bar's quit) never runs `GemmaHost::shutdown`, and `llama-server` (stdin
/// null) does not watch its parent, so without this it outlives the engine with its 3.4 GB,
/// frozen if a dictation had paused it. Published where `Shared::server_pid` is.
static EXIT_SIGNAL_SERVER_PID: AtomicU32 = AtomicU32::new(0);

fn publish_server_pid(slot: &AtomicU32, pid: u32) {
    if pid != 0 {
        slot.store(pid, Ordering::SeqCst);
    }
}

/// Clears `slot` only while it still names `pid`: another host's server is left published.
fn clear_server_pid(slot: &AtomicU32, pid: u32) {
    if pid != 0 {
        let _ = slot.compare_exchange(pid, 0, Ordering::SeqCst, Ordering::SeqCst);
    }
}

/// What the exit-signal handler sends a published pid: SIGCONT (a server a dictation paused is
/// resumed first, as every stop here does), then SIGKILL. Nothing for no pid, pid 1, or a pid
/// that would read as a process group.
#[cfg(unix)]
fn exit_signals(pid: u32) -> &'static [libc::c_int] {
    if pid <= 1 || pid > i32::MAX as u32 {
        &[]
    } else {
        &[libc::SIGCONT, libc::SIGKILL]
    }
}

/// SIGTERM, SIGINT or SIGHUP to the engine: kill the published server, then die of the signal
/// as before. Only async-signal-safe work: an atomic load, kill(2), signal(2), raise(3).
#[cfg(unix)]
extern "C" fn on_exit_signal(sig: libc::c_int) {
    let pid = EXIT_SIGNAL_SERVER_PID.load(Ordering::SeqCst);
    for &each in exit_signals(pid) {
        // SAFETY: kill(2) is async-signal-safe and touches no memory of ours.
        unsafe {
            libc::kill(pid as libc::pid_t, each);
        }
    }
    // SAFETY: both are async-signal-safe; the default action ends the process.
    unsafe {
        libc::signal(sig, libc::SIG_DFL);
        libc::raise(sig);
    }
}

/// For `phonon engine`: on SIGTERM, SIGINT and SIGHUP, kill the Gemma server before the
/// engine dies. A no-op off unix.
pub fn install_exit_signal_handlers() {
    #[cfg(unix)]
    for sig in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
        // SAFETY: a zeroed sigaction with an empty mask and our extern "C" handler is valid.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_exit_signal as extern "C" fn(libc::c_int) as usize;
            libc::sigemptyset(&mut action.sa_mask);
            action.sa_flags = 0;
            libc::sigaction(sig, &action, std::ptr::null_mut());
        }
    }
}

/// Reclaimable bytes (`reclaimable_bytes_vm_stat`): what the system can hand out without paging,
/// counted as the bar's `MeetingCleanupMemory.availableBytes()` counts it from the kernel's
/// counters. None off macOS or on failure.
pub fn available_memory_bytes() -> Option<u64> {
    let out = std::process::Command::new("/usr/bin/vm_stat")
        .output()
        .ok()?;
    parse_vm_stat(&String::from_utf8_lossy(&out.stdout))
}

/// Free swap (`sysctl -n vm.swapusage`'s "free = ..."); None when it cannot be read.
pub fn swap_free_bytes() -> Option<u64> {
    let out = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "vm.swapusage"])
        .output()
        .ok()?;
    parse_swapusage(&String::from_utf8_lossy(&out.stdout))
}

/// `total = 2048.00M  used = 1000.00M  free = 1048.00M  (encrypted)`: the free figure in bytes
/// (K, M, G suffixes in powers of 1024).
fn parse_swapusage(out: &str) -> Option<u64> {
    let rest = out.split("free =").nth(1)?.trim_start();
    let token = rest.split_whitespace().next()?;
    let (number, unit) = token.split_at(token.find(|c: char| c.is_ascii_alphabetic())?);
    let value: f64 = number.parse().ok()?;
    let scale = match unit {
        "K" => 1u64 << 10,
        "M" => 1 << 20,
        "G" => 1 << 30,
        "T" => 1 << 40,
        _ => return None,
    };
    Some((value * scale as f64).round() as u64)
}

/// Free bytes on the boot volume (`statvfs("/")`, blocks available to a user); None on failure.
pub fn disk_free_bytes() -> Option<u64> {
    #[cfg(unix)]
    {
        let mut stats: libc::statvfs = unsafe { std::mem::zeroed() };
        let root = std::ffi::CString::new("/").ok()?;
        if unsafe { libc::statvfs(root.as_ptr(), &mut stats) } != 0 {
            return None;
        }
        Some(stats.f_bavail as u64 * stats.f_frsize as u64)
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// One value of a `PHONON_GEMMA_FAKE_MEMORY` spec (`ram=..,swap=..,disk=..,pressure=..`, or
/// `@<file>` holding it); None when the key is missing or the file cannot be read.
fn fake_memory_value(spec: &str, key: &str) -> Option<u64> {
    let text = match spec.strip_prefix('@') {
        Some(path) => std::fs::read_to_string(path).ok()?,
        None => spec.to_string(),
    };
    text.trim().split(',').find_map(|pair| {
        let (k, v) = pair.split_once('=')?;
        (k.trim() == key).then(|| v.trim().parse().ok()).flatten()
    })
}

/// The pressure level of a `PHONON_GEMMA_FAKE_MEMORY` spec.
fn fake_pressure(spec: &str) -> Option<u32> {
    u32::try_from(fake_memory_value(spec, "pressure")?).ok()
}

/// macOS's memory-pressure level (`sysctl -n kern.memorystatus_vm_pressure_level`): 1 normal,
/// 2 warn, 4 critical. None when it cannot be read.
pub fn memory_pressure_level() -> Option<u32> {
    let out = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "kern.memorystatus_vm_pressure_level"])
        .output()
        .ok()?;
    parse_pressure_level(&String::from_utf8_lossy(&out.stdout))
}

fn parse_pressure_level(out: &str) -> Option<u32> {
    out.trim().parse().ok()
}

/// The one line the engine logs at start when `PHONON_GEMMA_MEMORY_GATE` is set (a developer
/// switch the bar's environment passes through): the mode word only, never the fake readings.
fn memory_gate_notice(value: Option<&str>) -> Option<String> {
    Some(match value? {
        "off" => "PHONON_GEMMA_MEMORY_GATE=off: the memory gate is off".to_string(),
        "fake" => "PHONON_GEMMA_MEMORY_GATE=fake: the memory gate reads PHONON_GEMMA_FAKE_MEMORY"
            .to_string(),
        _ => "PHONON_GEMMA_MEMORY_GATE is set to an unknown mode: the gate stays on".to_string(),
    })
}

/// `PHONON_GEMMA_MEMORY_GATE`: only the exact value `off` turns the gate off.
fn memory_gate_off(value: Option<&str>) -> bool {
    value == Some("off")
}

fn parse_vm_stat(out: &str) -> Option<u64> {
    let page: u64 = out
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let count = |label: &str| -> Option<u64> {
        out.lines()
            .find_map(|line| line.trim().strip_prefix(label))
            .and_then(|rest| rest.trim().trim_end_matches('.').parse().ok())
    };
    Some(reclaimable_bytes_vm_stat(
        count("Pages free:")?,
        count("Pages speculative:")?,
        count("Pages inactive:")?,
        count("Pages purgeable:").unwrap_or(0),
        page,
    ))
}

/// Reclaimable bytes from `vm_stat`'s lines. `vm_stat` prints "Pages free" as the kernel's
/// `free_count` minus `speculative_count`, so free + speculative here is the kernel's
/// `free_count` once (the bar adds `free_count + inactive + purgeable` from host_statistics64;
/// `fixtures/memory_counts.json` checks that both give the same bytes).
fn reclaimable_bytes_vm_stat(
    free_shown: u64,
    speculative: u64,
    inactive: u64,
    purgeable: u64,
    page: u64,
) -> u64 {
    (free_shown + speculative + inactive + purgeable) * page
}

/// Lets a test make a job panic inside `handle` (caught) or in the worker loop (kills it).
#[cfg(test)]
mod test_hooks {
    use super::{lock, Job};
    use std::sync::Mutex;

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub enum Point {
        Handle,
        Worker,
    }

    pub static PANICS: Mutex<Vec<(String, Point)>> = Mutex::new(Vec::new());
    /// Data roots whose server start panics right after the pid is published.
    pub static PANIC_AFTER_PID: Mutex<Vec<std::path::PathBuf>> = Mutex::new(Vec::new());

    pub fn after_pid_publish(root: &std::path::Path) {
        if lock(&PANIC_AFTER_PID).iter().any(|r| r == root) {
            panic!("test hook: server start panics after the pid publish");
        }
    }

    pub fn check(job: &Job, point: Point) {
        let id = match job {
            Job::Span(request) => request.id.as_str(),
            Job::Complete { id, .. } => id.as_str(),
            _ => return,
        };
        let hit = lock(&PANICS).iter().any(|(i, p)| i == id && *p == point);
        if hit {
            panic!("test hook: job panics at {point:?}");
        }
    }
}

#[cfg(test)]
#[path = "gemma_tests.rs"]
mod tests;
