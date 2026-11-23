//! Test helpers shared with other crates (cargo feature `test-support`): a fake HTTP responder
//! standing in for `llama-server`'s `/v1/chat/completions` and `/health`, and shell scripts
//! standing in for the `llama-server` binary itself.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

/// How the fake answers `POST /v1/chat/completions`.
#[derive(Clone)]
enum Reply {
    Content(String),
    /// Content with `finish_reason: "length"` (the answer hit `max_tokens`).
    Truncated(String),
    Status(u16),
    Stall(Duration),
}

struct Shared {
    reply: Mutex<Reply>,
    bodies: Mutex<Vec<String>>,
    ready: AtomicBool,
    stop: AtomicBool,
}

/// A fake llama-server on `127.0.0.1:<free port>`. It records every request body, answers
/// `GET /health` (200 `{"status":"ok"}` once ready, 503 before) and `POST` with the canned reply.
pub struct FakeHttp {
    port: u16,
    shared: Arc<Shared>,
}

impl FakeHttp {
    /// Answers every completion with `content` as `choices[0].message.content`.
    pub fn with_content(content: &str) -> FakeHttp {
        FakeHttp::spawn(Reply::Content(content.to_string()))
    }

    /// Answers every completion with HTTP `status` and an empty JSON error body.
    /// Answers with `content` cut at the token limit (`finish_reason: "length"`).
    pub fn with_truncated(content: &str) -> FakeHttp {
        FakeHttp::spawn(Reply::Truncated(content.to_string()))
    }

    pub fn with_status(status: u16) -> FakeHttp {
        FakeHttp::spawn(Reply::Status(status))
    }

    /// Holds every completion for `delay` before answering (for timeout tests).
    pub fn stalling(delay: Duration) -> FakeHttp {
        FakeHttp::spawn(Reply::Stall(delay))
    }

    fn spawn(reply: Reply) -> FakeHttp {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind fake responder");
        let port = listener.local_addr().expect("local addr").port();
        let shared = Arc::new(Shared {
            reply: Mutex::new(reply),
            bodies: Mutex::new(Vec::new()),
            ready: AtomicBool::new(true),
            stop: AtomicBool::new(false),
        });
        let acceptor = Arc::clone(&shared);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                if acceptor.stop.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(stream) = stream else { continue };
                let conn = Arc::clone(&acceptor);
                std::thread::spawn(move || {
                    let _ = serve(stream, &conn);
                });
            }
        });
        FakeHttp { port, shared }
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// While not ready, `/health` answers 503 (a model still loading).
    pub fn set_ready(&self, ready: bool) {
        self.shared.ready.store(ready, Ordering::SeqCst);
    }

    /// The bodies of every `POST` received so far.
    pub fn bodies(&self) -> Vec<String> {
        self.shared.bodies.lock().unwrap().clone()
    }
}

impl Drop for FakeHttp {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        // Wake the blocked accept so the thread sees the flag and ends.
        let _ = TcpStream::connect(("127.0.0.1", self.port));
    }
}

fn serve(stream: TcpStream, shared: &Shared) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    reader.read_line(&mut request_line)?;
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; content_length];
    reader.read_exact(&mut body)?;
    let mut out = stream;

    if request_line.starts_with("GET /health") {
        return if shared.ready.load(Ordering::SeqCst) {
            respond(&mut out, 200, "{\"status\":\"ok\"}")
        } else {
            respond(&mut out, 503, "{\"error\":{\"message\":\"Loading model\"}}")
        };
    }

    shared
        .bodies
        .lock()
        .unwrap()
        .push(String::from_utf8_lossy(&body).into_owned());
    let reply = shared.reply.lock().unwrap().clone();
    match reply {
        Reply::Content(text) => {
            let json = serde_json::json!({"choices": [{"message": {"content": text}}]});
            respond(&mut out, 200, &json.to_string())
        }
        Reply::Truncated(text) => {
            let json = serde_json::json!(
                {"choices": [{"message": {"content": text}, "finish_reason": "length"}]}
            );
            respond(&mut out, 200, &json.to_string())
        }
        Reply::Status(code) => respond(&mut out, code, "{\"error\":{\"message\":\"fake\"}}"),
        Reply::Stall(delay) => {
            std::thread::sleep(delay);
            respond(
                &mut out,
                200,
                "{\"choices\":[{\"message\":{\"content\":\"late\"}}]}",
            )
        }
    }
}

fn respond(out: &mut TcpStream, status: u16, body: &str) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        503 => "Service Unavailable",
        _ => "Error",
    };
    write!(
        out,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    out.flush()?;
    let _ = out.shutdown(Shutdown::Both);
    Ok(())
}

/// The fake scripts, each written once per test process. macOS assesses every new executable
/// file on its first exec (about 0.5 s, and over 7 s while other test binaries write theirs), so
/// a test links the one copy into its own directory instead of writing a new file: a hard link
/// is the same file, already assessed.
#[derive(Clone, Copy)]
enum Fake {
    Server,
    Failing,
    Stubborn,
}

impl Fake {
    fn body(self) -> &'static str {
        match self {
            Fake::Server => {
                "if [ \"$1\" = \"--version\" ]; then echo 'version: fake'; exit 0; fi\n\
                 exec sleep 600"
            }
            Fake::Failing => "echo 'error: failed to load model' >&2\nexit 1",
            Fake::Stubborn => "trap '' TERM\ntouch \"$0.armed\"\nexec sleep 600",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Fake::Server => "llama-server",
            Fake::Failing => "llama-server-failing",
            Fake::Stubborn => "llama-server-stubborn",
        }
    }

    /// The one copy of this script for the whole test process.
    fn original(self) -> &'static Path {
        static SERVER: OnceLock<PathBuf> = OnceLock::new();
        static FAILING: OnceLock<PathBuf> = OnceLock::new();
        static STUBBORN: OnceLock<PathBuf> = OnceLock::new();
        let cell = match self {
            Fake::Server => &SERVER,
            Fake::Failing => &FAILING,
            Fake::Stubborn => &STUBBORN,
        };
        cell.get_or_init(|| {
            let dir = std::env::temp_dir()
                .join(format!("phonon-gemma-fake-scripts-{}", std::process::id()));
            write_script(&dir, self.name(), self.body())
        })
    }

    /// `dir/<name>`: a hard link to the one copy (a fresh copy where linking fails).
    fn install(self, dir: &Path) -> PathBuf {
        std::fs::create_dir_all(dir).expect("create script dir");
        let path = dir.join(self.name());
        let _ = std::fs::remove_file(&path);
        if std::fs::hard_link(self.original(), &path).is_err() {
            return write_script(dir, self.name(), self.body());
        }
        path
    }
}

#[cfg(unix)]
fn write_script(dir: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir).expect("create script dir");
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write script");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod script");
    path
}

#[cfg(not(unix))]
fn write_script(dir: &Path, name: &str, body: &str) -> PathBuf {
    std::fs::create_dir_all(dir).expect("create script dir");
    let path = dir.join(name);
    std::fs::write(&path, body).expect("write script");
    path
}

/// A fake `llama-server` that answers `--version` and otherwise stays alive (as the same pid,
/// via `exec`) until it is signalled.
pub fn fake_llama_server_script(dir: &Path) -> PathBuf {
    Fake::Server.install(dir)
}

/// A fake `llama-server` that prints an error and exits 1 at once (a bad model path, say).
/// Named `llama-server-failing`; `fake_llama_server_failing_as_server` puts it where a data root's
/// `llama-server` goes.
pub fn fake_llama_server_failing_script(dir: &Path) -> PathBuf {
    Fake::Failing.install(dir)
}

/// The failing fake under the name `llama-server` in `dir` (replacing what is there).
pub fn fake_llama_server_failing_as_server(dir: &Path) -> PathBuf {
    let failing = Fake::Failing.original();
    std::fs::create_dir_all(dir).expect("create script dir");
    let path = dir.join(Fake::Server.name());
    let _ = std::fs::remove_file(&path);
    if std::fs::hard_link(failing, &path).is_err() {
        return write_script(dir, Fake::Server.name(), Fake::Failing.body());
    }
    path
}

/// A fake `llama-server` that ignores SIGTERM, so only SIGKILL stops it. Once SIGTERM is
/// ignored it creates `<script path>.armed`, so a test can wait for that before stopping it.
pub fn fake_llama_server_stubborn_script(dir: &Path) -> PathBuf {
    let path = Fake::Stubborn.install(dir);
    let _ = std::fs::remove_file(format!("{}.armed", path.display()));
    path
}
