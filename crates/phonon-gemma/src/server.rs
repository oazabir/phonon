//! Starts, pauses and stops the pinned `llama-server` that serves Gemma on 127.0.0.1.

use std::fs::File;
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

/// Where the pinned server, the model, its audio projector and the server's stderr log live.
#[derive(Debug, Clone)]
pub struct ServerPaths {
    pub server: PathBuf,
    pub model: PathBuf,
    pub mmproj: PathBuf,
    pub log: PathBuf,
}

/// A running `llama-server` child. Dropping it stops the child.
pub struct GemmaServer {
    child: Option<Child>,
    port: u16,
    log: PathBuf,
}

impl GemmaServer {
    /// Spawns `llama-server` on `127.0.0.1:<port>` and waits until `/health` answers
    /// `{"status":"ok"}`. Fails at once if the child exits, and after `ready_timeout` otherwise;
    /// on any failure the child is gone. The server's stderr and stdout go to `paths.log`.
    pub fn start(paths: &ServerPaths, port: u16, ready_timeout: Duration) -> Result<GemmaServer> {
        let mut server = GemmaServer::spawn(paths, port)?;
        server.wait_healthy(ready_timeout, &|| false)?;
        Ok(server)
    }

    /// Spawns `llama-server` without waiting for it, so a caller can record its pid before the
    /// model loads. Follow with `wait_healthy`.
    pub fn spawn(paths: &ServerPaths, port: u16) -> Result<GemmaServer> {
        if let Some(dir) = paths.log.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let log =
            File::create(&paths.log).with_context(|| format!("create {}", paths.log.display()))?;
        let log_err = log.try_clone().context("clone log handle")?;
        let child = Command::new(&paths.server)
            .arg("-m")
            .arg(&paths.model)
            .arg("--mmproj")
            .arg(&paths.mmproj)
            .args(["-ngl", "99", "--jinja", "--reasoning", "off"])
            .args(["--host", "127.0.0.1", "--port"])
            .arg(port.to_string())
            .args(["-c", "4096"])
            .stdin(Stdio::null())
            .stdout(log)
            .stderr(log_err)
            .spawn()
            .with_context(|| format!("start {}", paths.server.display()))?;
        // From here the handle owns the child: dropping it stops it.
        Ok(GemmaServer {
            child: Some(child),
            port,
            log: paths.log.clone(),
        })
    }

    /// Waits until `/health` answers `{"status":"ok"}`. Fails at once if the child exits or
    /// `abort()` turns true, and after `ready_timeout` otherwise; on failure the caller drops
    /// the handle, which stops the child.
    pub fn wait_healthy(
        &mut self,
        ready_timeout: Duration,
        abort: &dyn Fn() -> bool,
    ) -> Result<()> {
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(2))
            .build();
        let health = format!("{}/health", self.base_url());
        let deadline = Instant::now() + ready_timeout;
        loop {
            if let Some(child) = self.child.as_mut() {
                if let Some(status) = child.try_wait().context("check llama-server")? {
                    self.child = None;
                    bail!(
                        "llama-server exited before it was ready ({status}); see {}",
                        self.log.display()
                    );
                }
            }
            if abort() {
                bail!("llama-server start abandoned");
            }
            if health_ok(&agent, &health) {
                return Ok(());
            }
            if Instant::now() >= deadline {
                bail!(
                    "llama-server was not ready within {} s; see {}",
                    ready_timeout.as_secs(),
                    self.log.display()
                );
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// The child's process id while it runs.
    pub fn pid(&self) -> Option<u32> {
        self.child.as_ref().map(Child::id)
    }

    /// True while the child runs. An exited child is reaped here and the handle forgets it, so
    /// a caller can re-check after `/health` answered (another process could hold the port).
    pub fn is_running(&mut self) -> bool {
        match self.child.as_mut().map(Child::try_wait) {
            Some(Ok(None)) => true,
            Some(_) => {
                self.child = None;
                false
            }
            None => false,
        }
    }

    /// Freezes (SIGSTOP) or resumes (SIGCONT) the server so it takes no CPU or GPU while paused.
    /// A no-op off unix, and when the child is gone.
    pub fn set_paused(&self, paused: bool) {
        #[cfg(unix)]
        if let Some(pid) = self.pid() {
            signal(pid, if paused { libc::SIGSTOP } else { libc::SIGCONT });
        }
        #[cfg(not(unix))]
        let _ = paused;
    }

    /// SIGTERM, then SIGKILL if it is still running after 3 s; then reaps it. Safe to repeat.
    pub fn stop(&mut self) {
        let Some(mut child) = self.child.take() else {
            return;
        };
        #[cfg(unix)]
        {
            // A stopped process queues SIGTERM without acting on it, so resume it first.
            signal(child.id(), libc::SIGCONT);
            signal(child.id(), libc::SIGTERM);
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                if matches!(child.try_wait(), Ok(Some(_))) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }
        let _ = child.kill();
        let _ = child.wait();
    }
}

impl Drop for GemmaServer {
    fn drop(&mut self) {
        self.stop()
    }
}

#[cfg(unix)]
fn signal(pid: u32, sig: i32) {
    // SAFETY: kill(2) on a pid of a child we still own (not yet reaped) has no memory effects.
    unsafe {
        libc::kill(pid as i32, sig);
    }
}

fn health_ok(agent: &ureq::Agent, url: &str) -> bool {
    match agent.get(url).call() {
        Ok(response) => response
            .into_json::<serde_json::Value>()
            .map(|v| v["status"] == "ok")
            .unwrap_or(false),
        Err(_) => false,
    }
}

/// A free TCP port on 127.0.0.1 (bind port 0, read it back, release it).
pub fn free_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0").context("bind a free port")?;
    Ok(listener.local_addr()?.port())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::testing::{
        fake_llama_server_failing_script, fake_llama_server_script,
        fake_llama_server_stubborn_script, FakeHttp,
    };
    use std::path::Path;
    use std::time::Instant;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("phonon-gemma-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn paths(server: PathBuf, dir: &Path) -> ServerPaths {
        ServerPaths {
            server,
            model: dir.join("model.gguf"),
            mmproj: dir.join("mmproj.gguf"),
            log: dir.join("sub").join("server.log"),
        }
    }

    fn alive(pid: u32) -> bool {
        unsafe { libc::kill(pid as i32, 0) == 0 }
    }

    /// The process state letter from `ps` (S sleeping, T stopped), or None if gone.
    fn state(pid: u32) -> Option<String> {
        let out = std::process::Command::new("ps")
            .args(["-o", "stat=", "-p", &pid.to_string()])
            .output()
            .unwrap();
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }

    #[test]
    fn start_waits_for_health_then_returns() {
        let dir = scratch("health");
        let fake = FakeHttp::with_content("x");
        fake.set_ready(false);
        let p = paths(fake_llama_server_script(&dir), &dir);
        let port = fake.port();
        // Ready after a delay: the start must wait for the 503 to turn into 200.
        let ready_at = Instant::now() + Duration::from_millis(600);
        let fake = std::sync::Arc::new(fake);
        let f2 = fake.clone();
        std::thread::spawn(move || {
            std::thread::sleep(ready_at - Instant::now());
            f2.set_ready(true);
        });
        let started = Instant::now();
        let mut server = GemmaServer::start(&p, port, Duration::from_secs(10)).unwrap();
        assert!(started.elapsed() >= Duration::from_millis(500));
        assert_eq!(server.base_url(), format!("http://127.0.0.1:{port}"));
        assert!(std::fs::metadata(&p.log).is_ok(), "log file created");
        let pid = server.pid().unwrap();
        assert!(alive(pid));
        server.stop();
        assert!(!alive(pid));
    }

    #[test]
    fn start_fails_fast_when_the_child_exits() {
        let dir = scratch("failfast");
        let p = paths(fake_llama_server_failing_script(&dir), &dir);
        let started = Instant::now();
        // A first exec can take seconds while macOS assesses a new executable: the bound is
        // far under the timeout, not a measure of the exec.
        let err = GemmaServer::start(&p, free_port().unwrap(), Duration::from_secs(120))
            .err()
            .expect("start must fail");
        assert!(
            started.elapsed() < Duration::from_secs(60),
            "must not wait out the timeout"
        );
        let msg = err.to_string();
        assert!(msg.contains("exit"), "{msg}");
        let log = std::fs::read_to_string(&p.log).unwrap();
        assert!(
            log.contains("failed to load model"),
            "stderr goes to the log: {log}"
        );
    }

    #[test]
    fn start_times_out_and_leaves_no_child() {
        let dir = scratch("timeout");
        let p = paths(fake_llama_server_script(&dir), &dir);
        // Nothing listens on this port, so /health never answers.
        let err = GemmaServer::start(&p, free_port().unwrap(), Duration::from_millis(700))
            .err()
            .expect("start must time out");
        assert!(err.to_string().contains("ready"), "{err}");
    }

    #[test]
    fn drop_kills_the_child() {
        let dir = scratch("drop");
        let fake = FakeHttp::with_content("x");
        let p = paths(fake_llama_server_script(&dir), &dir);
        let server = GemmaServer::start(&p, fake.port(), Duration::from_secs(10)).unwrap();
        let pid = server.pid().unwrap();
        assert!(alive(pid));
        drop(server);
        assert!(!alive(pid), "llama-server must not outlive its handle");
    }

    #[test]
    fn spawn_gives_the_pid_at_once_and_wait_healthy_honours_abort() {
        let dir = scratch("abort");
        let fake = FakeHttp::with_content("x");
        fake.set_ready(false);
        let p = paths(fake_llama_server_script(&dir), &dir);
        let mut server = GemmaServer::spawn(&p, fake.port()).unwrap();
        let pid = server.pid().expect("pid before the model is ready");
        assert!(alive(pid));
        let started = Instant::now();
        let aborted = std::sync::atomic::AtomicBool::new(false);
        let err = server
            .wait_healthy(Duration::from_secs(30), &|| {
                started.elapsed() > Duration::from_millis(300)
                    || aborted.load(std::sync::atomic::Ordering::SeqCst)
            })
            .unwrap_err();
        assert!(err.to_string().contains("abandoned"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(5));
        drop(server);
        assert!(!alive(pid));
    }

    #[test]
    fn is_running_notices_a_child_that_died() {
        let dir = scratch("running");
        let fake = FakeHttp::with_content("x");
        let p = paths(fake_llama_server_script(&dir), &dir);
        let mut server = GemmaServer::start(&p, fake.port(), Duration::from_secs(10)).unwrap();
        assert!(server.is_running());
        let pid = server.pid().unwrap();
        unsafe {
            libc::kill(pid as i32, libc::SIGKILL);
        }
        let wait = Instant::now();
        while server.is_running() {
            assert!(
                wait.elapsed() < Duration::from_secs(5),
                "never noticed the exit"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(server.pid(), None, "reaped and forgotten");
        server.stop(); // nothing left to stop
    }

    #[test]
    fn stop_escalates_to_kill_for_a_stubborn_child() {
        let dir = scratch("stubborn");
        let fake = FakeHttp::with_content("x");
        let p = paths(fake_llama_server_stubborn_script(&dir), &dir);
        let mut server = GemmaServer::start(&p, fake.port(), Duration::from_secs(10)).unwrap();
        let pid = server.pid().unwrap();
        let armed = PathBuf::from(format!("{}.armed", p.server.display()));
        let wait = Instant::now();
        while !armed.exists() {
            assert!(
                wait.elapsed() < Duration::from_secs(60),
                "script never ignored SIGTERM"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        let started = Instant::now();
        server.stop();
        assert!(!alive(pid));
        assert!(
            started.elapsed() >= Duration::from_millis(2900),
            "SIGTERM grace is 3 s, took {:?}",
            started.elapsed()
        );
        assert!(started.elapsed() < Duration::from_secs(6));
        server.stop(); // idempotent
    }

    #[test]
    fn pause_and_continue_signal_the_child() {
        let dir = scratch("pause");
        let fake = FakeHttp::with_content("x");
        let p = paths(fake_llama_server_script(&dir), &dir);
        let mut server = GemmaServer::start(&p, fake.port(), Duration::from_secs(10)).unwrap();
        let pid = server.pid().unwrap();
        server.set_paused(true);
        std::thread::sleep(Duration::from_millis(200));
        assert!(state(pid).unwrap().starts_with('T'), "stopped");
        server.set_paused(false);
        std::thread::sleep(Duration::from_millis(200));
        assert!(!state(pid).unwrap().starts_with('T'), "running again");
        // A paused child is still stopped cleanly.
        server.set_paused(true);
        server.stop();
        assert!(!alive(pid));
    }
}
