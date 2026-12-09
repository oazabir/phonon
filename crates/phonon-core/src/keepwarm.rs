//! Keeps the speech model in memory while the user is not dictating (the correction model is
//! left to be paged out; the sidecar also pins the speech weights).
//!
//! After a long idle the first dictation was slow: the first live partial took 8-10 s and the
//! correction's first token up to 8 s (e2e.jsonl, 2026-11-18/19; gaps of 10 minutes or more).
//! On a 16 GB Mac under memory pressure the OS pages out the weights of a model nobody has
//! touched, and the first request pays to bring them back. Running one short request through
//! the speech model now and then keeps its pages in use, so they are the last the OS reclaims.
//!
//! This decides only *when*: `due` is true at most once per `KEEP_WARM_EVERY` of quiet.
//! Any time the models are busy with real work counts as warmth, so a long meeting or a run of
//! dictations never adds warm-up requests of its own.

use std::time::{Duration, Instant};

/// How long the models may sit unused before a warm-up request. The correction model was
/// already measured 3x slower after 120 s idle (polish_server.py `prewarm`).
pub const KEEP_WARM_EVERY: Duration = Duration::from_secs(180);

#[derive(Debug, Default)]
pub struct KeepWarm {
    /// The last time the models were used, or warmed by `due`.
    warm_at: Option<Instant>,
}

impl KeepWarm {
    /// `can_run`: both models are ready and nothing is using them (no dictation under way, no
    /// meeting span in the sidecar). When the models are in use, `can_run` is false and that
    /// use is the warmth. Returns true when a warm-up request should be sent now.
    pub fn due(&mut self, now: Instant, can_run: bool) -> bool {
        let Some(warm_at) = self.warm_at.filter(|_| can_run) else {
            // the first look, or the models are in use: either way they are warm now
            self.warm_at = Some(now);
            return false;
        };
        if now.saturating_duration_since(warm_at) < KEEP_WARM_EVERY {
            return false;
        }
        self.warm_at = Some(now);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(start: Instant, secs: u64) -> Instant {
        start + Duration::from_secs(secs)
    }

    #[test]
    fn first_look_starts_the_clock_without_a_request() {
        // startup just ran both models; nothing is owed yet
        let t0 = Instant::now();
        let mut k = KeepWarm::default();
        assert!(!k.due(t0, true));
        assert!(!k.due(at(t0, 179), true));
    }

    #[test]
    fn due_once_the_interval_passes_then_waits_a_full_interval() {
        let t0 = Instant::now();
        let mut k = KeepWarm::default();
        assert!(!k.due(t0, true));
        assert!(k.due(at(t0, 180), true));
        assert!(!k.due(at(t0, 181), true), "one request per interval");
        assert!(!k.due(at(t0, 359), true));
        assert!(k.due(at(t0, 360), true));
    }

    #[test]
    fn use_counts_as_warmth() {
        // dictating at 170 s: the next request is 180 s after the dictation, not after 180 s
        let t0 = Instant::now();
        let mut k = KeepWarm::default();
        assert!(!k.due(t0, true));
        assert!(!k.due(at(t0, 170), false));
        assert!(!k.due(at(t0, 200), true));
        assert!(!k.due(at(t0, 349), true));
        assert!(k.due(at(t0, 350), true));
    }

    #[test]
    fn nothing_is_sent_while_the_models_are_busy_or_not_ready() {
        let t0 = Instant::now();
        let mut k = KeepWarm::default();
        assert!(!k.due(t0, true));
        // a very long busy stretch never asks (the busy work keeps pushing the clock)
        for s in (0..1000).step_by(50) {
            assert!(!k.due(at(t0, s), false));
        }
    }
}
