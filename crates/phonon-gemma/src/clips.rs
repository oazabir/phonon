//! Clip planner: turns a span of 16 kHz mono samples into the clips sent to Gemma.
//!
//! Pure and deterministic. Silence is never planned (a stretch with no 20 ms frame above
//! the gate yields no clip), clips are cut at the quietest frame near the target length,
//! and no clip exceeds the maximum. All ranges and indices are sample indices into the
//! span, at 16 kHz.

use std::ops::Range;

/// Sample rate the planner assumes.
const SAMPLE_RATE: usize = 16_000;
/// Analysis frame: 20 ms.
const FRAME: usize = SAMPLE_RATE / 50;
/// Cuts are searched within this many frames (2 s) either side of the target length.
const WINDOW_FRAMES: usize = 100;

/// One planned clip: `start..end` sample indices into the span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Clip {
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipOptions {
    /// Preferred clip length in seconds.
    pub target_s: f32,
    /// Hard upper bound on clip length in seconds.
    pub max_s: f32,
    /// A 20 ms frame counts as speech when its RMS is above this level (dBFS).
    pub gate_dbfs: f32,
}

impl Default for ClipOptions {
    fn default() -> Self {
        Self {
            target_s: 10.0,
            max_s: 15.0,
            gate_dbfs: -50.0,
        }
    }
}

/// Zero the given ranges (clamped to the slice).
pub fn blank(samples: &mut [f32], mute: &[Range<usize>]) {
    let n = samples.len();
    for r in mute {
        let (s, e) = (r.start.min(n), r.end.min(n));
        if s < e {
            samples[s..e].fill(0.0);
        }
    }
}

/// RMS level in dBFS of each 20 ms frame (the last frame may be partial).
fn frame_dbfs(samples: &[f32]) -> Vec<f32> {
    samples
        .chunks(FRAME)
        .map(|c| {
            let mean_sq = c.iter().map(|&x| x * x).sum::<f32>() / c.len() as f32;
            20.0 * mean_sq.sqrt().log10()
        })
        .collect()
}

/// Plan the clips for `samples`, ignoring the `mute` ranges (dictation) and silence.
pub fn plan_clips(samples: &[f32], mute: &[Range<usize>], opts: &ClipOptions) -> Vec<Clip> {
    let mut work = samples.to_vec();
    blank(&mut work, mute);
    let db = frame_dbfs(&work);
    let speech = |f: usize| db[f] > opts.gate_dbfs;

    let Some(last_speech) = (0..db.len()).rev().find(|&f| speech(f)) else {
        return Vec::new();
    };

    let secs_to_frames = |s: f32| ((s.max(0.0) * 50.0).round() as usize).max(1);
    let target = secs_to_frames(opts.target_s);
    let max = secs_to_frames(opts.max_s).max(1);

    let mut clips = Vec::new();
    let mut cursor = 0usize;
    while let Some(start) = (cursor..=last_speech).find(|&f| speech(f)) {
        let lo = (start + target.saturating_sub(WINDOW_FRAMES)).max(start);
        let cut = if lo > last_speech {
            last_speech
        } else {
            let hi = (start + target + WINDOW_FRAMES)
                .min(start + max - 1)
                .min(last_speech)
                .max(lo);
            // Quietest frame in the window; ties go to the earliest.
            (lo..=hi)
                .min_by(|&a, &b| {
                    db[a]
                        .partial_cmp(&db[b])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.cmp(&b))
                })
                .unwrap_or(hi)
        };
        clips.push(Clip {
            start: start * FRAME,
            end: ((cut + 1) * FRAME).min(samples.len()),
        });
        cursor = cut + 1;
    }
    clips
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: usize = SAMPLE_RATE;

    fn tone(secs: f32) -> Vec<f32> {
        (0..(secs * SR as f32) as usize)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / SR as f32).sin())
            .collect()
    }

    fn silence(secs: f32) -> Vec<f32> {
        vec![0.0; (secs * SR as f32) as usize]
    }

    #[test]
    fn silent_span_plans_no_clips() {
        assert!(plan_clips(&silence(30.0), &[], &ClipOptions::default()).is_empty());
        // Below the gate (about -66 dBFS) counts as silence too.
        let hiss = vec![0.0005f32; 5 * SR];
        assert!(plan_clips(&hiss, &[], &ClipOptions::default()).is_empty());
        assert!(plan_clips(&[], &[], &ClipOptions::default()).is_empty());
    }

    #[test]
    fn short_speech_is_one_clip() {
        let mut s = silence(1.0);
        s.extend(tone(3.0));
        s.extend(silence(1.0));
        let clips = plan_clips(&s, &[], &ClipOptions::default());
        assert_eq!(clips.len(), 1);
        assert!(clips[0].start >= SR - FRAME && clips[0].start <= SR);
        assert!(clips[0].end >= 4 * SR && clips[0].end <= 4 * SR + FRAME);
    }

    #[test]
    fn long_speech_cuts_near_10s_in_a_pause() {
        let mut s = tone(9.4);
        s.extend(silence(0.3));
        s.extend(tone(25.0 - 9.7));
        let clips = plan_clips(&s, &[], &ClipOptions::default());
        assert!(clips.len() >= 2);
        let gap = (94 * SR / 10)..(97 * SR / 10);
        assert!(
            gap.contains(&clips[0].end),
            "first cut {} not in gap {:?}",
            clips[0].end,
            gap
        );
    }

    #[test]
    fn no_clip_over_15s_without_any_pause() {
        let clips = plan_clips(&tone(30.0), &[], &ClipOptions::default());
        assert!(clips.len() >= 2);
        for c in &clips {
            assert!(c.end - c.start <= 15 * SR, "clip {c:?} too long");
        }
        assert_eq!(clips.last().unwrap().end, 30 * SR);
    }

    #[test]
    fn muted_dictation_is_blanked() {
        // Tone only inside the muted range 2..6 s, plus a short tone at 8..9 s.
        let mut s = silence(2.0);
        s.extend(tone(4.0));
        s.extend(silence(2.0));
        s.extend(tone(1.0));
        s.extend(silence(1.0));
        let mute = 2 * SR..6 * SR;
        let clips = plan_clips(&s, std::slice::from_ref(&mute), &ClipOptions::default());
        assert_eq!(clips.len(), 1);
        assert!(clips[0].start >= 8 * SR - FRAME);
        for c in &clips {
            assert!(c.end <= mute.start || c.start >= mute.end);
        }
        // blank itself zeroes exactly the range and tolerates out-of-range input.
        let mut b = tone(1.0);
        blank(&mut b, &[100..200, SR - 10..SR + 500, 5 * SR..6 * SR]);
        assert!(b[100..200].iter().all(|&x| x == 0.0));
        assert!(b[SR - 10..].iter().all(|&x| x == 0.0));
        assert!(b[99] != 0.0 || b[98] != 0.0);
    }

    #[test]
    fn clips_do_not_overlap_and_stay_in_range() {
        let mut s = Vec::new();
        for (t, g) in [(4.0, 0.5), (14.0, 1.0), (7.0, 0.2), (31.0, 3.0), (2.0, 0.0)] {
            s.extend(tone(t));
            s.extend(silence(g));
        }
        let clips = plan_clips(&s, &[], &ClipOptions::default());
        assert!(!clips.is_empty());
        let mut prev_end = 0;
        for c in &clips {
            assert!(c.start < c.end && c.end <= s.len());
            assert!(c.start >= prev_end, "overlap: {c:?} after end {prev_end}");
            assert!(c.end - c.start <= 15 * SR);
            let has_speech = s[c.start..c.end].chunks(FRAME).any(|f| {
                20.0 * (f.iter().map(|x| x * x).sum::<f32>() / f.len() as f32)
                    .sqrt()
                    .log10()
                    > -50.0
            });
            assert!(has_speech);
            prev_end = c.end;
        }
    }
}
