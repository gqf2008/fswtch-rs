//! `TurnPolicy`: the reply-decision state machine over the model's rows.
//!
//! A causal controller over [`TurnAdapt`](crate::TurnAdapt)'s [`TurnStep`]s, ported from the
//! Isocue SDK's `isocue.turn_adapt.TurnPolicy` (Apache-2.0) with the same defaults and the
//! same step constants. It answers one question per row: should the agent reply now, wait
//! for the user, or hold back because the floor is the partner's?
//!
//! A side "is making a sound" while its speech probability is above `pause_start_threshold`
//! (raise it on a noisy line). The policy counts in 10 ms steps: a sound counts once it has
//! lasted [`SOUND`] steps (knocks and gate flicker are shorter), a stretch of talk goes on
//! over silences under [`PAUSE`] steps, the partner takes the floor after [`FLOOR`] steps, and
//! after [`TURN`] steps of the user's talk over the partner it is no longer an "mhm".
//!
//! One policy may serve any number of streams: feed the rows in order and read the decisions
//! that changed (`push` works on track 0; `push_track` keeps each track's state apart). A row
//! whose `step_idx` does not follow the previous one starts a fresh track, so a restarted
//! stream needs no `reset()`. Thresholds read the SDK's row values, rounded to four decimals.

use std::collections::HashMap;

use anyhow::{Result, ensure};

use crate::turn::{STEP_US, TurnStep};

/// Steps of voice before a sound counts (knocks and gate flicker are shorter).
const SOUND: u32 = 5;
/// Steps of silence a stretch of talk goes on over.
const PAUSE: u32 = 20;
/// Steps of the partner's sound that take the floor.
const FLOOR: u32 = 50;
/// Steps of the user's talk over the partner after which it is no longer an "mhm".
const TURN: u32 = 100;
/// Milliseconds per step (10 ms).
const STEP_MS: f32 = STEP_US as f32 / 1000.0;

/// What the policy says to do at a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnEvent {
    /// The user is making a sound: listen, and drop a reply that has not started.
    Wait,
    /// Reply now — said once per pause: the user has made a sound, nobody has for
    /// `action_delay_ms` and `take_floor` is above `threshold`; or nobody has for
    /// `timeout_ms`, whatever the score.
    TakeFloor,
    /// The floor is the partner's: the user's last sound was a listener's "mhm", or the
    /// partner is talking (or has begun a reply of its own). Do not answer that sound, and
    /// let the agent talk on.
    BackchannelHold,
}

impl TurnEvent {
    /// The SDK's name for the event: `"wait"`, `"take_floor"` or `"backchannel_hold"`.
    pub fn as_str(self) -> &'static str {
        match self {
            TurnEvent::Wait => "wait",
            TurnEvent::TakeFloor => "take_floor",
            TurnEvent::BackchannelHold => "backchannel_hold",
        }
    }
}

/// The four settings of [`TurnPolicy`]; the defaults are the SDK's (`threshold = 0.7`,
/// `action_delay_ms = 200`, `timeout_ms = 2000`, `pause_start_threshold = 0.5`).
///
/// `threshold = 1.0` makes a plain timer of `timeout_ms`, and `timeout_ms = f32::INFINITY`
/// replies on the score alone. No settings suit every kind of call: run the model once over
/// recorded calls and replay the rows through as many settings as you like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnPolicyParams {
    /// Minimum `take_floor` probability to reply on the score.
    pub threshold: f32,
    /// Minimum silence before replying on the score.
    pub action_delay_ms: f32,
    /// Maximum silence before forcing a reply, whatever the score.
    pub timeout_ms: f32,
    /// Speech-activity threshold; raise it (e.g. to 0.7) on noisy or shared microphones.
    pub pause_start_threshold: f32,
}

impl Default for TurnPolicyParams {
    fn default() -> TurnPolicyParams {
        TurnPolicyParams {
            threshold: 0.7,
            action_delay_ms: 200.0,
            timeout_ms: 2000.0,
            pause_start_threshold: 0.5,
        }
    }
}

impl TurnPolicyParams {
    /// Rejects settings outside their meaning (probabilities, and `action_delay_ms <=
    /// timeout_ms`).
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (0.0..=1.0).contains(&self.threshold)
                && (0.0..1.0).contains(&self.pause_start_threshold),
            "thresholds are probabilities, got threshold {} and pause_start_threshold {}",
            self.threshold,
            self.pause_start_threshold
        );
        ensure!(
            self.action_delay_ms >= 0.0 && self.action_delay_ms <= self.timeout_ms,
            "need 0 <= action_delay_ms <= timeout_ms, got {} and {}",
            self.action_delay_ms,
            self.timeout_ms
        );
        Ok(())
    }
}

/// One change of the policy's mind, at the row where it changed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnDecision {
    /// The track the row belongs to (0 for rows pushed through [`TurnPolicy::push`]).
    pub track_id: u64,
    /// The row's step number (10 ms per step; the first is 1).
    pub step_idx: u64,
    /// The row's timestamp on the stream's grid (the end of its hop).
    pub pts_us: u64,
    /// The decision this row changed to.
    pub event: TurnEvent,
    /// How long the user has been silent, in microseconds.
    pub pause_us: u64,
    /// The row's `take_floor` probability.
    pub take_floor: f32,
    /// The row's `floor_elsewhere` probability.
    pub floor_elsewhere: f32,
}

/// One side's talk, in steps.
#[derive(Clone, Copy, Debug)]
struct Voice {
    /// Its voice without a break.
    loud: u32,
    /// Steps since its last sound.
    silent: u32,
    /// Steps since its present stretch of talk began.
    stretch: u32,
}

impl Voice {
    fn new() -> Voice {
        Voice {
            loud: 0,
            silent: PAUSE,
            stretch: 0,
        }
    }

    /// Whether the side is making a sound at this step: one begins with [`SOUND`] steps of
    /// voice, and goes on through dips shorter than that.
    fn hear(&mut self, voice: bool) -> bool {
        self.loud = if voice {
            self.loud.saturating_add(1)
        } else {
            0
        };
        let sound = voice && (self.loud >= SOUND || self.silent < SOUND);
        // Was it silent for at least PAUSE steps before this voice?
        let paused = i64::from(self.silent) - i64::from(self.loud) + 1 >= i64::from(PAUSE);
        self.stretch = if sound && paused {
            self.loud
        } else {
            self.stretch.saturating_add(1)
        };
        self.silent = if sound {
            0
        } else {
            self.silent.saturating_add(1)
        };
        sound
    }
}

/// What the policy remembers of one track.
#[derive(Clone, Debug)]
struct Track {
    /// The last row's step number.
    step_idx: u64,
    user: Voice,
    partner: Voice,
    /// Something the user said is waiting for a reply.
    asked: bool,
    /// The longest stretch of the user's talk that is waiting.
    said: u32,
    /// The partner was talking, or between two sentences, when the user's talk ended.
    over: bool,
    decision: Option<TurnEvent>,
}

impl Track {
    fn new(step_idx: u64) -> Track {
        Track {
            step_idx,
            user: Voice::new(),
            partner: Voice::new(),
            asked: false,
            said: 0,
            over: false,
            decision: None,
        }
    }
}

/// When to reply: a causal controller over [`TurnStep`]s.
///
/// Feed it the rows of one stream in order (`push`, or `push_step` one at a time); it returns
/// the decisions that changed, never repeating one. The settings are read at construction and
/// do not change; `reset()` forgets the track.
#[derive(Clone, Debug)]
pub struct TurnPolicy {
    params: TurnPolicyParams,
    /// One track per `track_id`: a policy serves any number of streams.
    tracks: HashMap<u64, Track>,
}

impl Default for TurnPolicy {
    fn default() -> TurnPolicy {
        TurnPolicy::new(TurnPolicyParams::default()).expect("the default settings are valid")
    }
}

impl TurnPolicy {
    /// A policy with these settings; invalid settings are refused up front.
    pub fn new(params: TurnPolicyParams) -> Result<TurnPolicy> {
        params.validate()?;
        Ok(TurnPolicy {
            params,
            tracks: HashMap::new(),
        })
    }

    /// The settings the policy runs with.
    pub fn params(&self) -> &TurnPolicyParams {
        &self.params
    }

    /// Forgets every track (the next row of each starts afresh).
    pub fn reset(&mut self) {
        self.tracks.clear();
    }

    /// Consumes rows of track 0 in order and returns the decisions that changed, one per
    /// change.
    pub fn push(&mut self, rows: &[TurnStep]) -> Vec<TurnDecision> {
        self.push_track(0, rows)
    }

    /// [`TurnPolicy::push`] for one track of a policy shared by several streams: each
    /// `track_id` keeps its own state (its own `step_idx` sequence, voices and decision), so
    /// rows of different tracks may be interleaved in any order. A track whose rows stop
    /// following each other (a restarted stream) starts afresh by itself.
    pub fn push_track(&mut self, track_id: u64, rows: &[TurnStep]) -> Vec<TurnDecision> {
        let mut changed = Vec::new();
        let params = self.params;
        for row in rows {
            let track = self
                .tracks
                .entry(track_id)
                .or_insert_with(|| Track::new(row.step_idx));
            let follows = track
                .step_idx
                .checked_add(1)
                .is_some_and(|n| n == row.step_idx);
            if !follows {
                *track = Track::new(row.step_idx);
            }
            track.step_idx = row.step_idx;
            let decision = decide(&params, track, row);
            if decision == track.decision {
                continue;
            }
            track.decision = decision;
            if let Some(event) = decision {
                changed.push(TurnDecision {
                    track_id,
                    step_idx: row.step_idx,
                    pts_us: row.pts_us(),
                    event,
                    pause_us: u64::from(track.user.silent) * STEP_US,
                    take_floor: row.probs.take_floor,
                    floor_elsewhere: row.probs.floor_elsewhere,
                });
            }
        }
        changed
    }

    /// [`TurnPolicy::push`] for one row of track 0: `Some` when this row changed the decision.
    pub fn push_step(&mut self, row: &TurnStep) -> Option<TurnDecision> {
        self.push_step_track(0, row)
    }

    /// [`TurnPolicy::push_track`] for one row: `Some` when this row changed its track's
    /// decision.
    pub fn push_step_track(&mut self, track_id: u64, row: &TurnStep) -> Option<TurnDecision> {
        self.push_track(track_id, std::slice::from_ref(row)).pop()
    }
}

/// The SDK's `steps_row` rounds each probability to four decimals before the policy sees the
/// row; round the same way before a threshold comparison so both decide on the same value.
fn round4(p: f32) -> f32 {
    ((f64::from(p) * 10_000.0).round_ties_even() / 10_000.0) as f32
}

fn decide(params: &TurnPolicyParams, track: &mut Track, row: &TurnStep) -> Option<TurnEvent> {
    let partner_sounds = track
        .partner
        .hear(round4(row.probs.partner_speech) > params.pause_start_threshold);
    if track
        .user
        .hear(round4(row.probs.user_speech) > params.pause_start_threshold)
    {
        track.said = if track.asked {
            track.said.max(track.user.stretch)
        } else {
            track.user.stretch
        };
        track.asked = true;
        track.over = track.partner.silent < FLOOR;
        return Some(TurnEvent::Wait);
    }
    if !track.asked || track.user.loud > 0 {
        // Nothing is waiting for a reply, or a sound may be beginning.
        return track.decision;
    }
    let user = track.user;
    let partner = track.partner;
    let talked_over = track.over && track.said >= TURN;
    if partner_sounds && FLOOR <= partner.stretch && partner.stretch <= user.silent && !talked_over
    {
        // The partner began a reply after the user.
        track.asked = false;
        return Some(TurnEvent::BackchannelHold);
    }
    let pause_ms = user.silent as f32 * STEP_MS;
    let quiet_ms = user.silent.min(partner.silent) as f32 * STEP_MS;
    let last = i64::from(user.silent) - i64::from(partner.silent) < i64::from(SOUND);
    let sure = last && round4(row.probs.take_floor) > params.threshold;
    if (quiet_ms >= params.timeout_ms || (sure && quiet_ms >= params.action_delay_ms))
        && partner.loud == 0
    {
        track.asked = false;
        return Some(TurnEvent::TakeFloor);
    }
    if pause_ms >= params.action_delay_ms && round4(row.probs.floor_elsewhere) > 0.5 {
        return Some(TurnEvent::BackchannelHold);
    }
    track.decision
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::turn::TurnProbs;

    /// `n` rows from `start`, each produced by `f(relative_step)` as
    /// `(take_floor, floor_elsewhere, user_speech, partner_speech)`.
    fn rows(start: u64, n: u64, f: impl Fn(u64) -> (f32, f32, f32, f32)) -> Vec<TurnStep> {
        (0..n)
            .map(|j| {
                let (take_floor, floor_elsewhere, user_speech, partner_speech) = f(j + 1);
                TurnStep {
                    step_idx: start + j,
                    probs: TurnProbs {
                        take_floor,
                        floor_elsewhere,
                        user_speech,
                        partner_speech,
                    },
                }
            })
            .collect()
    }

    fn summary(ds: &[TurnDecision]) -> Vec<(u64, &'static str, u64)> {
        ds.iter()
            .map(|d| (d.step_idx, d.event.as_str(), d.pause_us))
            .collect()
    }

    fn quiet(take_floor: f32, floor_elsewhere: f32) -> (f32, f32, f32, f32) {
        (take_floor, floor_elsewhere, 0.0, 0.0)
    }

    /// Ten steps of the user's voice, then silence that scores a reply. The expected
    /// transitions of every scenario here are the Python SDK's `TurnPolicy` on the same rows.
    fn score_reply(j: u64) -> (f32, f32, f32, f32) {
        if j <= 10 {
            (0.1, 0.05, 0.9, 0.0)
        } else {
            quiet(0.85, 0.1)
        }
    }

    #[test]
    fn replies_on_the_score_after_the_action_delay() {
        let mut policy = TurnPolicy::default();
        let ds = policy.push(&rows(1, 40, score_reply));
        assert_eq!(
            summary(&ds),
            vec![(5, "wait", 0), (30, "take_floor", 200_000)]
        );
        // The decision carries the row's own probabilities and timestamps.
        let d = ds[1];
        assert_eq!(d.pts_us, 300_000);
        assert_eq!(d.take_floor, 0.85);
        assert_eq!(d.floor_elsewhere, 0.1);
        assert_eq!(d.event, TurnEvent::TakeFloor);
    }

    #[test]
    fn the_timeout_forces_a_reply_whatever_the_score() {
        let f = |j: u64| {
            if j <= 10 {
                (0.1, 0.05, 0.9, 0.0)
            } else {
                quiet(0.2, 0.1)
            }
        };
        let mut policy = TurnPolicy::default();
        let ds = policy.push(&rows(1, 220, f));
        assert_eq!(
            summary(&ds),
            vec![(5, "wait", 0), (210, "take_floor", 2_000_000)]
        );
    }

    #[test]
    fn the_settings_switch_the_policy_between_timer_and_score() {
        // threshold = 1.0: the score never decides, and 40 rows are short of the 2 s timeout.
        let mut timer = TurnPolicy::new(TurnPolicyParams {
            threshold: 1.0,
            ..TurnPolicyParams::default()
        })
        .unwrap();
        assert_eq!(
            summary(&timer.push(&rows(1, 40, score_reply))),
            vec![(5, "wait", 0)]
        );
        // timeout = infinity: no forced reply either.
        let mut score_only = TurnPolicy::new(TurnPolicyParams {
            timeout_ms: f32::INFINITY,
            ..TurnPolicyParams::default()
        })
        .unwrap();
        let f = |j: u64| {
            if j <= 10 {
                (0.1, 0.05, 0.9, 0.0)
            } else {
                quiet(0.2, 0.1)
            }
        };
        assert_eq!(
            summary(&score_only.push(&rows(1, 220, f))),
            vec![(5, "wait", 0)]
        );
        // A longer action delay moves the score reply later, and reports the longer pause.
        let mut slow = TurnPolicy::new(TurnPolicyParams {
            action_delay_ms: 400.0,
            ..TurnPolicyParams::default()
        })
        .unwrap();
        assert_eq!(
            summary(&slow.push(&rows(1, 60, score_reply))),
            vec![(5, "wait", 0), (50, "take_floor", 400_000)]
        );
    }

    #[test]
    fn a_backchannel_over_the_partner_takes_the_floor() {
        // The partner talks throughout with a high floor_elsewhere; the user's "mhm" is ten
        // steps long; 200 ms after it the policy holds back instead of answering it.
        let f = |j: u64| {
            (
                0.1,
                0.8,
                if (25..=34).contains(&j) { 0.9 } else { 0.0 },
                0.9,
            )
        };
        let mut policy = TurnPolicy::default();
        let ds = policy.push(&rows(1, 80, f));
        assert_eq!(
            summary(&ds),
            vec![(29, "wait", 0), (54, "backchannel_hold", 200_000)]
        );
    }

    #[test]
    fn a_partner_that_starts_talking_takes_the_floor() {
        // The user speaks, goes quiet without scoring a reply, and the partner starts a
        // reply of its own 20 steps later: after FLOOR steps of the partner's sound the
        // policy hands the floor over, even with a low floor_elsewhere.
        let f = |j: u64| {
            if j <= 10 {
                (0.1, 0.1, 0.9, 0.0)
            } else if j <= 30 {
                quiet(0.1, 0.1)
            } else {
                (0.1, 0.1, 0.0, 0.9)
            }
        };
        let mut policy = TurnPolicy::default();
        let ds = policy.push(&rows(1, 110, f));
        assert_eq!(
            summary(&ds),
            vec![(5, "wait", 0), (80, "backchannel_hold", 700_000)]
        );
    }

    #[test]
    fn a_reply_after_a_pause_needs_a_new_wait() {
        let f = |j: u64| {
            if j <= 6 || (41..=46).contains(&j) {
                (0.1, 0.05, 0.9, 0.0)
            } else {
                quiet(0.85, 0.1)
            }
        };
        let mut policy = TurnPolicy::default();
        let ds = policy.push(&rows(1, 80, f));
        assert_eq!(
            summary(&ds),
            vec![
                (5, "wait", 0),
                (26, "take_floor", 200_000),
                (45, "wait", 0),
                (66, "take_floor", 200_000)
            ]
        );
    }

    #[test]
    fn the_partner_answering_after_the_user_holds_the_floor() {
        // The user speaks ten steps, then the partner speaks from step 15 on: nobody holds
        // the floor for the user, so 200 ms after the user's sound the policy holds back.
        let f = |j: u64| {
            (
                0.1,
                if j >= 15 { 0.9 } else { 0.1 },
                if j <= 10 { 0.9 } else { 0.0 },
                if j >= 15 { 0.9 } else { 0.0 },
            )
        };
        let mut policy = TurnPolicy::default();
        let ds = policy.push(&rows(1, 60, f));
        assert_eq!(
            summary(&ds),
            vec![(5, "wait", 0), (30, "backchannel_hold", 200_000)]
        );
    }

    #[test]
    fn talking_over_the_partner_is_no_mhm() {
        // The partner talks all the way; the user talks over it for 110 steps (more than
        // TURN), so when both fall silent the policy does not treat it as a backchannel of
        // the partner's: it still ends in backchannel_hold here only because the user went
        // quiet while the partner's floor_elsewhere stayed high after it stopped.
        let f = |j: u64| {
            (
                0.1,
                0.9,
                if (51..=160).contains(&j) { 0.9 } else { 0.0 },
                if j <= 160 { 0.9 } else { 0.0 },
            )
        };
        let mut policy = TurnPolicy::default();
        let ds = policy.push(&rows(1, 220, f));
        assert_eq!(
            summary(&ds),
            vec![(55, "wait", 0), (180, "backchannel_hold", 200_000)]
        );
    }

    #[test]
    fn a_gap_in_the_steps_starts_the_track_afresh() {
        let mut policy = TurnPolicy::default();
        let first = policy.push(&rows(1, 20, score_reply));
        assert_eq!(summary(&first), vec![(5, "wait", 0)]);
        // The stream restarted: the rows keep their relative timing but not their numbers.
        let second = policy.push(&rows(1000, 40, score_reply));
        assert_eq!(
            summary(&second),
            vec![(1004, "wait", 0), (1029, "take_floor", 200_000)]
        );
        // reset() does the same on demand.
        policy.reset();
        assert_eq!(
            summary(&policy.push(&rows(1, 40, score_reply))),
            vec![(5, "wait", 0), (30, "take_floor", 200_000)]
        );
    }

    #[test]
    fn push_step_and_push_agree() {
        let all = rows(1, 40, score_reply);
        let mut batch = TurnPolicy::default();
        let want = batch.push(&all);
        let mut single = TurnPolicy::default();
        let got: Vec<TurnDecision> = all.iter().filter_map(|r| single.push_step(r)).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn invalid_settings_are_refused() {
        let bad = [
            TurnPolicyParams {
                threshold: 1.5,
                ..TurnPolicyParams::default()
            },
            TurnPolicyParams {
                threshold: -0.1,
                ..TurnPolicyParams::default()
            },
            TurnPolicyParams {
                threshold: f32::NAN,
                ..TurnPolicyParams::default()
            },
            TurnPolicyParams {
                pause_start_threshold: 1.0,
                ..TurnPolicyParams::default()
            },
            TurnPolicyParams {
                action_delay_ms: 3000.0,
                ..TurnPolicyParams::default()
            },
            TurnPolicyParams {
                action_delay_ms: -1.0,
                ..TurnPolicyParams::default()
            },
        ];
        for p in bad {
            assert!(TurnPolicy::new(p).is_err(), "{p:?} must be refused");
        }
        assert!(
            TurnPolicy::new(TurnPolicyParams {
                threshold: 1.0,
                timeout_ms: f32::INFINITY,
                ..TurnPolicyParams::default()
            })
            .is_ok()
        );
    }

    #[test]
    fn thresholds_read_the_sdk_rows_rounded_to_four_decimals() {
        // 0.70004 rounds to 0.7, which is not above 0.7: no score reply before the timeout.
        let f = |j: u64| {
            if j <= 10 {
                (0.1, 0.05, 0.9, 0.0)
            } else {
                quiet(0.70004, 0.1)
            }
        };
        let mut policy = TurnPolicy::default();
        assert_eq!(summary(&policy.push(&rows(1, 40, f))), vec![(5, "wait", 0)]);
        // 0.70006 rounds to 0.7001, above the threshold.
        let f = |j: u64| {
            if j <= 10 {
                (0.1, 0.05, 0.9, 0.0)
            } else {
                quiet(0.70006, 0.1)
            }
        };
        let mut policy = TurnPolicy::default();
        assert_eq!(
            summary(&policy.push(&rows(1, 40, f))),
            vec![(5, "wait", 0), (30, "take_floor", 200_000)]
        );
    }
}
