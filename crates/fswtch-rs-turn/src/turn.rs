//! `TurnAdapt`: the streaming driver over one conversation.
//!
//! Audio is pushed in 16 kHz float32 mono per side, in pieces of any length (a FreeSWITCH
//! 20 ms frame is 320 samples per side); every complete 160-sample (10 ms) hop of the user's
//! audio becomes one model step and one [`TurnStep`] (the partner's side is padded with
//! silence when it is behind). The stream's state starts at zero and lives only in this
//! value — nothing is written to disk; [`TurnAdapt::reset`] starts over.

use std::sync::Arc;

use anyhow::{Result, bail, ensure};

use crate::model::TurnAdaptModel;
use crate::policy::{TurnDecision, TurnPolicy};
use crate::program::Scratch;
use crate::resample::Resampler;
use crate::tensor::Tensor;

/// Sample rate the model is defined at (16 kHz, per side).
pub const SAMPLE_RATE: u32 = 16_000;
/// Samples per side in one model step: 10 ms at 16 kHz.
pub const HOP_SAMPLES: usize = 160;
/// Samples of both sides interleaved in one step (`[user0, partner0, user1, partner1, …]`).
pub const PCM_SAMPLES: usize = 2 * HOP_SAMPLES;
/// Duration of one model step, in microseconds.
pub const STEP_US: u64 = 10_000;
/// How long a side may be overdue before `push_live` does something about it: 200 ms.
const PATIENCE_US: u64 = 200_000;
/// A gap without a push longer than this is no busy program: the user has gone silent (2 s).
const BUSY_US: u64 = 2_000_000;

/// The four probabilities of one step, in the order the graph returns them.
pub const HEADS: [&str; 4] = [
    "take_floor",
    "floor_elsewhere",
    "user_speech",
    "partner_speech",
];

/// The four probabilities of one 10 ms step.
///
/// `take_floor` is "the user's turn is over and a reply is wanted now"; `floor_elsewhere` is
/// "the user's last sound was a listener's backchannel, or the partner holds the floor";
/// `user_speech` / `partner_speech` say who is making a sound. Read `take_floor` and
/// `floor_elsewhere` in the silence after a sound of the user's — [`TurnPolicy`] does this.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TurnProbs {
    /// Probability the user's turn is over and a reply is wanted now.
    pub take_floor: f32,
    /// Probability the user's last sound was a listener's "mhm", or the partner has the floor.
    pub floor_elsewhere: f32,
    /// Probability the user is making a sound.
    pub user_speech: f32,
    /// Probability the partner (the agent's own voice) is making a sound.
    pub partner_speech: f32,
}

impl TurnProbs {
    /// In [`HEADS`] order.
    pub fn as_array(&self) -> [f32; 4] {
        [
            self.take_floor,
            self.floor_elsewhere,
            self.user_speech,
            self.partner_speech,
        ]
    }

    /// From [`HEADS`] order.
    pub fn from_array(p: [f32; 4]) -> TurnProbs {
        TurnProbs {
            take_floor: p[0],
            floor_elsewhere: p[1],
            user_speech: p[2],
            partner_speech: p[3],
        }
    }

    /// Looks a head up by its name from [`HEADS`].
    pub fn get(&self, head: &str) -> Option<f32> {
        HEADS
            .iter()
            .position(|&h| h == head)
            .map(|i| self.as_array()[i])
    }
}

/// One 10 ms step: the step number (the first is 1) and its probabilities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnStep {
    /// 1 for the first 10 ms the stream completes, then 2, 3, …
    pub step_idx: u64,
    /// The step's four probabilities.
    pub probs: TurnProbs,
}

impl TurnStep {
    /// Timestamp of the row on the stream's grid: the end of the hop it was computed from
    /// (`step_idx * 10 ms`).
    pub fn pts_us(&self) -> u64 {
        self.step_idx.saturating_mul(STEP_US)
    }
}

/// One conversation's turn-taking stream (one per call / media thread; `push` takes `&mut self`).
///
/// The model handle may be shared by any number of streams: weights are read-only, and every
/// bit of mutable state — the graph's state tensors, the audio not yet consumed by a step —
/// lives here.
pub struct TurnAdapt {
    model: Arc<TurnAdaptModel>,
    state: Vec<Tensor>,
    scratch: Scratch,
    user_pending: Vec<f32>,
    partner_pending: Vec<f32>,
    user_resampler: Option<Resampler>,
    partner_resampler: Option<Resampler>,
    step_idx: u64,
    closed: bool,
    /// `push_live`'s clock: when the last push came, when the partner's waiting audio will
    /// have been played, and when patience with a missing or late side ends.
    live: Option<LiveClock>,
}

#[derive(Clone, Copy, Debug)]
struct LiveClock {
    pushed_us: u64,
    played_us: Option<u64>,
    stall_us: u64,
    skip_us: u64,
}

impl std::fmt::Debug for TurnAdapt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TurnAdapt")
            .field("step_idx", &self.step_idx)
            .field("closed", &self.closed)
            .field("pending_user", &self.user_pending.len())
            .field("pending_partner", &self.partner_pending.len())
            .field("model", &self.model)
            .finish()
    }
}

impl TurnAdapt {
    /// A fresh stream over `model`, state zeroed.
    pub fn new(model: Arc<TurnAdaptModel>) -> TurnAdapt {
        let mut t = TurnAdapt {
            state: Vec::new(),
            scratch: model.new_scratch(),
            user_pending: Vec::new(),
            partner_pending: Vec::new(),
            user_resampler: None,
            partner_resampler: None,
            step_idx: 0,
            closed: false,
            live: None,
            model,
        };
        t.reset();
        t
    }

    /// Zeroes the state and restarts the step counter (a session start or a track change).
    pub fn reset(&mut self) {
        self.state = self
            .model
            .state_shapes()
            .iter()
            .map(|s| Tensor::zeros_f32(s.clone()))
            .collect();
        self.user_pending.clear();
        self.partner_pending.clear();
        self.user_resampler = None;
        self.partner_resampler = None;
        self.step_idx = 0;
        self.closed = false;
        self.live = None;
    }

    /// The last step's number (0 before the first).
    pub fn step_idx(&self) -> u64 {
        self.step_idx
    }

    /// Whether a failed step left the stream unusable until [`TurnAdapt::reset`] (fail closed:
    /// partial state is never reused).
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// The model this stream runs.
    pub fn model(&self) -> &Arc<TurnAdaptModel> {
        &self.model
    }

    /// Feeds 16 kHz float32 mono audio of both sides (`user` and the `partner`, in use the
    /// agent's own voice) and returns the steps the audio completed — empty until 10 ms of
    /// the user's audio is buffered.
    ///
    /// The user's audio is the clock: a step is taken for every 160 samples of `user`; when
    /// the partner is behind, silence stands in for it (`push(&[], partner_audio)` therefore
    /// only buffers the partner until the user's audio of the same time comes). A slice of
    /// any length is fine — leftover samples stay buffered for the next push. A non-finite
    /// sample fails the step and closes the stream like any other model error.
    pub fn push(&mut self, user: &[f32], partner: &[f32]) -> Result<Vec<TurnStep>> {
        if self.closed {
            bail!("the stream stopped after an error: call reset() before pushing audio");
        }
        buffer_push(
            &mut self.user_pending,
            &mut self.partner_pending,
            user,
            partner,
        );
        self.drain_steps()
    }

    /// Runs every complete 10 ms hop the pending audio holds.
    fn drain_steps(&mut self) -> Result<Vec<TurnStep>> {
        let n = self.user_pending.len() / HOP_SAMPLES * HOP_SAMPLES;
        if n == 0 {
            return Ok(Vec::new());
        }
        if self.partner_pending.len() < n {
            self.partner_pending.resize(n, 0.0);
        }
        let steps = n / HOP_SAMPLES;
        let user: Vec<f32> = self.user_pending.drain(..n).collect();
        let partner: Vec<f32> = self.partner_pending.drain(..n).collect();
        let mut out = Vec::with_capacity(steps);
        let mut pcm = Vec::with_capacity(PCM_SAMPLES);
        let r = (|| -> Result<()> {
            for s in 0..steps {
                let u = &user[s * HOP_SAMPLES..(s + 1) * HOP_SAMPLES];
                let p = &partner[s * HOP_SAMPLES..(s + 1) * HOP_SAMPLES];
                pcm.clear();
                for i in 0..HOP_SAMPLES {
                    pcm.push(u[i]);
                    pcm.push(p[i]);
                }
                let probs = self.model.step(&mut self.scratch, &pcm, &mut self.state)?;
                self.step_idx = self.step_idx.saturating_add(1);
                out.push(TurnStep {
                    step_idx: self.step_idx,
                    probs: TurnProbs::from_array(probs),
                });
            }
            Ok(())
        })();
        if r.is_err() {
            self.closed = true;
        }
        r?;
        Ok(out)
    }

    /// [`TurnAdapt::push`], then the rows through `policy`, returning the reply decisions it
    /// changed on these rows (empty when none did). Feeds the policy's track 0; to share one
    /// policy across several streams, call [`TurnAdapt::push`] and
    /// [`TurnPolicy::push_track`] with each stream's track id.
    pub fn push_with_policy(
        &mut self,
        policy: &mut TurnPolicy,
        user: &[f32],
        partner: &[f32],
    ) -> Result<Vec<TurnDecision>> {
        let rows = self.push(user, partner)?;
        Ok(policy.push(&rows))
    }

    /// [`TurnAdapt::push`] for audio at another sample rate or channel layout: each side is
    /// down-mixed (its `channels` interleaved channels averaged) and converted to 16 kHz by
    /// a stateful polyphase resampler (`resample::Resampler`), which keeps its history
    /// across calls so the stream is chunk-invariant. The user's audio stays the clock, as
    /// in [`TurnAdapt::push`].
    pub fn push_resampled(
        &mut self,
        user: &[f32],
        partner: &[f32],
        sample_rate: u32,
        channels: usize,
    ) -> Result<Vec<TurnStep>> {
        if self.closed {
            bail!("the stream stopped after an error: call reset() before pushing audio");
        }
        ensure!(
            sample_rate > 0,
            "sample_rate must be positive, got {sample_rate}"
        );
        ensure!(channels >= 1, "channels must be at least 1, got {channels}");
        let user = downmix(user, channels)?;
        let partner = downmix(partner, channels)?;
        let user = resample_side(&mut self.user_resampler, &user, sample_rate)?;
        let partner = resample_side(&mut self.partner_resampler, &partner, sample_rate)?;
        self.push(&user, &partner)
    }

    /// [`TurnAdapt::push`] for a call as it happens, each side's audio arriving in frames of
    /// its own: `now_us` is the current time in microseconds on a monotonic clock the caller
    /// reads at each push (either side may be empty when nothing came).
    ///
    /// Two rules keep the sides in real time, as in the Isocue SDK's `live=True` push:
    ///
    /// - When the user's next frame is more than 200 ms overdue (`now_us` past the last push
    ///   plus the audio it brought), the user's track has stopped — muted, or packets lost —
    ///   and silence stands in for it until it comes back.
    /// - When the partner's audio stays 200 ms ahead of the user's (more buffered than the
    ///   user has heard), it skips forward to the user's clock.
    ///
    /// Patience stands still while the program is busy (no push for over 100 ms), and a gap
    /// longer than 2 s is taken for a user who has gone silent, not a busy program.
    ///
    /// The live clock starts at the first `push_live` (`reset()` carries no clock); to anchor
    /// the initial patience at a session's start time, push an empty live frame there:
    /// `push_live(&[], &[], start_us)`.
    pub fn push_live(
        &mut self,
        user: &[f32],
        partner: &[f32],
        now_us: u64,
    ) -> Result<Vec<TurnStep>> {
        if self.closed {
            bail!("the stream stopped after an error: call reset() before pushing audio");
        }
        let spoken_us = user.len() as u64 * 1_000_000 / u64::from(SAMPLE_RATE);
        let played_us = partner.len() as u64 * 1_000_000 / u64::from(SAMPLE_RATE);
        // Partner audio arrives after the user's audio already buffered.
        if !partner.is_empty() {
            let buffered_user = self.user_pending.len();
            if self.partner_pending.len() < buffered_user {
                self.partner_pending.resize(buffered_user, 0.0);
            }
        }
        self.user_pending.extend_from_slice(user);
        self.partner_pending.extend_from_slice(partner);
        self.keep_time(spoken_us, played_us, now_us);
        self.drain_steps()
    }

    /// The live rules: silence for a user track that stopped, a skip for a partner track
    /// that stayed ahead.
    fn keep_time(&mut self, spoken_us: u64, played_us: u64, now: u64) {
        let rate = u64::from(SAMPLE_RATE);
        let waiting = self
            .partner_pending
            .len()
            .saturating_sub(self.user_pending.len()) as u64
            * 1_000_000
            / rate;
        let clock = self.live.get_or_insert(LiveClock {
            pushed_us: now,
            played_us: None,
            stall_us: now.saturating_add(1_000_000 + PATIENCE_US),
            skip_us: u64::MAX,
        });
        let busy = now
            .saturating_sub(clock.pushed_us.saturating_add(PATIENCE_US / 2))
            .min(BUSY_US);
        clock.pushed_us = now;
        clock.stall_us = clock.stall_us.saturating_add(busy);
        clock.skip_us = clock.skip_us.saturating_add(busy);
        let base = clock.played_us.unwrap_or(now).max(now);
        let to_play = (base - now + played_us).min(waiting);
        clock.played_us = Some(now + to_play);
        let late_us = waiting - to_play;
        let late = late_us * rate / 1_000_000;
        let longest = BUSY_US * rate / 1_000_000;
        if now >= clock.stall_us {
            let silence = late.min(longest) as usize;
            self.user_pending
                .splice(0..0, std::iter::repeat_n(0.0f32, silence));
            let drop_n = ((late - silence as u64) as usize).min(self.partner_pending.len());
            self.partner_pending.drain(..drop_n);
        } else if spoken_us > 0 {
            clock.skip_us = if late_us >= PATIENCE_US {
                clock.skip_us.min(now.saturating_add(PATIENCE_US))
            } else {
                u64::MAX
            };
            if now >= clock.skip_us {
                let drop_n = (late as usize).min(self.partner_pending.len());
                self.partner_pending.drain(..drop_n);
            }
        }
        if spoken_us > 0 {
            clock.stall_us = now.saturating_add(spoken_us).saturating_add(PATIENCE_US);
        }
    }

    /// Forgets the partner's audio still waiting for the user's — after an interruption
    /// nobody will hear the rest of what the agent was told.
    pub fn cut_partner(&mut self) {
        self.partner_pending.truncate(self.user_pending.len());
    }

    /// Moves the clock on by `steps` 10 ms steps the model does not hear, changing nothing
    /// else: what is known about the user stays, and audio that is buffered is heard after
    /// them. A policy sees the jump in the step numbers and starts a fresh track.
    pub fn advance_clock(&mut self, steps: u64) {
        self.step_idx = self.step_idx.saturating_add(steps);
    }

    /// [`TurnAdapt::push`] for one interleaved stereo signal — left the user, right the
    /// partner: `[user0, partner0, user1, partner1, …]`. Whole frames only.
    pub fn push_stereo(&mut self, interleaved: &[f32]) -> Result<Vec<TurnStep>> {
        ensure!(
            interleaved.len() % 2 == 0,
            "push_stereo: {} samples is not a whole number of [user, partner] frames",
            interleaved.len()
        );
        let n = interleaved.len() / 2;
        let mut user = Vec::with_capacity(n);
        let mut partner = Vec::with_capacity(n);
        for pair in interleaved.as_chunks::<2>().0 {
            user.push(pair[0]);
            partner.push(pair[1]);
        }
        self.push(&user, &partner)
    }
    /// [`TurnAdapt::push_stereo`], then the rows through `policy` (track 0, like
    /// [`TurnAdapt::push_with_policy`]).
    pub fn push_stereo_with_policy(
        &mut self,
        policy: &mut TurnPolicy,
        interleaved: &[f32],
    ) -> Result<Vec<TurnDecision>> {
        let rows = self.push_stereo(interleaved)?;
        Ok(policy.push(&rows))
    }
}

/// Queues one push's audio and returns how many samples per side its completed hops cover.
///
/// The user's audio is the clock: if the user has buffered audio the partner never covered,
/// silence stands in for it before the new partner audio. Leftover samples stay buffered for
/// the next push.
fn buffer_push(
    user_pending: &mut Vec<f32>,
    partner_pending: &mut Vec<f32>,
    user: &[f32],
    partner: &[f32],
) -> usize {
    let buffered_user = user_pending.len();
    if partner_pending.len() < buffered_user {
        partner_pending.resize(buffered_user, 0.0);
    }
    user_pending.extend_from_slice(user);
    partner_pending.extend_from_slice(partner);
    let steps = user_pending.len() / HOP_SAMPLES;
    let n = steps * HOP_SAMPLES;
    if partner_pending.len() < n {
        partner_pending.resize(n, 0.0);
    }
    n
}

/// Averages the interleaved channels of one side (`channels` samples per frame).
fn downmix(input: &[f32], channels: usize) -> Result<Vec<f32>> {
    if channels == 1 {
        return Ok(input.to_vec());
    }
    ensure!(
        input.len().is_multiple_of(channels),
        "interleaved PCM must hold whole frames of {channels} samples, got {}",
        input.len()
    );
    let mut out = Vec::with_capacity(input.len() / channels);
    for frame in input.chunks_exact(channels) {
        out.push(frame.iter().sum::<f32>() / channels as f32);
    }
    Ok(out)
}

/// Converts one side to 16 kHz, keeping the resampler (and its history) across calls while
/// the rate stays the same; a 16 kHz push drops it.
fn resample_side(
    slot: &mut Option<Resampler>,
    input: &[f32],
    sample_rate: u32,
) -> Result<Vec<f32>> {
    if sample_rate == SAMPLE_RATE {
        *slot = None;
        return Ok(input.to_vec());
    }
    if slot.as_ref().is_none_or(|r| r.in_rate() != sample_rate) {
        *slot = Some(Resampler::new(sample_rate, SAMPLE_RATE)?);
    }
    Ok(slot
        .as_mut()
        .expect("a resampler was just ensured")
        .process(input))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partner_audio_starts_at_the_users_clock() {
        let (mut user, mut partner) = (Vec::new(), Vec::new());
        // 100 user samples alone: no step, and no partner audio yet.
        assert_eq!(buffer_push(&mut user, &mut partner, &[1.0; 100], &[]), 0);
        assert!(partner.is_empty());
        // The next push brings the user to 200 samples (one 160-sample step). The new partner
        // audio belongs at the 100-sample mark of the user's clock, so 100 samples of silence
        // must stand in before it, not after it.
        assert_eq!(
            buffer_push(&mut user, &mut partner, &[2.0; 100], &[9.0; 100]),
            160
        );
        let taken_user: Vec<f32> = user.drain(..160).collect();
        let taken_partner: Vec<f32> = partner.drain(..160).collect();
        assert_eq!(&taken_user[..100], &[1.0; 100]);
        assert_eq!(&taken_user[100..], &[2.0; 60]);
        assert_eq!(&taken_partner[..100], &[0.0; 100]);
        assert_eq!(&taken_partner[100..], &[9.0; 60]);
        assert_eq!(user, vec![2.0; 40]);
        assert_eq!(partner, vec![9.0; 40]);
    }

    #[test]
    fn partner_audio_pushed_ahead_waits_for_the_users_clock() {
        let (mut user, mut partner) = (Vec::new(), Vec::new());
        assert_eq!(
            buffer_push(&mut user, &mut partner, &[1.0; 160], &[7.0; 320]),
            160
        );
        let taken_user: Vec<f32> = user.drain(..160).collect();
        let taken_partner: Vec<f32> = partner.drain(..160).collect();
        assert_eq!(taken_user, vec![1.0; 160]);
        assert_eq!(taken_partner, vec![7.0; 160]);
        assert_eq!(partner.len(), 160);
        // The waiting partner samples are heard on the next user hop, in order.
        assert_eq!(buffer_push(&mut user, &mut partner, &[2.0; 160], &[]), 160);
        let taken_partner: Vec<f32> = partner.drain(..160).collect();
        assert_eq!(taken_partner, vec![7.0; 160]);
        assert!(partner.is_empty());
    }
}
