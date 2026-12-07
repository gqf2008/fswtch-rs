//! Ownership of FreeSWITCH sessions requested by an endpoint's
//! `outgoing_channel` callback until they are handed over or refused.

use crate::{CallState, ChannelState, Result, Session, sys};

/// A session created by [`crate::endpoint::request_session`] that FreeSWITCH has
/// not taken ownership of yet.
///
/// [`Session`] is a `Copy`, callback-scoped handle. A *requested* session is
/// published in FreeSWITCH's global session table from the moment it is created
/// and must be cleaned up by its creator. This type carries that ownership and
/// holds a **session read lock** for its whole lifetime: FreeSWITCH's teardown
/// needs the session write lock, so the session cannot be freed underneath the
/// wrapper while it is alive. The lock is acquired through
/// `switch_core_session_perform_locate` after the UUID we generated is requested,
/// so a concurrent `uuid_kill` between request and lock cannot hand back a freed
/// pointer (the lookup happens under FreeSWITCH's session-table mutex).
/// Do not keep the wrapper beyond the `outgoing_channel` callback: while it is
/// alive, teardown of that session blocks on the write lock.
///
/// - [`crate::OutgoingResult::success`] consumes the wrapper and hands the session
///   to FreeSWITCH (the accepted path).
/// - [`destroy`](Self::destroy) — or simply dropping the wrapper — refuses the
///   leg: the session is hung up and FreeSWITCH's own state-machine thread runs
///   teardown (`SSF_DESTROYED`, write lock, destroy), exactly as for a normally
///   hung-up call.
///
/// # Accepted path
///
/// There is no `Channel` accessor, so the pre-handover calls a synthesized
/// endpoint needs are delegated:
///
/// ```no_run
/// # use fswtch_rs::{ChannelState, OutgoingResult, RequestedSession};
/// # fn accept(requested: RequestedSession) -> OutgoingResult {
/// requested.set_state(ChannelState::INIT); // mandatory: leave CS_NEW
/// requested.set_audio_flag();
/// requested.mark_answered().expect("answer");
/// OutgoingResult::success(requested)
/// # }
/// ```
///
/// Without the `CS_INIT` transition FreeSWITCH's state machine abandons the call
/// with `WRONG_CALL_STATE` after about ten seconds. The trampoline also clones
/// the originator's caller profile onto the new leg when the endpoint did not set
/// one (FreeSWITCH's `originate` flips the caller ID on it and crashes on NULL).
///
/// # Why there is no `Deref` / `channel()` / `into_session`
///
/// [`Session`] and [`crate::Channel`] are `Copy`, so handing one out would let
/// safe code keep a second handle past `destroy()`/handover and touch a session
/// (or channel) FreeSWITCH may already have freed. Configuration before handover
/// therefore goes through the delegated methods below; the wrapper cannot leak a
/// bare handle into safe code.
///
/// # Why this exists
///
/// FreeSWITCH's `switch_core_session_outgoing_channel` returns the cause from a
/// failed endpoint `outgoing_channel` callback **without** destroying the
/// requested session (`switch_core_session.c`: the non-`SUCCESS` path only
/// `UNPROTECT_INTERFACE`s and returns), and `switch_ivr_originate` only logs the
/// failure. The endpoint that called `switch_core_session_request_uuid` owns the
/// session — and its memory pool — on every failure path after that call.
pub struct RequestedSession {
    handover: Option<SessionHandover>,
}

impl RequestedSession {
    /// Wraps a session that `request_session` has already read-locked through
    /// `switch_core_session_perform_locate`.
    pub(crate) fn from_locked(session: Session) -> Self {
        Self {
            handover: Some(SessionHandover::from_locked(session)),
        }
    }

    /// The owned session, copied out internally. Never exposed: see the type-level
    /// "Why there is no `Deref`" notes.
    fn owned(&self) -> Session {
        self.handover
            .as_ref()
            .expect("RequestedSession owns a session until it is consumed")
            .session()
    }

    /// The session's channel, if it still has one. Never handed out: `Channel` is
    /// `Copy` and could outlive the wrapper.
    fn channel(&self) -> Option<crate::Channel> {
        self.owned().channel()
    }

    fn channel_required(&self) -> Result<crate::Channel> {
        self.channel()
            .ok_or_else(|| crate::SwitchError::new(crate::FALSE))
    }

    /// See [`Session::uuid`]. Useful for keying per-call state before handover.
    pub fn uuid(&self) -> Option<String> {
        self.owned().uuid()
    }

    /// See [`Session::id`].
    pub fn id(&self) -> u64 {
        self.owned().id()
    }

    /// See [`crate::Channel::variable`].
    pub fn variable(&self, name: impl AsRef<str>) -> Result<Option<String>> {
        match self.channel() {
            Some(channel) => channel.variable(name),
            None => Ok(None),
        }
    }

    /// See [`crate::Channel::set_variable`] — the usual pre-handover configuration.
    pub fn set_variable(&self, name: impl AsRef<str>, value: &str) -> Result<()> {
        self.channel_required()?.set_variable(name, value)
    }

    /// Clones `profile` onto this session's pool and attaches it.
    ///
    /// The profile passed to `outgoing_channel` belongs to the originator and may
    /// be freed before this leg ends, so it must be cloned rather than borrowed.
    /// (A synthesized leg without a profile makes FreeSWITCH's `originate` crash
    /// when it flips the caller ID.)
    pub fn set_caller_profile(&self, profile: &crate::CallerProfile) {
        if let Some(channel) = self.channel() {
            let raw = self.owned().as_ptr();
            // SAFETY: `raw` is the live requested session; the clone is allocated
            // on its pool and outlives the originator's profile.
            let clone = unsafe { sys::switch_caller_profile_clone(raw, profile.as_ptr()) };
            if !clone.is_null() {
                // SAFETY: `clone` is pool-owned by `raw`; the channel belongs to
                // the same session.
                unsafe { sys::switch_channel_set_caller_profile(channel.as_ptr(), clone) };
            }
        }
    }

    /// See [`crate::Channel::set_name`].
    pub fn set_name(&self, name: &str) -> Result<()> {
        self.channel_required()?.set_name(name)
    }

    /// The channel's current state, if it still has one.
    pub fn state(&self) -> Option<crate::ChannelState> {
        self.channel().map(|channel| channel.state())
    }

    /// See [`crate::Channel::set_state`]. A synthesized endpoint must move the
    /// accepted session out of `CS_NEW` (normally to `CS_INIT`) before returning
    /// [`crate::OutgoingResult::success`]; otherwise FreeSWITCH's state machine
    /// abandons the call with `WRONG_CALL_STATE`.
    pub fn set_state(&self, state: ChannelState) -> ChannelState {
        self.channel()
            .map_or(state, |channel| channel.set_state(state))
    }

    /// See [`crate::Channel::set_callstate`].
    pub fn set_callstate(&self, state: CallState) {
        if let Some(channel) = self.channel() {
            channel.set_callstate(state);
        }
    }

    /// See [`crate::Channel::mark_answered`] — synthesized endpoints call this
    /// before handover so the originator's bridge completes.
    pub fn mark_answered(&self) -> Result<()> {
        self.channel_required()?.mark_answered()
    }

    /// See [`crate::Channel::set_audio_flag`] — synthesized endpoints call this
    /// before handover so the bridge wires media through the endpoint.
    pub fn set_audio_flag(&self) {
        if let Some(channel) = self.channel() {
            channel.set_audio_flag();
        }
    }

    /// See [`Session::read_sample_rate`].
    pub fn read_sample_rate(&self) -> u32 {
        self.owned().read_sample_rate()
    }

    /// See [`Session::read_samples_per_packet`].
    pub fn read_samples_per_packet(&self) -> u32 {
        self.owned().read_samples_per_packet()
    }

    /// See [`Session::write_sample_rate`].
    pub fn write_sample_rate(&self) -> u32 {
        self.owned().write_sample_rate()
    }

    /// See [`Session::write_samples_per_packet`].
    pub fn write_samples_per_packet(&self) -> u32 {
        self.owned().write_samples_per_packet()
    }

    /// See [`Session::init_read_codec`].
    pub fn init_read_codec(
        &self,
        implementation: impl AsRef<str>,
        rate: u32,
        ms: u32,
        channels: u32,
    ) -> Result<()> {
        self.owned()
            .init_read_codec(implementation, rate, ms, channels)
    }

    /// See [`Session::init_write_codec`].
    pub fn init_write_codec(
        &self,
        implementation: impl AsRef<str>,
        rate: u32,
        ms: u32,
        channels: u32,
    ) -> Result<()> {
        self.owned()
            .init_write_codec(implementation, rate, ms, channels)
    }

    /// See [`Session::set_external_id`].
    pub fn set_external_id(&self, external_id: impl AsRef<str>) -> Result<()> {
        self.owned().set_external_id(external_id)
    }

    /// `true` if the state-machine thread is running (expected to be `false`
    /// before handover; if it is `true`, FreeSWITCH owns the session).
    pub fn running(&self) -> bool {
        self.owned().running()
    }

    /// `true` if the state-machine thread has been started (see [`running`](Self::running)).
    pub fn started(&self) -> bool {
        self.owned().started()
    }

    /// Refuses the leg: hangs the session up and lets FreeSWITCH's state-machine
    /// thread run the normal teardown. Dropping the wrapper does the same.
    ///
    /// The wrapper holds the session read lock, so the session is still alive
    /// while it is hung up; the teardown thread blocks on its write lock until
    /// this function releases the read lock. `switch_channel_perform_hangup`
    /// assigns `CS_HANGUP` directly (unlike `set_state`, there is no transition
    /// assert) and launches the thread because the session is not running yet.
    /// The endpoint's `state_change`/`kill_channel` callbacks run synchronously on
    /// this thread while the wrapper still holds the session read lock. Do not hold
    /// a lock or guard across this call that those callbacks also take, and do not
    /// perform blocking session write-lock operations from them — either deadlocks.
    /// `Drop` (including `?`/panic paths) behaves the same way.
    pub fn destroy(self) {
        // Dropping the handover runs the teardown above.
        drop(self);
    }

    pub(crate) fn into_handover(mut self) -> SessionHandover {
        self.handover
            .take()
            .expect("RequestedSession is consumed at most once")
    }
}

/// Read lock held from `request_session` until handover/refusal.
///
/// FreeSWITCH's teardown takes the session *write* lock before it frees the
/// session, so as long as this guard is alive the session cannot be freed
/// underneath the wrapper.
struct SessionReadLock {
    raw: *mut sys::switch_core_session_t,
}

impl Drop for SessionReadLock {
    fn drop(&mut self) {
        // SAFETY: the read lock was acquired in `SessionHandover::new` via
        // `switch_core_session_read_lock`; it is released exactly once here.
        unsafe { sys::switch_core_session_rwunlock(self.raw) };
    }
}

/// Ownership of a requested session across the handover/refusal decision.
///
/// Dropping an unpublished handover hands the session to FreeSWITCH's own
/// state-machine thread for teardown; dropping a published one only releases the
/// read lock.
pub(crate) struct SessionHandover {
    session: Session,
    read_lock: Option<SessionReadLock>,
    published: bool,
}

impl SessionHandover {
    /// Wraps a session the caller has already read-locked through
    /// `switch_core_session_perform_locate` (in `request_session`).
    fn from_locked(session: Session) -> Self {
        Self {
            session,
            read_lock: Some(SessionReadLock {
                raw: session.as_ptr(),
            }),
            published: false,
        }
    }

    pub(crate) fn session(&self) -> Session {
        self.session
    }

    /// Marks the session as handed to FreeSWITCH; `Drop` then only releases the
    /// read lock instead of tearing the session down.
    pub(crate) fn mark_published(&mut self) {
        self.published = true;
    }
}

impl Drop for SessionHandover {
    fn drop(&mut self) {
        if !self.published {
            // Refused, or a `success` result dropped before the trampoline
            // published it: hand the session to FreeSWITCH's own teardown
            // instead of leaking it.
            hang_up_requested(self.session);
        }
        // Release the read lock last: a teardown thread launched above blocks on
        // its write lock until this point, then destroys the session itself.
        // Nothing may touch `session` after this.
        self.read_lock.take();
    }
}

/// Makes FreeSWITCH's state-machine thread tear `session` down.
///
/// The caller holds the session read lock (so the session is alive). For a
/// never-started session `switch_channel_perform_hangup` marks `CS_HANGUP` and
/// launches the thread, which then sets `SSF_DESTROYED`, takes the write lock and
/// runs the normal destroy path. The caller must not touch the session once the
/// read lock is released.
fn hang_up_requested(session: Session) {
    if session.running() || session.started() {
        log_owned_elsewhere(session);
        return;
    }
    let raw = session.as_ptr();
    // SAFETY: the caller holds the session read lock and just checked the thread
    // flags; `get_channel` returns the live session's channel.
    let channel = unsafe { sys::switch_core_session_get_channel(raw) };
    if channel.is_null() {
        crate::log_error(
            "fswtch-session",
            "requested session has no channel; leaving it to FreeSWITCH",
        );
        return;
    }
    // SAFETY: `channel` belongs to the live session. `perform_hangup` assigns
    // CS_HANGUP directly (no state-transition assert) and launches the state
    // machine because the session is not running/started. It also runs the
    // endpoint's state_change/kill_channel callbacks on this thread.
    unsafe {
        sys::switch_channel_perform_hangup(
            channel,
            c"fswtch-rs/requested.rs".as_ptr(),
            c"RequestedSession".as_ptr(),
            line!() as i32,
            sys::switch_call_cause_t_SWITCH_CAUSE_NORMAL_CLEARING,
        );
    }
}

/// Logs that FreeSWITCH (not this wrapper) now owns a requested session.
fn log_owned_elsewhere(session: Session) {
    crate::log_error(
        "fswtch-session",
        format!(
            "RequestedSession [{}] is already running/started; leaving teardown to FreeSWITCH",
            session.uuid().unwrap_or_default()
        ),
    );
}
