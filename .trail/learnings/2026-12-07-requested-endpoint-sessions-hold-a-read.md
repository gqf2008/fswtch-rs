---
title: "Requested endpoint sessions hold a read lock; FreeSWITCH's own thread does teardown"
author: "高庆丰"
date: 2026-12-07
branch: fix/endpoint-request-session-ownership
cost: { minutes: 95, tokens: 421892 }
id: l-89f7aa06
scope: repo
status: active
src: agent
touches:
  - AGENTS.md
  - CHANGELOG.md
  - CLAUDE.md
  - Cargo.lock
  - Cargo.toml
  - crates/fswtch-rs-apm/Cargo.toml
  - crates/fswtch-rs-rt/src/lib.rs
  - crates/fswtch-rs-sys/Cargo.toml
  - crates/fswtch-rs/Cargo.toml
  - crates/fswtch-rs/examples/mod_endpoint_skeleton.rs
---

## Decided
A requested FreeSWITCH session is wrapped in a non-Copy owner that acquires the session read lock through switch_core_session_perform_locate after requesting a caller-generated UUID. Refusal/drop calls switch_channel_perform_hangup (assigns CS_HANGUP directly and launches the state-machine thread) and then releases the read lock; FreeSWITCH's thread sets SSF_DESTROYED, takes the write lock and destroys. Acceptance consumes the wrapper via OutgoingResult::success, which holds the read lock until the trampoline writes the new-session out-param and then releases it.
- Accepted outgoing legs must call set_state(ChannelState::INIT), set_audio_flag() and mark_answered() before OutgoingResult::success. Otherwise FreeSWITCH's state machine stays in CS_NEW and abandons the call with WRONG_CALL_STATE after roughly ten seconds.
- request_session generates its own UUID, passes it to switch_core_session_request_uuid, then takes the session read lock through switch_core_session_perform_locate. The lookup under the session-table mutex closes the request-to-lock use-after-free window.
- The read lock is what keeps the session alive: FreeSWITCH teardown needs the write lock and blocks until the wrapper releases it.

## Tried and ruled out
- Returning a Copy Session plus a destroy method: double-destroy reachable through any copy.
- Deref to Session or exposing channel(): safe code can keep the Copy handle past destroy and use-after-free the session/channel.
- Calling switch_core_session_perform_destroy ourselves after taking the write lock and marking CS_HANGUP: CS_HANGUP only blocks switch_core_session_read_lock, not force_locate (SSF_DESTROYED is private); set_state can assert/abort on transitions; callbacks run under the write lock.
- Exposing into_session(): leaks a bare Copy Session that safe code cannot clean up.
- Writing the callback result cause into the trampoline's 7th argument: that argument is cancel_cause, polled by originate, not a result out-param. Writing it cancels accepted legs and stops failover.
- Writing the session pool into the trampoline's pool argument: it is an in-param for a donated pool; FreeSWITCH never reads it back.
- Exposing a bare Channel/Session (Deref, channel(), into_session): safe code can keep the Copy handle past destroy and use-after-free.
- Calling switch_core_session_perform_destroy ourselves after a write lock plus CS_HANGUP: CS_HANGUP does not block force_locate (SSF_DESTROYED is private), set_state can assert on transitions, and callbacks run under the write lock. Hand teardown to FreeSWITCH's own thread via switch_channel_perform_hangup instead.

## Watch out
- switch_core_session_request_uuid publishes the session in the global table before the read lock is taken; a concurrent uuid_kill in that instant is an inherent race.
- The endpoint's state_change/kill_channel callbacks run synchronously while the wrapper holds the read lock; a blocking Session::write_lock inside them deadlocks.
- Do not keep the wrapper past the outgoing_channel callback: teardown of that session blocks on the write lock.
- Accepted legs must call set_state(CS_INIT), set_audio_flag and mark_answered before success; otherwise FreeSWITCH abandons the call with WRONG_CALL_STATE.
- An accepted leg must carry a caller profile: FreeSWITCH's originate flips the caller ID on it and segfaults on NULL. set_caller_profile must clone onto the new session's pool; the trampoline clones the originator's profile as a safety net.

In the code:
- crates/fswtch-rs/src/session.rs: RequestedSession, SessionHandover, SessionReadLock, hang_up_requested
- crates/fswtch-rs/src/endpoint.rs: OutgoingResult::success / publish, outgoing_trampoline
- workspace version 0.11.0
- The trampoline's pool and cancel_cause arguments are in-params; never write them.
- state_change/kill_channel run synchronously on the outgoing_channel thread while the wrapper holds the read lock; holding a lock those callbacks take deadlocks.
- Do not keep RequestedSession past the callback; teardown of that session blocks on the write lock.
- Declared MSRV must be 1.88 because of edition-2024 let-chains; 1.87 metadata was false.

- crates/fswtch-rs/src/requested.rs: RequestedSession, accepted-path methods, SessionHandover, hang_up_requested
- crates/fswtch-rs/src/endpoint.rs: request_session UUID+locate, outgoing_trampoline in-params
- crates/fswtch-rs/examples/mod_endpoint_skeleton.rs
- crates/fswtch-rs/Cargo.toml: rust-version 1.88
