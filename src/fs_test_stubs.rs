//! FreeSWITCH symbol stubs for test binaries — compiled ONLY under `#[cfg(test)]`.
//!
//! The test harness links the whole crate (including the `fswtch` rlib's
//! `switch_*` references) into a normal executable, which on macOS must
//! resolve every symbol at link time. The production cdylib instead leaves
//! these undefined and FreeSWITCH resolves them at dlopen time via
//! `-undefined,dynamic_lookup` — but the test executable cannot, and the
//! stubs must NOT be linked into the cdylib (they would shadow the real
//! symbols and silently swallow all `switch_event_fire` calls).
//!
//! This module replaces the former C stub (`test_stubs.c`, compiled in
//! build.rs) with Rust definitions gated by `#[cfg(test)]`, which confines
//! them to test builds by construction. Signatures are best-effort mirrors of
//! fswtch-sys; they return SUCCESS (0) + fake non-NULL handles but do NOT
//! model event semantics. Any test that needs real event behavior (read
//! headers, verify fire) must provide its own mock, not rely on these.
//!
//! NOTE: with `-Wl,-dead_strip` (rustc's default on macOS) unreferenced
//! stubs would be dropped; the `switch_*` references from `fswtch` keep the
//! ones that matter alive.

#![allow(non_snake_case)]

use std::ffi::{c_char, c_void};

type switch_status_t = i32;
type switch_text_channel_t = i32;
type switch_stack_t = i32;
type switch_event_types_t = i32;
type switch_vad_state_t = i32;

/// No-op stub; production code paths that call `fswtch::log_info` (e.g.
/// `VadProcessor::new`) don't break the test link. Silent by design — test
/// output stays clean.
///
/// The real symbol is C-variadic; defining a C-variadic fn requires nightly
/// (c_variadic), so this stub declares the fixed leading parameters only and
/// ignores them. The caller's variadic tail is not read — the stub returns a
/// constant, and on both AAPCS64 (fixed args in x0-x7, same slots a variadic
/// call uses) and SysV x86-64 this is benign for a param-ignoring stub.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_log_printf(
    _channel: switch_text_channel_t,
    _file: *const c_char,
    _func: *const c_char,
    _line: i32,
    _user_data: *mut c_void,
    _level: switch_text_channel_t,
    _fmt: *const c_char,
) -> switch_status_t {
    0
}

/// Link-only no-op stubs for `switch_event_*` symbols referenced by
/// `fswtch::Event`. Tests never call these (VAD off → `events::fire_*` is
/// never reached); they exist only so the test binary links.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_event_create_subclass_detailed(
    _file: *const c_char,
    _func: *const c_char,
    _line: i32,
    event: *mut *mut c_void,
    _event_id: switch_event_types_t,
    _subclass_name: *const c_char,
) -> switch_status_t {
    if !event.is_null() {
        unsafe { *event = 0x1 as *mut c_void };
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_event_add_header_string(
    _event: *mut c_void,
    _stack: switch_stack_t,
    _header_name: *const c_char,
    _data: *const c_char,
) -> switch_status_t {
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_event_fire_detailed(
    _file: *const c_char,
    _func: *const c_char,
    _line: i32,
    event: *mut *mut c_void,
    _user_data: *mut c_void,
) -> switch_status_t {
    // fswtch frees (destroy) the event after fire; NULL it so Drop's destroy
    // is a no-op double-free guard.
    if !event.is_null() {
        unsafe { *event = std::ptr::null_mut() };
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_event_get_header_idx(
    _event: *mut c_void,
    _header_name: *const c_char,
    _idx: i32,
) -> *const c_char {
    std::ptr::null()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_event_destroy(event: *mut *mut c_void) {
    if !event.is_null() {
        unsafe { *event = std::ptr::null_mut() };
    }
}

/// `fswtch::StreamingResample` uses a local linear interpolation for
/// integer-ratio upsampling (8k↔16k — the only rates the tests exercise), so
/// `switch_resample_process` is never actually called. But `new()`/`Drop`
/// still create/destroy the handle; the stubs hand out a fake non-NULL handle
/// and make destroy a no-op. Any future test exercising non-integer ratios
/// will hit `switch_resample_process` and need a real mock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_resample_perform_create(
    handle: *mut *mut c_void,
    _from_rate: u32,
    _to_rate: u32,
    _to_size: u32,
    _quality: i32,
    _channels: u32,
    _file: *const c_char,
    _func: *const c_char,
    _line: i32,
) -> switch_status_t {
    if !handle.is_null() {
        unsafe { *handle = 0x1 as *mut c_void };
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_resample_process(
    _handle: *mut c_void,
    _input: *mut i16,
    _input_len: u32,
) -> u32 {
    // No-op: returns 0 output samples.
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_resample_destroy(handle: *mut *mut c_void) {
    if !handle.is_null() {
        unsafe { *handle = std::ptr::null_mut() };
    }
}

/// Referenced by `aec_vad::events::fire_detected_speech` when a VAD event
/// fires during a test.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_core_session_get_channel(_session: *mut c_void) -> *mut c_void {
    0x1 as *mut c_void
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_channel_event_set_data(_channel: *mut c_void, _event: *mut c_void) {
}

/// `aec_vad::vad` uses `fswtch::Vad` (VadEngine::Earshot); fswtch unifies both
/// engines behind one `Vad` + enum API, so the FreeSWITCH engine's
/// `switch_vad_*` symbols are referenced in the compiled method bodies even
/// though the Earshot arm never calls them at runtime. These stubs exist so
/// the test binary links; the Earshot tests never execute them.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_vad_init(_sample_rate: i32, _channels: i32) -> *mut c_void {
    0x1 as *mut c_void
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_vad_process(
    _vad: *mut c_void,
    _data: *mut i16,
    _samples: i32,
) -> switch_vad_state_t {
    0 // SWITCH_VAD_STATE_NONE
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_vad_destroy(vad: *mut *mut c_void) {
    if !vad.is_null() {
        unsafe { *vad = std::ptr::null_mut() };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_vad_reset(_vad: *mut c_void) {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_vad_get_state(_vad: *mut c_void) -> switch_vad_state_t {
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_vad_set_mode(_vad: *mut c_void, _mode: i32) -> i32 {
    0 // SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_vad_set_param(_vad: *mut c_void, _key: *const c_char, _val: i32) {}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch_vad_state2str(_state: switch_vad_state_t) -> *const c_char {
    c"NONE".as_ptr()
}
