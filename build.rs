//! Build script for mod_voice_seat_endpoint.
//!
//! On macOS, the FreeSWITCH symbols (`switch_log_printf`, etc.) are resolved
//! at runtime when the module is loaded by the FreeSWITCH process. The
//! cdylib is linked with `-undefined,dynamic_lookup` so missing symbols
//! don't fail the link.
//!
//! For `cargo test`, the test binary is a *normal* executable and the
//! linker is strict — it won't accept unresolved `switch_log_printf`.
//! We compile a tiny C stub (`tests_stubs.c`) and link it into test
//! binaries, providing a no-op `switch_log_printf` so production code
//! paths that call `fswtch::log_info` (e.g. `VadProcessor::new`) don't
//! break the build. The stub is silent by design — test output stays
//! clean.

use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    // macOS: tell the linker the cdylib is allowed to have unresolved
    // symbols (FreeSWITCH fills them in at module-load time).
    #[cfg(target_os = "macos")]
    println!("cargo:rustc-cdylib-link-arg=-Wl,-undefined,dynamic_lookup");

    // For test binaries, link our C stub so the test executable has a
    // definition of `switch_log_printf` (and the other FS symbols the
    // production code path references). The stub is silent — the unit
    // tests don't assert anything about log output, they just need the
    // symbol to exist so the test binary can be linked.
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR set by cargo"));
    let stub_c = out_dir.join("test_stubs.c");
    let stub_o = out_dir.join("test_stubs.o");

    fs::write(
        &stub_c,
        r#"
        // No-op stubs for FreeSWITCH symbols referenced by `fswtch`.
        // These are only linked into test binaries (see build.rs); the
        // production cdylib resolves them at runtime via dynamic_lookup.

        #include <stdarg.h>
        #include <stdint.h>

        typedef int32_t switch_status_t;
        typedef int32_t switch_text_channel_t;

        switch_status_t switch_log_printf(
            switch_text_channel_t channel,
            const char *file,
            const char *func,
            int line,
            void *user_data,
            switch_text_channel_t level,
            const char *fmt,
            ...
        ) {
            (void)channel; (void)file; (void)func; (void)line;
            (void)user_data; (void)level; (void)fmt;
            return 0;
        }

        // Link-only no-op stubs for switch_event_* symbols referenced by
        // fswtch::Event. The bug.rs chunking tests never call these (VAD off,
        // so events::fire_* is never reached) — the stubs exist only so the
        // test binary links under `-Wl,-dead_strip`. Signatures are
        // best-effort mirrors of fswtch-sys; they return SUCCESS (0) + a
        // non-NULL event pointer but do NOT model event semantics. Any test
        // that needs real event behavior (read headers, verify fire) must
        // provide its own mock, not rely on these.
        #include <stddef.h>
        typedef int32_t switch_stack_t;
        typedef int32_t switch_event_types_t;
        struct switch_event;
        typedef struct switch_event switch_event_t;

        switch_status_t switch_event_create_subclass_detailed(
            const char *file,
            const char *func,
            int line,
            switch_event_t **event,
            switch_event_types_t event_id,
            const char *subclass_name
        ) {
            (void)file; (void)func; (void)line; (void)event_id; (void)subclass_name;
            if (event) { *event = (switch_event_t *)0x1; }
            return 0;
        }

        switch_status_t switch_event_add_header_string(
            switch_event_t *event,
            switch_stack_t stack,
            const char *header_name,
            const char *data
        ) {
            (void)event; (void)stack; (void)header_name; (void)data;
            return 0;
        }

        switch_status_t switch_event_fire_detailed(
            const char *file,
            const char *func,
            int line,
            switch_event_t **event,
            void *user_data
        ) {
            (void)file; (void)func; (void)line; (void)user_data;
            // fswtch frees (destroy) the event after fire; NULL it so Drop's
            // destroy is a no-op double-free guard.
            if (event) { *event = (switch_event_t *)0; }
            return 0;
        }

        const char *switch_event_get_header_idx(
            switch_event_t *event,
            const char *header_name,
            int idx
        ) {
            (void)event; (void)header_name; (void)idx;
            return (const char *)0;
        }

        void switch_event_destroy(switch_event_t **event) {
            if (event) { *event = (switch_event_t *)0; }
        }

        // ── switch_resample_* stubs ──
        // fswtch::StreamingResample uses a local linear interpolation for
        // integer-ratio upsampling (8k↔16k — the only rates our tests
        // exercise), so `switch_resample_process` is never actually
        // called. But `StreamingResample::new()` and `Drop` still call
        // `switch_resample_perform_create` / `_destroy` to manage a
        // handle. The stubs here hand out a fake non-NULL handle so
        // construction succeeds, and make destroy a no-op. Any future
        // test that exercises non-integer ratios will hit
        // `switch_resample_process` and need to either provide its own
        // mock or link against a real libfreeswitch.
        struct switch_audio_resampler;
        typedef struct switch_audio_resampler switch_audio_resampler_t;

        switch_status_t switch_resample_perform_create(
            switch_audio_resampler_t **handle,
            uint32_t from_rate,
            uint32_t to_rate,
            uint32_t to_size,
            int32_t quality,
            uint32_t channels,
            const char *file,
            const char *func,
            int line
        ) {
            (void)from_rate; (void)to_rate; (void)to_size;
            (void)quality; (void)channels;
            (void)file; (void)func; (void)line;
            if (handle) { *handle = (switch_audio_resampler_t *)0x1; }
            return 0; // SWITCH_STATUS_SUCCESS
        }

        uint32_t switch_resample_process(
            switch_audio_resampler_t *handle,
            int16_t *input,
            uint32_t input_len
        ) {
            (void)handle; (void)input; (void)input_len;
            // No-op: returns 0 output samples. Tests that need real
            // resampling output should link against a real libfreeswitch.
            return 0;
        }

        void switch_resample_destroy(switch_audio_resampler_t **handle) {
            if (handle) { *handle = (switch_audio_resampler_t *)0; }
        }

        // ── switch_channel_event_set_data + switch_core_session_get_channel ──
        // Referenced by aec_vad::events::fire_detected_speech when a VAD
        // event fires during a test. The chunking tests (VAD off) never
        // reach this path, but the VAD-on tests in vad.rs do.
        struct switch_channel;
        typedef struct switch_channel switch_channel_t;
        struct switch_core_session;
        typedef struct switch_core_session switch_core_session_t;

        switch_channel_t *switch_core_session_get_channel(
            switch_core_session_t *session
        ) {
            (void)session;
            return (switch_channel_t *)0x1;
        }

        void switch_channel_event_set_data(
            switch_channel_t *channel,
            switch_event_t *event
        ) {
            (void)channel; (void)event;
        }

        // ── switch_vad_* stubs ──
        // aec_vad::vad uses `fswtch::Vad` (VadEngine::Earshot). fswtch unifies both
        // engines behind one `Vad` + enum API, so the FreeSwitch engine's
        // `switch_vad_*` symbols are referenced in the compiled method bodies
        // (with_engine/process/Drop/set_param/set_mode/reset/get_state/state2str)
        // even though the Earshot arm never calls them at runtime. These stubs
        // exist so the test binary links; the Earshot tests never execute them
        // (signatures are best-effort mirrors of fswtch-sys, link-only).
        struct switch_vad;
        typedef struct switch_vad switch_vad_t;
        typedef int32_t switch_vad_state_t;

        switch_vad_t *switch_vad_init(int sample_rate, int channels) {
            (void)sample_rate; (void)channels;
            return (switch_vad_t *)0x1;
        }

        switch_vad_state_t switch_vad_process(
            switch_vad_t *vad,
            int16_t *data,
            switch_vad_state_t samples
        ) {
            (void)vad; (void)data; (void)samples;
            return 0; // SWITCH_VAD_STATE_NONE
        }

        void switch_vad_destroy(switch_vad_t **vad) {
            if (vad) { *vad = (switch_vad_t *)0; }
        }

        void switch_vad_reset(switch_vad_t *vad) {
            (void)vad;
        }

        switch_vad_state_t switch_vad_get_state(switch_vad_t *vad) {
            (void)vad;
            return 0;
        }

        int switch_vad_set_mode(switch_vad_t *vad, int mode) {
            (void)vad; (void)mode;
            return 0; // SUCCESS
        }

        void switch_vad_set_param(switch_vad_t *vad, const char *key, int val) {
            (void)vad; (void)key; (void)val;
        }

        const char *switch_vad_state2str(switch_vad_state_t state) {
            (void)state;
            return "NONE";
        }
        "#,
    )
    .expect("write test_stubs.c");

    // Compile the C stub. We invoke `cc` directly so we don't take a
    // dependency on the `cc` crate (and `Cargo.toml` says "no new
    // dependencies" per the task boundary).
    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_owned());
    let status = std::process::Command::new(&cc)
        .arg("-c")
        .arg(&stub_c)
        .arg("-o")
        .arg(&stub_o)
        .status()
        .expect("failed to invoke cc for test_stubs.c");
    assert!(status.success(), "cc failed compiling test_stubs.c");

    // Link the stub into test/bench/example binaries ONLY. The production
    // cdylib must NOT link these stubs — it resolves switch_event_* at runtime
    // from the FreeSWITCH process via dynamic_lookup. Linking the stubs into
    // the cdylib shadows the real symbols, making all switch_event_fire calls
    // hit the no-op stub (events silently never fire).
    //
    // `CARGO_BIN_NAME` is set for binary crates (including examples); the
    // former `target.contains("test")` heuristic was wrong — TARGET is the
    // platform triple (e.g. "aarch64-apple-darwin"), never contains "test".
    // `CARGO_CFG_TEST` is set when rustc is invoked with `--cfg test` (i.e.
    // `cargo test` builds).
    let is_test_binary = env::var_os("CARGO_FEATURE_TEST_STUBS").is_some();
    if is_test_binary {
        println!("cargo:rustc-link-arg={}", stub_o.display());
    }
    println!("cargo:rerun-if-changed=build.rs");

    // Embed the git commit id so the module can log its exact build version at
    // load time. This makes it trivial to verify (from the FS log) which
    // source version of mod_voice_seat_endpoint is actually loaded — e.g. after a reload
    // on macOS where the cdylib swap can silently fail to take effect.
    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string()));
    let commit = std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(&manifest_dir)
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());
    // Mark -dirty if the working tree has uncommitted changes, so a locally
    // hacked build is never mistaken for a clean commit.
    let dirty = std::process::Command::new("git")
        .args(["diff", "--quiet"])
        .current_dir(&manifest_dir)
        .status()
        .map(|st| !st.success())
        .unwrap_or(false);
    let version = if dirty {
        format!("{}-dirty", commit)
    } else {
        commit
    };
    println!(
        "cargo:rustc-env=MOD_VOICE_SEAT_ENDPOINT_BUILD_VERSION={}",
        version
    );
    // Rebuild when HEAD moves or the index/worktree changes.
    println!("cargo:rerun-if-changed=.git/HEAD");
    println!("cargo:rerun-if-changed=.git/index");
}
