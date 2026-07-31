//! Build script for ai_agent_seat.
//!
//! On macOS, the FreeSWITCH symbols (`switch_log_printf`, etc.) are resolved
//! at runtime when the module is loaded by the FreeSWITCH process. The
//! cdylib is linked with `-undefined,dynamic_lookup` so missing symbols
//! don't fail the link.
//!
//! Test binaries are *normal* executables and the linker is strict — it won't
//! accept unresolved `switch_*` symbols. The no-op stubs for those symbols
//! now live in `src/fs_test_stubs.rs` behind `#[cfg(test)]` (which confines
//! them to test builds by construction — linking a C stub into the cdylib
//! would shadow the real symbols and silently swallow every
//! `switch_event_fire` call). Previously this build script compiled a C stub
//! (`test_stubs.c`) and linked it via a `CARGO_FEATURE_TEST_STUBS` gate that
//! was never set (no such feature exists in Cargo.toml), so test binaries
//! failed to link.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    // macOS: tell the linker the cdylib is allowed to have unresolved
    // symbols (FreeSWITCH fills them in at module-load time).
    #[cfg(target_os = "macos")]
    println!("cargo:rustc-cdylib-link-arg=-Wl,-undefined,dynamic_lookup");

    println!("cargo:rerun-if-changed=build.rs");

    // Embed the git commit id so the module can log its exact build version at
    // load time. This makes it trivial to verify (from the FS log) which
    // source version of the module is actually loaded — e.g. after a reload
    // on macOS where the cdylib swap can silently fail to take effect.
    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string()));
    let commit = Command::new("git")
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
    let dirty = Command::new("git")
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
