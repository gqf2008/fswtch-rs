//! Build script for fswtch-unicast.
//!
//! On macOS, FreeSWITCH module cdylibs reference `switch_*` symbols that are
//! resolved at runtime when FreeSWITCH loads the module. The linker must be
//! told undefined symbols are allowed (`-undefined,dynamic_lookup`), otherwise
//! the cdylib fails to link. Same flag as the root ai-agent-seat build.rs,
//! crates/fswtch and crates/fswtch-apm. Linux shared libraries allow undefined
//! symbols by default, so no flag is needed there.
//!
//! `rustc-cdylib-link-arg` reaches this package's own cdylib lib target (it is
//! only dropped for example targets, which this crate does not have).

fn main() {
    #[cfg(target_os = "macos")]
    println!("cargo:rustc-cdylib-link-arg=-Wl,-undefined,dynamic_lookup");

    println!("cargo:rerun-if-changed=build.rs");
}
