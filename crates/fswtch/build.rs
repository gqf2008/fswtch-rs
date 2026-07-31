//! Build script for fswtch.
//!
//! On macOS, FreeSWITCH module cdylibs (the `mod_*` examples) reference
//! `switch_*` symbols that are resolved at runtime when FreeSWITCH loads the
//! module. The linker must be told undefined symbols are allowed
//! (`-undefined,dynamic_lookup`), otherwise the example cdylibs fail to link.
//! Same flag as the root ai-agent-seat build.rs and crates/fswtch-apm.
//! Linux shared libraries allow undefined symbols by default, so no flag is
//! needed there.

fn main() {
    // `cargo:rustc-cdylib-link-arg` is dropped by cargo for example targets
    // ("does not contain a cdylib target" — it only considers lib/bins), and
    // the `rustc-link-arg-examples` spelling is likewise ignored. The plain
    // `cargo:rustc-link-arg` (all targets) is verified to reach the example
    // cdylib links; it also applies to the package's lib, which is an rlib
    // (no link step) so it is inert there.
    #[cfg(target_os = "macos")]
    println!("cargo:rustc-link-arg=-Wl,-undefined,dynamic_lookup");

    println!("cargo:rerun-if-changed=build.rs");
}
