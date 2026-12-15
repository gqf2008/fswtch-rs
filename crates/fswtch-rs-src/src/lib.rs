//! Packaged FreeSWITCH headers for the default `bundled` bindgen build.
//!
//! Baseline: upstream FreeSWITCH **v1.11.5** tag (commit `4bd5e80`), copied verbatim into
//! `freeswitch/src/include`, `freeswitch/libs/apr/include` and `freeswitch/libs/libteletone/src`.
//! Upstream does not vendor speexdsp, so `freeswitch/libs/speexdsp/include` comes from the
//! speexdsp headers and is not part of the FreeSWITCH tag.

use std::path::PathBuf;

pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("freeswitch")
}

pub fn include_dirs() -> Vec<PathBuf> {
    let root = root();
    [
        "src/include",
        "libs/apr/include",
        "libs/libteletone/src",
        "libs/speexdsp/include",
    ]
    .into_iter()
    .map(|relative| root.join(relative))
    .collect()
}
