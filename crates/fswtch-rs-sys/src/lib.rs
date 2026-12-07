#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]
// Newer clippy adds lints to this list; cargo/clippy versions used locally and
// in CI differ, so unknown names must not fail the build.
#![allow(unknown_lints)]
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(
    clippy::missing_safety_doc,
    clippy::ptr_offset_with_cast,
    clippy::too_many_arguments,
    // Bindgen's enum-signedness helpers: the transmute is unnecessary on some
    // ABIs (Linux) and not others; generated code, not ours to rewrite.
    clippy::unnecessary_transmute,
    clippy::useless_transmute
)]

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
