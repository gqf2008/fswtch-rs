#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]
// Toolchains used locally and in CI add/rename lints; unknown names must not
// fail the build.
#![allow(unknown_lints)]
// Rustc lint in newer toolchains: bindgen's generated enum-signedness helpers
// trigger it on Linux (the transmute is unnecessary on that ABI).
#![allow(unnecessary_transmutes)]
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(
    clippy::missing_safety_doc,
    clippy::ptr_offset_with_cast,
    clippy::too_many_arguments,
    clippy::useless_transmute
)]

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
