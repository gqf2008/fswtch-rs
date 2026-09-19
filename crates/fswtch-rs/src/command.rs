use std::ffi::{CStr, CString, c_char, c_void};

use crate::{GENERR, Result, SwitchError};

/// Wraps one FFI call in its `unsafe` block — the `// SAFETY:` justification lives at the call
/// site (documenting the FreeSWITCH ABI preconditions there), so the macro body stays minimal.
/// Defined once here and shared by the modules that make raw `switch_*` calls.
macro_rules! call_ffi {
    ($call:expr) => {{
        // SAFETY: The caller documents the FreeSWITCH ABI preconditions at each call site.
        unsafe { $call }
    }};
}
pub(crate) use call_ffi;

unsafe extern "C" {
    fn free(ptr: *mut c_void);
    fn malloc(size: usize) -> *mut c_void;
}

/// Borrows a nullable FreeSWITCH C string as a Rust `&str` for the pointer's validity window.
///
/// No allocation. Use for values that borrow pool/channel/event storage (e.g. the pointer returned
/// by `switch_channel_get_variable_dup(.., SWITCH_FALSE, ..)` or `switch_event_get_header_idx`).
///
/// # Safety
///
/// When non-null, `ptr` must point to a valid null-terminated C string that remains valid for the
/// duration the returned `&str` is used.
// SAFETY: The caller must supply either null or a valid, live, null-terminated C string pointer.
pub unsafe fn borrowed_cstr_to_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Forwarded from `borrowed_cstr_to_str`'s caller.
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}

/// Copies a nullable FreeSWITCH C string into an owned Rust `String`.
pub fn borrowed_cstr_to_string(ptr: *const c_char) -> Option<String> {
    // SAFETY: `ptr` is only read here; the caller guarantees it is null or a valid C string.
    unsafe { borrowed_cstr_to_str(ptr) }.map(ToOwned::to_owned)
}

/// Frees a malloc'd C string previously returned by a FreeSWITCH `*_strdup` function
/// (e.g. `switch_channel_get_variable_strdup`).
///
/// # Safety
///
/// `ptr` must be null or a pointer obtained from a libc `malloc`-family allocator, and must not
/// have been freed already.
// SAFETY: The caller must provide null or a valid malloc'd pointer.
pub unsafe fn free_cstr(ptr: *mut c_char) {
    if !ptr.is_null() {
        // SAFETY: Guarded against null above; caller guarantees the pointer is malloc'd.
        unsafe { free(ptr.cast()) };
    }
}

/// Copies `text` into a freshly libc-`malloc`'d, NUL-terminated C string and returns the raw
/// pointer.
///
/// This is the allocation counterpart of [`free_cstr`]: the returned buffer lives on the C
/// runtime's heap and must be released with libc `free` (or handed to an API that does so — e.g.
/// FreeSWITCH's `switch_event_add_header_string_nodup`, which adopts the value and later frees it
/// with libc `free`). Do NOT substitute a leaked Rust `CString`: the Rust global allocator is not
/// necessarily the CRT allocator (mimalloc, or `HeapAlloc` vs the CRT heap on MSVC), so freeing
/// such a buffer with libc `free` is a cross-allocator free.
///
/// Returns `None` when `text` contains an interior NUL byte or the allocation fails.
pub fn malloc_cstr(text: &str) -> Option<*mut c_char> {
    let bytes = text.as_bytes();
    if bytes.contains(&0) {
        return None;
    }
    // SAFETY: `malloc` is safe to call with any size; the result is null-checked before use.
    let buf = unsafe { malloc(bytes.len() + 1) }.cast::<c_char>();
    if buf.is_null() {
        return None;
    }
    // SAFETY: `buf` is a live allocation of `bytes.len() + 1` bytes; `bytes` is a valid readable
    // source of `bytes.len()` bytes; the two regions do not overlap. The trailing NUL is written
    // explicitly.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), bytes.len());
        *buf.add(bytes.len()) = 0;
    }
    Some(buf)
}

/// Takes a malloc'd C string (as returned by a FreeSWITCH `*_strdup`-family function), copies it
/// into an owned [`String`], and frees the original. Returns `None` when `ptr` is null.
///
/// This composes [`borrowed_cstr_to_str`] + `to_owned` + [`free_cstr`] so the four-step "call a
/// `*_strdup` FFI, null-check, copy out, free" pattern does not need to be repeated at each call
/// site.
///
/// # Safety
///
/// `ptr` must be null or a pointer obtained from a libc `malloc`-family allocator that has not
/// been freed, and must remain valid for the duration of this call.
// SAFETY: The caller must provide null or a valid malloc'd pointer.
pub unsafe fn strdup_to_string(ptr: *mut c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: `ptr` is non-null and a valid C string per the caller's contract.
    let text = unsafe { borrowed_cstr_to_str(ptr) }.map(ToOwned::to_owned);
    // SAFETY: `ptr` was malloc'd by the caller and is now copied out.
    unsafe { free_cstr(ptr) };
    text
}

/// Converts a nullable FreeSWITCH command pointer into a trimmed Rust string.
///
/// # Safety
///
/// When non-null, `cmd` must point to a valid null-terminated C string for the duration of this
/// call.
// SAFETY: The caller must supply either null or a valid, live, null-terminated C string pointer.
pub unsafe fn command_text(cmd: *const c_char) -> Option<String> {
    if cmd.is_null() {
        return None;
    }

    // SAFETY: Forwarded from `command_text`'s caller.
    unsafe { CStr::from_ptr(cmd) }
        .to_str()
        .ok()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(ToOwned::to_owned)
}

pub fn cstring(text: impl AsRef<str>) -> Result<CString> {
    CString::new(text.as_ref()).map_err(|_| SwitchError(GENERR))
}

pub trait StaticCStr {
    fn into_static_cstr(self) -> Result<&'static CStr>;
}

impl StaticCStr for &'static CStr {
    fn into_static_cstr(self) -> Result<&'static CStr> {
        Ok(self)
    }
}

impl StaticCStr for &'static str {
    fn into_static_cstr(self) -> Result<&'static CStr> {
        let text = cstring(self)?;
        Ok(Box::leak(text.into_boxed_c_str()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cstring_round_trip() {
        let c = cstring("hello").unwrap();
        assert_eq!(c.to_str().unwrap(), "hello");
    }

    #[test]
    fn cstring_rejects_interior_nul() {
        assert!(cstring("a\0b").is_err());
    }

    #[test]
    fn borrowed_cstr_handles_null_and_value() {
        assert!(borrowed_cstr_to_string(std::ptr::null()).is_none());
        let c = cstring("world").unwrap();
        assert_eq!(
            borrowed_cstr_to_string(c.as_ptr()),
            Some("world".to_owned())
        );
    }

    #[test]
    fn static_cstr_from_static_str() {
        let s: &'static str = "literal";
        let c: &'static CStr = s.into_static_cstr().unwrap();
        assert_eq!(c.to_str().unwrap(), "literal");
    }
}
