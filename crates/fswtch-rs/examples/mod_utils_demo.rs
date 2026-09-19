//! `mod_utils_demo` — showcases the fswtch-rs string-utility free functions and the
//! core global helpers in a single API command.
//!
//! Subsystem: utils + core.
//!
//! Load the module (`load mod_utils_demo`) and from fs_cli run:
//!   `fswtch_utils_demo`
//!
//! The command exercises `fswtch_rs::escape_string`, `fswtch_rs::url_encode`,
//! `fswtch_rs::format_number`, `fswtch_rs::find_end_paren`, and the core helpers
//! `fswtch_rs::get_uuid` / `fswtch_rs::get_variable("hostname")`, writing every
//! result to the stream.

fswtch_rs::module_exports! {
    module = mod_utils_demo,
    load = switch_module_load,
}

fswtch_rs::api_callback! {
    fn utils_demo_api(_cmd, _session, stream) {
        fswtch_rs::log_info("mod_utils_demo", "fswtch_utils_demo invoked");
        let Some(stream) = stream else {
            return fswtch_rs::FALSE;
        };

        // String-utility free functions (each returns Result<String> / Option).
        let escaped = match fswtch_rs::escape_string("he said \"hi\" & bye") {
            Ok(value) => value,
            Err(error) => format!("<escape_string error: {error}>"),
        };
        let encoded = match fswtch_rs::url_encode("a b&c=d") {
            Ok(value) => value,
            Err(error) => format!("<url_encode error: {error}>"),
        };
        let formatted = match fswtch_rs::format_number(1001) {
            Ok(value) => value,
            Err(error) => format!("<format_number error: {error}>"),
        };
        // find_end_paren returns Option<usize> — the index of the matching '}'.
        let paren_idx = fswtch_rs::find_end_paren("{a}", '{', '}');

        // Core global helpers.
        let uuid = fswtch_rs::get_uuid().unwrap_or_else(|| "<none>".to_owned());
        let hostname = match fswtch_rs::get_variable("hostname") {
            Ok(Some(value)) => value,
            Ok(None) => "<unset>".to_owned(),
            Err(error) => format!("<get_variable error: {error}>"),
        };

        stream.write(&format!(
            "escape_string: {escaped}\n\
             url_encode:    {encoded}\n\
             format_number(1001): {formatted}\n\
             find_end_paren(\"{{a}}\", '{{', '}}'): {paren_idx:?}\n\
             get_uuid:     {uuid}\n\
             get_variable(hostname): {hostname}\n"
        ))
    }
}

fswtch_rs::module_load! {
    fn switch_module_load(module) for "mod_utils_demo" {
        fswtch_rs::log_info("mod_utils_demo", "loading module");
        module.api(
            "fswtch_utils_demo",
            "exercises the fswtch string-utility and core helper functions",
            "fswtch_utils_demo",
            utils_demo_api,
        )
    }
}
