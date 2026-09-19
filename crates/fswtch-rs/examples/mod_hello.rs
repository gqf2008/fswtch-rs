fswtch_rs::module_exports! {
    module = mod_hello,
    load = switch_module_load,
}

fswtch_rs::api_callback! {
    fn hello_api(_cmd, _session, stream) {
        fswtch_rs::log_info("mod_hello", "fswtch_hello invoked");
        let Some(stream) = stream else {
            return fswtch_rs::FALSE;
        };
        stream.write("hello from Rust\n")
    }
}

fswtch_rs::module_load! {
    fn switch_module_load(module) for "mod_hello" {
        fswtch_rs::log_info("mod_hello", "loading module");
        module.api(
            "fswtch_hello",
            "prints a Rust greeting",
            "fswtch_hello",
            hello_api,
        )
    }
}
