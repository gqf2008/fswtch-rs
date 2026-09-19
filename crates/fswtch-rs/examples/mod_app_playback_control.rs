fswtch_rs::module_exports! {
    module = mod_app_playback_control,
    load = switch_module_load,
}

const PLAYBACK_APP: fswtch_rs::ApplicationInfo = fswtch_rs::ApplicationInfo::new(
    "fswtch_playback_control",
    "Answers a channel and plays the supplied file path",
    "Rust playback control example",
    "fswtch_playback_control <path-or-tone-stream>",
);

fswtch_rs::app_callback! {
    fn playback_control_app(session, data) {
        fswtch_rs::log_info("mod_app_playback_control", "dialplan application invoked");
        let Some(session) = session else {
            fswtch_rs::log_info("mod_app_playback_control", "missing session");
            return;
        };

        let Some(file) = data else {
            fswtch_rs::log_info(
                "mod_app_playback_control",
                "no playback target supplied; sleeping",
            );
            let _ = session.sleep_ms(250);
            return;
        };

        let _ = session.answer();
        let _ = session.play_file(file);
        fswtch_rs::log_info("mod_app_playback_control", "playback call returned");
    }
}

fswtch_rs::api_callback! {
    fn info_api(_cmd, _session, stream) {
        fswtch_rs::log_info(
            "mod_app_playback_control",
            "fswtch_playback_control_info invoked",
        );
        let Some(stream) = stream else {
            return fswtch_rs::FALSE;
        };
        stream.write("application fswtch_playback_control registered; use from dialplan with a file path\n")
    }
}

fswtch_rs::module_load! {
    fn switch_module_load(module) for "mod_app_playback_control" {
        fswtch_rs::log_info("mod_app_playback_control", "loading module");
        module
            .application(PLAYBACK_APP, playback_control_app)
            .and_then(|module| {
                module.api(
                    "fswtch_playback_control_info",
                    "describes the Rust playback control application",
                    "fswtch_playback_control_info",
                    info_api,
                )
            })
    }
}
