/// Minimal endpoint skeleton: registers an endpoint interface whose `kill_channel` I/O routine
/// is wired through the safe `EndpointIoRoutines` trait (`EndpointIoBuilder::build::<T>()`), with
/// `outgoing_channel` demonstrating request/refuse ownership of a requested session and every
/// other routine left at its safe default. No `*-sys` types appear in module code.
struct SkeletonEndpoint;

impl fswtch_rs::EndpointIoRoutines for SkeletonEndpoint {
    const NAME: &'static str = "fswtch_endpoint_skeleton";

    fn outgoing_channel(
        _session: Option<&fswtch_rs::Session>,
        caller_profile: Option<fswtch_rs::CallerProfile>,
        endpoint: &fswtch_rs::EndpointInterfaceRef,
        flags: fswtch_rs::OriginateFlag,
    ) -> fswtch_rs::OutgoingResult {
        // A requested session is owned by this callback until it is either handed to
        // FreeSWITCH or destroyed. FreeSWITCH does not clean it up when we refuse.
        let Some(requested) =
            fswtch_rs::request_session(endpoint, fswtch_rs::CallDirection::OUTBOUND, flags)
        else {
            return fswtch_rs::OutgoingResult::refused();
        };

        // Configure through the wrapper's delegated methods: it exposes no bare
        // `Session`/`Channel` (both are `Copy` and could outlive the wrapper). A real
        // endpoint validates/configures here, then either accepts (consuming the
        // wrapper) or refuses (dropping also works). This skeleton always refuses;
        // flip `accept` to exercise the success arm.
        fswtch_rs::log_info(
            "mod_endpoint_skeleton",
            format!("requested session {:?}", requested.uuid()),
        );
        let accept = false;
        if accept {
            // Clone the originator's caller profile onto the new leg (the
            // trampoline also does this as a safety net; without a profile
            // FreeSWITCH's originate crashes when it flips the caller ID).
            if let Some(profile) = caller_profile.as_ref() {
                requested.set_caller_profile(profile);
            }
            // Mandatory: leave CS_NEW, answer, and let the bridge use this
            // endpoint's media. Without the CS_INIT transition FreeSWITCH abandons
            // the call with WRONG_CALL_STATE.
            requested.set_state(fswtch_rs::ChannelState::INIT);
            requested.set_audio_flag();
            if let Err(error) = requested.mark_answered() {
                fswtch_rs::log_error(
                    "mod_endpoint_skeleton",
                    format!("mark_answered failed: {error:?}"),
                );
                requested.destroy();
                return fswtch_rs::OutgoingResult::refused();
            }
            return fswtch_rs::OutgoingResult::success(requested);
        }
        requested.destroy();
        fswtch_rs::OutgoingResult::refused()
    }

    fn kill_channel(_session: &fswtch_rs::Session, _sig: i32) -> fswtch_rs::Status {
        fswtch_rs::log_info("mod_endpoint_skeleton", "kill_channel invoked");
        fswtch_rs::SUCCESS
    }

    fn state_change(_session: &fswtch_rs::Session) -> fswtch_rs::Status {
        fswtch_rs::log_info("mod_endpoint_skeleton", "state_change invoked");
        fswtch_rs::SUCCESS
    }
}

fswtch_rs::module_exports! {
    module = mod_endpoint_skeleton,
    load = switch_module_load,
}

fswtch_rs::api_callback! {
    fn info_api(_cmd, _session, stream) {
        fswtch_rs::log_info(
            "mod_endpoint_skeleton",
            "fswtch_endpoint_skeleton_info invoked",
        );
        let Some(stream) = stream else {
            return fswtch_rs::FALSE;
        };
        stream.write("endpoint fswtch_endpoint_skeleton registered with kill_channel + state_change routines\n")
    }
}

fswtch_rs::module_load! {
    fn switch_module_load(module) for "mod_endpoint_skeleton" {
        fswtch_rs::log_info("mod_endpoint_skeleton", "loading module");

        // Build the I/O routines table through the safe trait, then register the endpoint
        // interface. The table is allocated for the module's lifetime (intentionally leaked by
        // `EndpointIoBuilder::build`), so the pointer remains valid for the interface's lifetime.
        fswtch_rs::EndpointIoBuilder::build::<SkeletonEndpoint>()
            .and_then(|io| {
                module
                    .endpoint(
                        "fswtch_endpoint_skeleton",
                        io,
                        fswtch_rs::StateHandlerTable::new_null(),
                    )
                    .inspect(|_| {
                        fswtch_rs::log_info(
                            "mod_endpoint_skeleton",
                            "endpoint interface registered",
                        )
                    })
                    .and_then(|module| {
                        module.api(
                            "fswtch_endpoint_skeleton_info",
                            "describes the Rust endpoint skeleton",
                            "fswtch_endpoint_skeleton_info",
                            info_api,
                        )
                    })
            })
    }
}
