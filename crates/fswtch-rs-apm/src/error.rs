//! Shared error type and C-ABI status mapping for the APM stage wrappers.
//!
//! Defined outside the AEC3 module so NS / HPF / AGC2 can be built with the
//! `aec3` feature disabled.

/// Errors returned by [`EchoCanceller3`] processing.
///
/// `#[non_exhaustive]`: new C-ABI status codes can add variants without a breaking change.
#[non_exhaustive]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Aec3Error {
    /// A pointer argument was NULL, the sample rate/channel count was unsupported, or a
    /// frame slice was too short.
    InvalidArg,
    /// The channel count didn't match the value passed at [`EchoCanceller3::new`].
    ChannelMismatch,
    /// The frame length isn't exactly `rate/100 * num_channels` samples.
    InvalidFrameLength,
    /// A C++ exception was caught inside the FFI boundary.
    Exception,
    /// Handle allocation / construction failed, including an out-of-range configuration.
    CreateFailed,
    /// The config selected the external delay estimator, but [`EchoCanceller3::set_delay`]
    /// has not been called yet. WebRTC skips echo removal entirely in that state.
    ExternalDelayNotSet,
    /// External-delay-estimator mode requires strict pairing: exactly one
    /// [`EchoCanceller3::analyze_render`] between
    /// [`EchoCanceller3::process_capture`] calls.
    FrameOrder,
    /// An unrecognized non-zero status code returned by the C ABI.
    Unknown(i32),
}

impl std::fmt::Display for Aec3Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidArg => write!(f, "invalid argument (null/short/unsupported)"),
            Self::ChannelMismatch => write!(f, "channel count does not match creation"),
            Self::InvalidFrameLength => write!(f, "frame length is not rate/100 * num_channels"),
            Self::Exception => write!(f, "C++ exception inside the FFI boundary"),
            Self::CreateFailed => {
                write!(f, "EchoCanceller3 creation failed (allocation or config)")
            }
            Self::ExternalDelayNotSet => {
                write!(
                    f,
                    "external delay estimator selected but set_delay not called"
                )
            }
            Self::FrameOrder => {
                write!(
                    f,
                    "external delay estimator requires one analyze_render per process_capture"
                )
            }
            Self::Unknown(code) => write!(f, "unknown AEC3 status code {code}"),
        }
    }
}

impl std::error::Error for Aec3Error {}

pub type Result<T> = std::result::Result<T, Aec3Error>;

/// Maps a non-zero C ABI status to an [`Aec3Error`]; `0` -> `Ok`.
#[cfg(any(feature = "aec3", feature = "ns", feature = "agc2", feature = "hpf"))]
pub(crate) fn check(status: i32) -> Result<()> {
    match status {
        0 => Ok(()),
        1 => Err(Aec3Error::InvalidArg),
        2 => Err(Aec3Error::ChannelMismatch),
        3 => Err(Aec3Error::FrameOrder),
        4 => Err(Aec3Error::ExternalDelayNotSet),
        -1 => Err(Aec3Error::Exception),
        other => Err(Aec3Error::Unknown(other)),
    }
}
