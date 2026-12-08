cmake_minimum_required(VERSION 3.16)
project(fswtch_apm LANGUAGES CXX C)

# Per-module build switches. build.rs maps the Cargo features to these; a direct
# CMake build keeps the historical all-on behavior.
option(FSWTCH_APM_ENABLE_AEC3 "Build the AEC3 module and C ABI" ON)
option(FSWTCH_APM_ENABLE_NS "Build the noise-suppressor module and C ABI" ON)
option(FSWTCH_APM_ENABLE_AGC2 "Build the full AGC2 module and C ABIs" ON)
option(FSWTCH_APM_ENABLE_HPF "Build the standalone high-pass-filter C ABI" ON)

# C++20: the vendored WebRTC AEC3 code uses std::span / <numbers> (C++20).
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Match the final Rust link's macOS deployment target so cmake objects don't target a newer
# macOS than the Rust binary (silences "object built for newer macOS" link warnings).
if(APPLE)
  set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0")
endif()

# ---------------------------------------------------------------------------
# SIMD build policy:
#  * rtc_base/system/arch.h defines WEBRTC_ARCH_X86_FAMILY on x86/x64 and
#    WEBRTC_ARCH_ARM_FAMILY on aarch64. The AEC3 runtime dispatch in the base
#    TUs (`switch (Aec3Optimization)` under `#if defined(WEBRTC_ARCH_X86_FAMILY)`)
#    and SincResampler's Convolve dispatch (same macro) reference the *_avx2.cc /
#    *_sse.cc / ooura *_SSE2 / cpu_info::Supports symbols, so on x86 those TUs
#    are compiled (x86-only block below). On aarch64 that dispatch is compiled
#    out (WEBRTC_HAS_NEON is not defined) and only the portable scalar C++ paths
#    remain: the resampler uses Convolve_C, AEC3 its scalar kernels.
#  * WEBRTC_HAS_NEON / MIPS_FPU_LE are never defined: the NEON/mips kernels are
#    not vendored, so ARM and other targets stay on the scalar C paths.
#  * WEBRTC_APM_DEBUG_DUMP=0 disables ApmDataDumper's WavWriter/raw-file dump
#    path, so common_audio/wav_file.h is never needed.
#  * The neural residual echo estimator implementation is excluded entirely
#    (not vendored); the abstract header api/audio/neural_residual_echo_estimator.h
#    is. The C wrapper (Phase 3) passes nullptr, selecting the traditional path.
# ---------------------------------------------------------------------------

# All vendored AEC3 DSP translation units (57 non-test .cc). Globbed; any
# *_unittest.cc / *_avx2.cc / *_neon.cc are filtered out defensively.
file(GLOB AEC3_SRCS CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/modules/audio_processing/aec3/*.cc
)
list(FILTER AEC3_SRCS EXCLUDE REGEX "_unittest\\.cc$")
list(FILTER AEC3_SRCS EXCLUDE REGEX "_avx2\\.cc$")
list(FILTER AEC3_SRCS EXCLUDE REGEX "_neon\\.cc$")
# Exclude macOS AppleDouble resource-fork files (._*) — they match *.cc but are binary.
list(FILTER AEC3_SRCS EXCLUDE REGEX "/\\._")

# Vendored noise-suppressor translation units (spectral NS, no neural).
file(GLOB NS_SRCS CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/modules/audio_processing/ns/*.cc
)
list(FILTER NS_SRCS EXCLUDE REGEX "_unittest\\.cc$")
list(FILTER NS_SRCS EXCLUDE REGEX "/\\._")

# Real APM helper translation units (kept verbatim) + the Ooura 128-FFT and the
# newly-vendored ChannelBuffer container, plus the C wrappers.
#
# The signal_processing QMF (2-band analysis/synthesis) and the resampler are
# now the real upstream implementations, not shims. `splitting_filter.c` is
# compiled as C++ (LANGUAGE CXX below) because the local rtc_base/checks.h shim
# is C++-only; the file itself is valid C++.
#
# AGC2 is the full upstream GainController2 (adaptive digital, input volume
# controller, RNN VAD); see AGC2_SRCS below.
# Foundation shared by every module. `AudioBuffer` pulls in the QMF / three-band
# filter bank / resampler, and the resampler pulls in the aligned allocator, so
# these stay even when a module is disabled; the module-specific TUs (and their
# C ABIs) are added conditionally below.
set(APM_COMMON_SRCS
    common_audio/third_party/ooura/fft_size_128/ooura_fft.cc
    common_audio/third_party/ooura/fft_size_256/fft4g.cc
    common_audio/channel_buffer.cc
    common_audio/audio_util.cc
    common_audio/signal_processing/splitting_filter.c
    common_audio/signal_processing/spl_inl.c
    modules/audio_processing/audio_buffer.cc
    modules/audio_processing/splitting_filter.cc
    modules/audio_processing/three_band_filter_bank.cc
    modules/audio_processing/logging/apm_data_dumper.cc
    rtc_base/memory/aligned_malloc.cc
)
# AEC3 uses the internal HighPassFilter (for the optional echo-reference HPF);
# the standalone HPF module uses the same class. Keep these only when one of
# them is enabled.
if(FSWTCH_APM_ENABLE_AEC3 OR FSWTCH_APM_ENABLE_HPF)
  list(APPEND APM_COMMON_SRCS
      modules/audio_processing/high_pass_filter.cc
      modules/audio_processing/utility/cascaded_biquad_filter.cc)
endif()


# ---------------------------------------------------------------------------
# Full AGC2: GainController2 with adaptive digital gain, input volume control,
# saturation protector, clipping predictor, speech level estimator, the full
# RNN VAD (rnn_vad/), PFFFT, the rnnoise weights and the real resampler that
# vad_wrapper needs. Only the non-test / non-tool translation units are vendored.
# ---------------------------------------------------------------------------
file(GLOB AGC2_SRCS CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/modules/audio_processing/agc2/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/modules/audio_processing/agc2/rnn_vad/*.cc
)
# vector_math_avx2.cc is added only for x86 below (with AVX2 flags).
list(FILTER AGC2_SRCS EXCLUDE REGEX "_unittest\.cc$")
list(FILTER AGC2_SRCS EXCLUDE REGEX "_avx2\.cc$")
list(FILTER AGC2_SRCS EXCLUDE REGEX "_neon\.cc$")
list(FILTER AGC2_SRCS EXCLUDE REGEX "test_utils\.cc$")
list(FILTER AGC2_SRCS EXCLUDE REGEX "rnn_vad_tool\.cc$")
list(FILTER AGC2_SRCS EXCLUDE REGEX "agc2_testing_common\.cc$")
list(FILTER AGC2_SRCS EXCLUDE REGEX "compute_interpolated_gain_curve\.cc$")
list(FILTER AGC2_SRCS EXCLUDE REGEX "limiter_db_gain_curve\.cc$")
list(FILTER AGC2_SRCS EXCLUDE REGEX "vector_float_frame\.cc$")
# Exclude macOS AppleDouble resource-fork files (._*) — they match *.cc but are binary.
list(FILTER AGC2_SRCS EXCLUDE REGEX "/\\._")
list(APPEND AGC2_SRCS
    modules/audio_processing/gain_controller2.cc
    modules/audio_processing/utility/pffft_wrapper.cc
    third_party/pffft/src/pffft.c
    third_party/rnnoise/src/rnn_vad_weights.cc
)

# Real push/sinc resampler (used by vad_wrapper and AudioBuffer). The SSE/AVX2
# kernels are added only for x86 below.
file(GLOB RESAMPLER_SRCS CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/common_audio/resampler/*.cc
)
list(FILTER RESAMPLER_SRCS EXCLUDE REGEX "_unittest\.cc$")
list(FILTER RESAMPLER_SRCS EXCLUDE REGEX "_sse\.cc$")
list(FILTER RESAMPLER_SRCS EXCLUDE REGEX "_avx2\.cc$")
list(FILTER RESAMPLER_SRCS EXCLUDE REGEX "_neon\.cc$")
list(FILTER RESAMPLER_SRCS EXCLUDE REGEX "sinusoidal_linear_chirp_source\.cc$")
list(FILTER RESAMPLER_SRCS EXCLUDE REGEX "/\\._")

set(APM_MODULE_SRCS)
if(FSWTCH_APM_ENABLE_AEC3)
  list(APPEND APM_MODULE_SRCS
      ${AEC3_SRCS}
      wrapper/aec3_c_api.cc
      api/audio/echo_canceller3_config.cc)
endif()
if(FSWTCH_APM_ENABLE_NS)
  list(APPEND APM_MODULE_SRCS
      ${NS_SRCS}
      wrapper/ns_c_api.cc)
endif()
if(FSWTCH_APM_ENABLE_AGC2)
  list(APPEND APM_MODULE_SRCS
      ${AGC2_SRCS}
      wrapper/agc2_c_api.cc
      wrapper/agc2_full_c_api.cc)
endif()
if(FSWTCH_APM_ENABLE_HPF)
  list(APPEND APM_MODULE_SRCS wrapper/hpf_c_api.cc)
endif()

add_library(fswtch_apm STATIC ${APM_COMMON_SRCS} ${APM_MODULE_SRCS} ${RESAMPLER_SRCS})

# `splitting_filter.c` is upstream C, but it includes rtc_base/checks.h, whose
# local shim is C++-only (namespaces/classes). Compile it as C++ — the source is
# valid C++ and the QMF entry points are declared extern "C" by
# signal_processing_library.h, so the symbols keep C linkage for the C++ caller
# (modules/audio_processing/splitting_filter.cc).
set_source_files_properties(common_audio/signal_processing/splitting_filter.c
    PROPERTIES LANGUAGE CXX)

# Include search order: real vendored tree first, shim tree as fallback. Real
# AEC3/ooura/resampler/signal_processing/helper/audio_processing headers win;
# the shim tree provides the utility layer (rtc_base/absl/system_wrappers) and
# the remaining minimal roots (api/environment/environment.h,
# api/rtp_packet_infos.h, api/task_queue/task_queue_base.h).
target_include_directories(fswtch_apm PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/shims
)

# windows.h defines min/max macros that would break std::min/std::max in the
# resampler/AGC2 code; align with WebRTC's NOMINMAX policy.
if(WIN32)
  target_compile_definitions(fswtch_apm PRIVATE NOMINMAX)
endif()

# Scalar / no-debug-dump / no-neural defines.
target_compile_definitions(fswtch_apm PRIVATE
    WEBRTC_APM_DEBUG_DUMP=0
)
# Release builds get NDEBUG (disables RTC_DCHECK).
target_compile_definitions(fswtch_apm PRIVATE $<$<CONFIG:Release>:NDEBUG>)

# PFFFT SIMD selection: pffft.c auto-detects SSE (x86/x64) and NEON (ARM64) from
# compiler macros, so no explicit PFFFT_SIMD_* define is needed on those targets
# (including MSVC x64 via _M_X64 and MSVC ARM64 via _M_ARM64). MSVC rejects the
# `#warning` that pffft.c emits on an unrecognised target, so force the scalar
# path on any other MSVC architecture (e.g. 32-bit ARM). Non-MSVC targets keep
# the automatic selection (an unrecognised compiler only warns, and the scalar
# fallback takes over).
if(MSVC AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES
   "x86_64|AMD64|amd64|i[3-6]86|x86|X86|arm64|ARM64|aarch64")
  target_compile_definitions(fswtch_apm PRIVATE PFFFT_SIMD_DISABLE)
endif()

# ---------------------------------------------------------------------------
# x86 SIMD kernels + CPU feature detection (x86/x64 only).
#
# The base AEC3 TUs dispatch to these symbols at runtime under
# WEBRTC_ARCH_X86_FAMILY, so they must be compiled and linked on every x86
# target. Gate to x86 so ARM (e.g. Apple Silicon) builds are untouched — there
# the dispatch is compiled out and none of these files are referenced.
#
# The *_avx2.cc files contain unconditional AVX2/FMA intrinsics: they must be
# compiled with AVX2 enabled, but are only *executed* when cpu_info::Supports(
# kAVX2) is true at runtime, so they are safe to ship on any x86 CPU.
# ---------------------------------------------------------------------------
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i[3-6]86|x86|X86")
  # cpu_info::Supports: runtime AVX2/SSE2 detection used by aec3_common.cc's
  # DetectOptimization() and by OouraFft's use_sse2_. WEBRTC_ENABLE_AVX2 turns on
  # the kAVX2 detection branch; the OS macro selects DetectNumberOfCores' impl.
  target_sources(fswtch_apm PRIVATE rtc_base/cpu_info.cc)
  set_source_files_properties(rtc_base/cpu_info.cc PROPERTIES
      COMPILE_DEFINITIONS "WEBRTC_ENABLE_AVX2")
  if(WIN32)
    set_property(SOURCE rtc_base/cpu_info.cc APPEND PROPERTY COMPILE_DEFINITIONS WEBRTC_WIN)
  elseif(APPLE)
    set_property(SOURCE rtc_base/cpu_info.cc APPEND PROPERTY COMPILE_DEFINITIONS WEBRTC_MAC)
  else()
    set_property(SOURCE rtc_base/cpu_info.cc APPEND PROPERTY COMPILE_DEFINITIONS WEBRTC_LINUX)
  endif()

  # Ooura 128-FFT SSE2 kernels. SSE2 is baseline on x86-64, so no extra arch flag.
  # The real sinc resampler SSE kernel is likewise baseline-SSE on x86-64.
  target_sources(fswtch_apm PRIVATE
      common_audio/third_party/ooura/fft_size_128/ooura_fft_sse2.cc
      common_audio/resampler/sinc_resampler_sse.cc)

  # Resampler AVX2 kernel (common: AudioBuffer / AGC2 VAD).
  set(APM_AVX2_SRCS
      common_audio/resampler/sinc_resampler_avx2.cc)
  if(FSWTCH_APM_ENABLE_AEC3)
    list(APPEND APM_AVX2_SRCS
        modules/audio_processing/aec3/vector_math_avx2.cc
        modules/audio_processing/aec3/fft_data_avx2.cc
        modules/audio_processing/aec3/matched_filter_avx2.cc
        modules/audio_processing/aec3/adaptive_fir_filter_avx2.cc
        modules/audio_processing/aec3/adaptive_fir_filter_erl_avx2.cc)
  endif()
  if(FSWTCH_APM_ENABLE_AGC2)
    list(APPEND APM_AVX2_SRCS
        modules/audio_processing/agc2/rnn_vad/vector_math_avx2.cc)
  endif()
  target_sources(fswtch_apm PRIVATE ${APM_AVX2_SRCS})
  if(MSVC)
    # /arch:AVX2 also enables the FMA intrinsics these files use.
    set_source_files_properties(${APM_AVX2_SRCS} PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(${APM_AVX2_SRCS} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()

# The `cmake` crate runs `cmake --build . --target install` with
# CMAKE_INSTALL_PREFIX set to a path it returns as the link-search dir. Install
# the archive to that prefix root so the static lib lands at
# `<dst>/libfswtch_apm.a` and `cargo:rustc-link-search=native=<dst>` finds it.
install(TARGETS fswtch_apm ARCHIVE DESTINATION .)
