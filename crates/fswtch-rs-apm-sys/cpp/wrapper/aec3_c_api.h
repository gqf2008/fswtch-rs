#ifndef FSWTCH_AEC3_C_API_H
#define FSWTCH_AEC3_C_API_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes returned by the processing functions. 0 == success. */
#define FSWTCH_AEC3_OK           0
#define FSWTCH_AEC3_E_NULL_ARG   1
#define FSWTCH_AEC3_E_CHANNELS   2
#define FSWTCH_AEC3_E_EXCEPTION (-1)
/* External-delay-estimator mode only: analyze_render/process_capture were not called in
 * strict one-render-per-capture pairs (see the function docs). */
#define FSWTCH_AEC3_E_ORDER      3
/* External-delay-estimator mode only: process_capture was called before
 * fswtch_aec3_set_audio_buffer_delay(). */
#define FSWTCH_AEC3_E_NO_DELAY   4

/* Opaque handle to a WebRTC EchoCanceller3 instance and its reusable buffers. */
typedef struct fswtch_apm fswtch_aec3_t;

/* Phase 0 smoke: returns the version of the AEC3 C ABI this wrapper exposes. */
int32_t fswtch_aec3_api_version(void);

/* Phase 1 smoke: runs one forward Ooura 128-point FFT over a zero buffer. */
int32_t fswtch_aec3_ooura_smoke(void);

/*
 * AEC3 tuning config — a C mirror of the key fields of WebRTC's
 * EchoCanceller3Config. fswtch_aec3_default_config() returns the WebRTC
 * defaults; to tune, call it, copy the result, and override fields. Pass NULL
 * to fswtch_aec3_create to use the defaults unchanged.
 *
 * Filter length is in 64-sample blocks (~4 ms at 16 kHz); it must cover the echo
 * tail. WebRTC default is 13 blocks (~52 ms). Increase for large rooms / long
 * acoustic paths. AEC3 clamps refined_initial/coarse_initial <= refined/coarse.
 */
typedef struct {
    size_t filter_refined_length_blocks;  /* default 13 */
    size_t filter_coarse_length_blocks;   /* default 13 */
    size_t delay_headroom_samples;         /* default 32 */
    float  ep_strength_default_len;        /* default 0.83 — echo-path length prior */
    float  erle_min;                       /* default 1.0  — ERLE estimate floor */
    float  erle_max_l;                      /* default 4.0  — ERLE cap, low bands */
    float  erle_max_h;                      /* default 1.5  — ERLE cap, high bands */
} fswtch_aec3_config_t;

/*
 * AEC3 v2 tuning config: the v1 fields plus the WebRTC `EchoCanceller3Config::Delay`
 * estimator knobs. This is a new struct and new entry points, so v1 consumers keep the
 * original layout; `fswtch_aec3_create` continues to accept the same struct but now
 * rejects non-finite or out-of-range tuning values (behavior is otherwise unchanged).
 *
 * `struct_size` must be at least sizeof(fswtch_aec3_config_v2_t) and `abi_version` must
 * be FSWTCH_AEC3_CONFIG_V2_ABI_VERSION. Start from fswtch_aec3_default_config_v2() and
 * override only the fields you need.
 *
 * Delay estimator units follow WebRTC exactly:
 *   default_delay                  blocks (one block is 4 ms at 16 kHz); at most
 *                                  24 blocks per matched filter + 33
 *   down_sampling_factor           4 or 8 (WebRTC supports no other values)
 *   num_filters                    matched-filter bank width (the search window)
 *   hysteresis_limit_blocks        blocks
 *   fixed_capture_delay_samples    samples
 *   estimate_smoothing             [0, 1]
 *   candidate_detection_threshold  [0, 1]
 *   selection_threshold_initial/converged  block counts, each in [1, 250],
 *                                   initial <= converged
 *
 * The delay-related fields are range-checked: fswtch_aec3_create_v2() returns
 * NULL for configurations WebRTC's delay estimator cannot run safely (for
 * example a default_delay or delay_headroom_samples beyond the render-delay
 * buffer capacity, which would index that buffer out of bounds, or selection
 * thresholds outside [1, 250]). fswtch_aec3_set_audio_buffer_delay() clamps its
 * value to the same capacity at runtime.
 *
 * `delay_use_external_delay_estimator` makes AEC3 skip its internal estimator and rely on
 * fswtch_aec3_set_audio_buffer_delay(); with the default false the internal estimator runs.
 * In external mode, echo removal does not run at all until
 * fswtch_aec3_set_audio_buffer_delay() has been called.
 */
#define FSWTCH_AEC3_CONFIG_V2_ABI_VERSION 2u

typedef struct {
    uint32_t struct_size;
    uint32_t abi_version;

    /* v1 fields, same meaning and order as fswtch_aec3_config_t. */
    size_t filter_refined_length_blocks;
    size_t filter_coarse_length_blocks;
    size_t delay_headroom_samples;
    float  ep_strength_default_len;
    float  erle_min;
    float  erle_max_l;
    float  erle_max_h;

    /* WebRTC EchoCanceller3Config::Delay. */
    uint32_t delay_default_delay;
    uint32_t delay_down_sampling_factor;
    uint32_t delay_num_filters;
    uint32_t delay_hysteresis_limit_blocks;
    uint32_t delay_fixed_capture_delay_samples;
    float    delay_estimate_smoothing;
    float    delay_estimate_smoothing_delay_found;
    float    delay_candidate_detection_threshold;
    int32_t  delay_selection_threshold_initial;
    int32_t  delay_selection_threshold_converged;
    int32_t  delay_use_external_delay_estimator;
} fswtch_aec3_config_v2_t;

/* Returns FSWTCH_AEC3_CONFIG_V2_ABI_VERSION (currently 2). */
int32_t fswtch_aec3_config_v2_abi_version(void);

/* Returns a pointer to a static v2 config initialized with the WebRTC AEC3 defaults. */
const fswtch_aec3_config_v2_t* fswtch_aec3_default_config_v2(void);

/*
 * Creates an EchoCanceller3 from a v2 config. `config` must be non-NULL and carry a valid
 * struct_size/abi_version; use fswtch_aec3_default_config_v2() for defaults. Rate and
 * channel rules are identical to fswtch_aec3_create(). Returns NULL on bad args, an
 * out-of-range configuration, or allocation/construction failure.
 */
fswtch_aec3_t* fswtch_aec3_create_v2(const fswtch_aec3_config_v2_t* config,
                                     int32_t sample_rate_hz,
                                     size_t num_render_channels,
                                     size_t num_capture_channels);

/* Returns a pointer to a static config initialized with the WebRTC AEC3 defaults. */
const fswtch_aec3_config_t* fswtch_aec3_default_config(void);

/*
 * Creates an EchoCanceller3. `config` may be NULL (= WebRTC defaults). The
 * neural residual echo estimator is disabled (neural=nullptr -> traditional
 * residual-echo-estimator path).
 *
 * `sample_rate_hz` must be one of WebRTC's full-band rates: 16000, 32000 or
 * 48000 (16 kHz recommended). 32 kHz drives the 2-band QMF path and is fully
 * supported by this C ABI; the higher-level Rust wrapper currently exposes only
 * 16/48 kHz. Any other rate, including 8 kHz (NumBandsForRate(8000)=0), is
 * rejected with NULL. Returns NULL on allocation failure, bad args, or invalid tuning
 * values.
 */
fswtch_aec3_t* fswtch_aec3_create(const fswtch_aec3_config_t* config,
                                  int32_t sample_rate_hz,
                                  size_t num_render_channels,
                                  size_t num_capture_channels);

/* Releases the handle. (Destroy + recreate is the only "reset"; EchoControl has no Reset().) */
void fswtch_aec3_destroy(fswtch_aec3_t* aec);

/*
 * Feeds one 10 ms far-end (loudspeaker) render frame to the canceller.
 * `render` is interleaved int16_t of exactly (sample_rate_hz/100 * num_channels)
 * samples. `num_channels` must equal the render channel count passed to create().
 * AnalyzeRender is the only method documented as concurrency-safe with the capture
 * side; all capture-side calls must be serialized by the caller.
 *
 * In external-delay-estimator mode the calls must alternate strictly: exactly one
 * analyze_render between process_capture calls (a second render without a capture
 * returns FSWTCH_AEC3_E_ORDER). WebRTC adds the render/capture call-count difference
 * to the external delay without clamping it, so an asymmetric cadence would corrupt
 * the render-buffer indices; the wrapper enforces the pairing.
 */
int32_t fswtch_aec3_analyze_render(fswtch_aec3_t* aec,
                                   const int16_t* render,
                                   size_t num_channels);

/*
 * Processes one 10 ms near-end (microphone) capture frame in place: analyzes
 * saturation then removes echo, writing the cleaned samples back into `capture`.
 * `capture` is interleaved int16_t of (sample_rate_hz/100 * num_channels) samples.
 * `level_change` is non-zero if the capture gain is known to have changed since
 * the last frame (toggles AEC3's filter divergence protection).
 *
 * In external-delay-estimator mode, returns FSWTCH_AEC3_E_NO_DELAY until
 * fswtch_aec3_set_audio_buffer_delay() has been called, and FSWTCH_AEC3_E_ORDER if
 * the matching analyze_render call has not been made.
 */
int32_t fswtch_aec3_process_capture(fswtch_aec3_t* aec,
                                    int16_t* capture,
                                    size_t num_channels,
                                    int32_t level_change);

/*
 * Sets an external estimate of the render->capture audio buffer delay, in ms.
 *
 * This is a hint to AEC3's delay estimator (or the sole delay input when
 * delay_use_external_delay_estimator is set in fswtch_aec3_config_v2_t). It does not
 * configure the estimator's search window; tune delay_num_filters /
 * delay_default_delay for long paths. The value is clamped to the render-delay buffer's
 * representable range (`24 * num_filters + 33` blocks after subtracting the configured
 * headroom); negative values clamp to the lower bound.
 */
void fswtch_aec3_set_audio_buffer_delay(fswtch_aec3_t* aec, int32_t delay_ms);

/* Returns 1 if the canceller is actively processing, 0 otherwise. */
int32_t fswtch_aec3_active_processing(const fswtch_aec3_t* aec);

/* Writes current metrics; any out-pointer may be NULL to skip that field. */
void fswtch_aec3_get_metrics(const fswtch_aec3_t* aec,
                             double* echo_return_loss,
                             double* echo_return_loss_enhancement,
                             int32_t* delay_ms);

#ifdef __cplusplus
}
#endif

#endif /* FSWTCH_AEC3_C_API_H */
