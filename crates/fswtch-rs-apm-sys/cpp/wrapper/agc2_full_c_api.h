#ifndef FSWTCH_AGC2_FULL_C_API_H
#define FSWTCH_AGC2_FULL_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handle to a full WebRTC AGC2 (GainController2): input volume
 * controller, adaptive digital gain, saturation protector, clipping predictor,
 * speech level estimator, RNN VAD and fixed digital gain + limiter. */
typedef struct fswtch_agc2_full fswtch_agc2_full_t;

/* Return codes. */
enum {
  FSWTCH_AGC2_FULL_OK = 0,
  FSWTCH_AGC2_FULL_ERR_NULL = -1,        /* null handle or buffer            */
  FSWTCH_AGC2_FULL_ERR_RATE = -2,        /* sample rate not 16000/32000/48000 */
  FSWTCH_AGC2_FULL_ERR_FRAMES = -3,      /* frames != sample_rate_hz / 100    */
  FSWTCH_AGC2_FULL_ERR_CHANNELS = -4,    /* invalid channel count             */
  FSWTCH_AGC2_FULL_ERR_CONFIG = -5,      /* out-of-range tuning value         */
  FSWTCH_AGC2_FULL_ERR_EXCEPTION = -6    /* C++ exception                     */
};

/* Full AGC2 configuration. All "enable" fields are booleans (non-zero = true).
 * `fixed_digital_gain_db` must be in [0, 50). Tuning ranges are validated
 * unconditionally (the adaptive-digital bounds like upstream GainController2,
 * plus the input-volume-controller ranges), even when the matching `enable`
 * flag is off; start from fswtch_agc2_full_config_default() and override
 * individual fields. */
typedef struct fswtch_agc2_full_config {
  int32_t sample_rate_hz; /* 16000, 32000 or 48000                        */
  int32_t num_channels;   /* 1 or 2                                       */

  /* Input volume controller. */
  int32_t enable_input_volume_controller;
  int32_t min_input_volume;
  int32_t clipped_level_min;
  int32_t clipped_level_step;
  float clipped_ratio_threshold;
  int32_t clipped_wait_frames;
  int32_t enable_clipping_predictor;
  int32_t target_range_max_dbfs;
  int32_t target_range_min_dbfs;
  int32_t update_input_volume_wait_frames;
  float speech_probability_threshold;
  float speech_ratio_threshold;

  /* Adaptive digital gain. */
  int32_t enable_digital_adaptive;
  float headroom_db;
  float max_gain_db;
  float initial_gain_db;
  float max_gain_change_db_per_second;
  float max_output_noise_level_dbfs; /* in [-90, 0]                      */

  /* Fixed digital gain (limiter input gain), dB in [0, 50). */
  float fixed_digital_gain_db;
} fswtch_agc2_full_config_t;

/* Fills `config` with upstream default tuning for the given rate/channels.
 * Returns FSWTCH_AGC2_FULL_OK, or an error for a null pointer / bad rate or
 * channel count (only 1 or 2 channels are supported). */
int32_t fswtch_agc2_full_config_default(fswtch_agc2_full_config_t* config,
                                        int32_t sample_rate_hz,
                                        int32_t num_channels);

/* Creates the controller. Returns NULL on a null/invalid config, unsupported
 * rate, bad channel count, invalid tuning, or allocation failure. */
fswtch_agc2_full_t* fswtch_agc2_full_create(
    const fswtch_agc2_full_config_t* config);

/* Releases the handle. Safe on NULL. */
void fswtch_agc2_full_destroy(fswtch_agc2_full_t* handle);

/* Copies one interleaved 10 ms int16 frame into the internal AudioBuffer and
 * runs GainController2::Analyze. `interleaved` must hold
 * `frames * num_channels` samples. `frames` is the number of samples per
 * channel and must equal sample_rate_hz / 100. `applied_input_volume` is in [0, 255];
 * pass 0 when unknown — upstream treats 0 as "no applied volume", which
 * suspends input-volume updates (clipping prediction still runs and
 * fswtch_agc2_full_recommended_input_volume then reports 0 after the first
 * processed frame). Call this before
 * `fswtch_agc2_full_process` for the same frame to enable clipping prediction /
 * input-volume analysis. When the controller was created with the input-volume
 * controller disabled, this is a no-op (GainController2::Analyze only drives
 * that controller). */
int32_t fswtch_agc2_full_analyze(fswtch_agc2_full_t* handle,
                                 int32_t applied_input_volume,
                                 const int16_t* interleaved,
                                 size_t frames);

/* Copies `interleaved` (`frames * num_channels` samples) into the internal
 * AudioBuffer, runs GainController2::Process (adaptive digital + fixed gain +
 * limiter) and writes the result back in place. `input_volume_changed` != 0 signals that the
 * caller changed the input volume since the previous frame. */
int32_t fswtch_agc2_full_process(fswtch_agc2_full_t* handle,
                                 int32_t input_volume_changed,
                                 int16_t* interleaved,
                                 size_t frames);

/* Writes the recommended input volume to `out` and returns 1 when present, 0
 * when no recommendation is available, or a negative error code. */
int32_t fswtch_agc2_full_recommended_input_volume(fswtch_agc2_full_t* handle,
                                                  int32_t* out);

/* Sets the fixed digital gain (dB in [0, 50)). */
int32_t fswtch_agc2_full_set_fixed_gain_db(fswtch_agc2_full_t* handle,
                                           float gain_db);

/* Updates the input volume controller about whether the capture output is used. */
int32_t fswtch_agc2_full_set_capture_output_used(fswtch_agc2_full_t* handle,
                                                 int32_t capture_output_used);

#ifdef __cplusplus
}
#endif

#endif /* FSWTCH_AGC2_FULL_C_API_H */
