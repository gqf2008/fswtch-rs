#include "agc2_full_c_api.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "api/audio/audio_processing.h"
#include "api/environment/environment.h"
#include "modules/audio_processing/agc2/input_volume_controller.h"
#include "modules/audio_processing/audio_buffer.h"
#include "modules/audio_processing/gain_controller2.h"

namespace {

using Agc2Config = webrtc::AudioProcessing::Config::GainController2;
using InputVolumeConfig = webrtc::InputVolumeController::Config;

bool IsSupportedRate(int32_t sample_rate_hz) {
  return sample_rate_hz == 16000 || sample_rate_hz == 32000 ||
         sample_rate_hz == 48000;
}

// One GainController2 plus the AudioBuffer/StreamConfig it operates on.
//
// `field_trials_` must outlive `env_` (Environment stores a reference to it) and
// `gc2_` must be constructed after `env_`; member order encodes that.
struct Agc2FullHandle {
  webrtc::FieldTrialsView field_trials_;
  webrtc::Environment env_;
  webrtc::AudioBuffer buf_;
  webrtc::GainController2 gc2_;
  webrtc::StreamConfig cfg_;
  const int sample_rate_hz_;
  // GainController2::Analyze() only drives the input-volume controller, so the
  // wrapper can skip the frame copy when that controller is disabled.
  const bool input_volume_controller_enabled_;

  Agc2FullHandle(const fswtch_agc2_full_config_t& c,
                 const Agc2Config& config,
                 const InputVolumeConfig& input_volume_config)
      : field_trials_(),
        env_(field_trials_),
        buf_(static_cast<size_t>(c.sample_rate_hz),
             static_cast<size_t>(c.num_channels),
             static_cast<size_t>(c.sample_rate_hz),
             static_cast<size_t>(c.num_channels),
             static_cast<size_t>(c.sample_rate_hz),
             static_cast<size_t>(c.num_channels)),
        gc2_(env_,
             config,
             input_volume_config,
             c.sample_rate_hz,
             c.num_channels,
             /*use_internal_vad=*/true),
        cfg_(c.sample_rate_hz, static_cast<size_t>(c.num_channels)),
        sample_rate_hz_(c.sample_rate_hz),
        input_volume_controller_enabled_(
            c.enable_input_volume_controller != 0) {}
};

Agc2Config MakeAgc2Config(const fswtch_agc2_full_config_t& c) {
  Agc2Config config;
  // This wrapper constructs and drives GainController2 directly, so the
  // controller is always live. The master `enabled` bit is only consulted by
  // the (unbuilt) webrtc::AudioProcessing runtime; set it to reflect that.
  config.enabled = true;
  config.input_volume_controller.enabled =
      c.enable_input_volume_controller != 0;
  config.adaptive_digital.enabled = c.enable_digital_adaptive != 0;
  config.adaptive_digital.headroom_db = c.headroom_db;
  config.adaptive_digital.max_gain_db = c.max_gain_db;
  config.adaptive_digital.initial_gain_db = c.initial_gain_db;
  config.adaptive_digital.max_gain_change_db_per_second =
      c.max_gain_change_db_per_second;
  config.adaptive_digital.max_output_noise_level_dbfs =
      c.max_output_noise_level_dbfs;
  config.fixed_digital.gain_db = c.fixed_digital_gain_db;
  return config;
}

InputVolumeConfig MakeInputVolumeConfig(const fswtch_agc2_full_config_t& c) {
  InputVolumeConfig config;
  config.min_input_volume = c.min_input_volume;
  config.clipped_level_min = c.clipped_level_min;
  config.clipped_level_step = c.clipped_level_step;
  config.clipped_ratio_threshold = c.clipped_ratio_threshold;
  config.clipped_wait_frames = c.clipped_wait_frames;
  config.enable_clipping_predictor = c.enable_clipping_predictor != 0;
  config.target_range_max_dbfs = c.target_range_max_dbfs;
  config.target_range_min_dbfs = c.target_range_min_dbfs;
  config.update_input_volume_wait_frames = c.update_input_volume_wait_frames;
  config.speech_probability_threshold = c.speech_probability_threshold;
  config.speech_ratio_threshold = c.speech_ratio_threshold;
  return config;
}

// Rejects non-finite tuning before it can reach the DSP: a NaN gain would
// survive the relational range checks, propagate through the limiter, and make
// the final float -> int16 conversion undefined behaviour.
bool AllFinite(const fswtch_agc2_full_config_t& c) {
  return std::isfinite(c.clipped_ratio_threshold) &&
         std::isfinite(c.speech_probability_threshold) &&
         std::isfinite(c.speech_ratio_threshold) &&
         std::isfinite(c.headroom_db) && std::isfinite(c.max_gain_db) &&
         std::isfinite(c.initial_gain_db) &&
         std::isfinite(c.max_gain_change_db_per_second) &&
         std::isfinite(c.max_output_noise_level_dbfs) &&
         std::isfinite(c.fixed_digital_gain_db);
}

// Reuses upstream GainController2::Validate() for the fixed-gain and
// adaptive-digital bounds, then adds the checks upstream only enforces with
// RTC_DCHECK (compiled out in Release): the adaptive output-noise floor and the
// input-volume-controller ranges.
bool IsValidConfig(const fswtch_agc2_full_config_t& c) {
  if (!AllFinite(c)) return false;
  if (!webrtc::GainController2::Validate(MakeAgc2Config(c))) return false;
  if (c.max_output_noise_level_dbfs < -90.0f) {
    return false;
  }
  // GainApplier is seeded with DbToRatio(initial_gain_db). A huge finite value
  // overflows that ratio to +inf (and overflows samples around 680 dB), so
  // inf/NaN reaches the float -> int16 conversion as undefined behaviour.
  // Keep the initial gain far below that.
  constexpr float kMaxInitialGainDb = 300.0f;
  if (c.initial_gain_db > kMaxInitialGainDb) {
    return false;
  }
  if (c.min_input_volume < 0 || c.min_input_volume > 255 ||
      c.clipped_level_min < 0 || c.clipped_level_min > 255 ||
      c.clipped_level_step <= 0 || c.clipped_level_step > 255 ||
      c.clipped_ratio_threshold <= 0.0f ||
      c.clipped_ratio_threshold >= 1.0f || c.clipped_wait_frames <= 0) {
    return false;
  }
  if (c.speech_probability_threshold < 0.0f ||
      c.speech_probability_threshold > 1.0f ||
      c.speech_ratio_threshold < 0.0f || c.speech_ratio_threshold > 1.0f) {
    return false;
  }
  if (c.target_range_min_dbfs > 0 || c.target_range_max_dbfs > 0 ||
      c.target_range_max_dbfs < c.target_range_min_dbfs ||
      c.update_input_volume_wait_frames <= 0) {
    return false;
  }
  return true;
}

size_t ExpectedFrames(const Agc2FullHandle& h) {
  return static_cast<size_t>(h.sample_rate_hz_) / 100;
}

}  // namespace

extern "C" {

int32_t fswtch_agc2_full_config_default(fswtch_agc2_full_config_t* config,
                                        int32_t sample_rate_hz,
                                        int32_t num_channels) {
  if (config == nullptr) return FSWTCH_AGC2_FULL_ERR_NULL;
  if (!IsSupportedRate(sample_rate_hz)) return FSWTCH_AGC2_FULL_ERR_RATE;
  if (num_channels != 1 && num_channels != 2)
    return FSWTCH_AGC2_FULL_ERR_CHANNELS;

  fswtch_agc2_full_config_t c{};
  c.sample_rate_hz = sample_rate_hz;
  c.num_channels = num_channels;

  // Seed every tuning field from upstream's own config defaults so a WebRTC
  // re-vendor cannot leave the C ABI advertising stale values.
  const Agc2Config agc2;
  const InputVolumeConfig ivc;

  c.enable_input_volume_controller =
      agc2.input_volume_controller.enabled ? 1 : 0;
  c.min_input_volume = ivc.min_input_volume;
  c.clipped_level_min = ivc.clipped_level_min;
  c.clipped_level_step = ivc.clipped_level_step;
  c.clipped_ratio_threshold = ivc.clipped_ratio_threshold;
  c.clipped_wait_frames = ivc.clipped_wait_frames;
  c.enable_clipping_predictor = ivc.enable_clipping_predictor ? 1 : 0;
  c.target_range_max_dbfs = ivc.target_range_max_dbfs;
  c.target_range_min_dbfs = ivc.target_range_min_dbfs;
  c.update_input_volume_wait_frames = ivc.update_input_volume_wait_frames;
  c.speech_probability_threshold = ivc.speech_probability_threshold;
  c.speech_ratio_threshold = ivc.speech_ratio_threshold;

  c.enable_digital_adaptive = agc2.adaptive_digital.enabled ? 1 : 0;
  c.headroom_db = agc2.adaptive_digital.headroom_db;
  c.max_gain_db = agc2.adaptive_digital.max_gain_db;
  c.initial_gain_db = agc2.adaptive_digital.initial_gain_db;
  c.max_gain_change_db_per_second =
      agc2.adaptive_digital.max_gain_change_db_per_second;
  c.max_output_noise_level_dbfs =
      agc2.adaptive_digital.max_output_noise_level_dbfs;

  c.fixed_digital_gain_db = agc2.fixed_digital.gain_db;

  *config = c;
  return FSWTCH_AGC2_FULL_OK;
}

fswtch_agc2_full_t* fswtch_agc2_full_create(
    const fswtch_agc2_full_config_t* config) {
  if (config == nullptr) return nullptr;
  if (!IsSupportedRate(config->sample_rate_hz)) return nullptr;
  if (config->num_channels != 1 && config->num_channels != 2) return nullptr;
  if (!IsValidConfig(*config)) return nullptr;
  try {
    const Agc2Config agc2_config = MakeAgc2Config(*config);
    const InputVolumeConfig input_volume_config =
        MakeInputVolumeConfig(*config);
    return reinterpret_cast<fswtch_agc2_full_t*>(
        new Agc2FullHandle(*config, agc2_config, input_volume_config));
  } catch (...) {
    return nullptr;
  }
}

void fswtch_agc2_full_destroy(fswtch_agc2_full_t* handle) {
  delete reinterpret_cast<Agc2FullHandle*>(handle);
}

int32_t fswtch_agc2_full_analyze(fswtch_agc2_full_t* handle,
                                 int32_t applied_input_volume,
                                 const int16_t* interleaved,
                                 size_t frames) {
  if (handle == nullptr || interleaved == nullptr)
    return FSWTCH_AGC2_FULL_ERR_NULL;
  auto* h = reinterpret_cast<Agc2FullHandle*>(handle);
  if (frames != ExpectedFrames(*h)) return FSWTCH_AGC2_FULL_ERR_FRAMES;
  if (!h->input_volume_controller_enabled_) {
    // GainController2::Analyze() only drives the input-volume controller (and
    // clears its recommendation, which is already empty without it), so the
    // frame copy would be wasted work.
    return FSWTCH_AGC2_FULL_OK;
  }
  try {
    h->buf_.CopyFrom(interleaved, h->cfg_);
    h->gc2_.Analyze(std::clamp(applied_input_volume, 0, 255), h->buf_);
  } catch (...) {
    return FSWTCH_AGC2_FULL_ERR_EXCEPTION;
  }
  return FSWTCH_AGC2_FULL_OK;
}

int32_t fswtch_agc2_full_process(fswtch_agc2_full_t* handle,
                                 int32_t input_volume_changed,
                                 int16_t* interleaved,
                                 size_t frames) {
  if (handle == nullptr || interleaved == nullptr)
    return FSWTCH_AGC2_FULL_ERR_NULL;
  auto* h = reinterpret_cast<Agc2FullHandle*>(handle);
  if (frames != ExpectedFrames(*h)) return FSWTCH_AGC2_FULL_ERR_FRAMES;
  try {
    h->buf_.CopyFrom(interleaved, h->cfg_);
    h->gc2_.Process(input_volume_changed != 0, &h->buf_);
    h->buf_.CopyTo(h->cfg_, interleaved);
  } catch (...) {
    return FSWTCH_AGC2_FULL_ERR_EXCEPTION;
  }
  return FSWTCH_AGC2_FULL_OK;
}

int32_t fswtch_agc2_full_recommended_input_volume(fswtch_agc2_full_t* handle,
                                                  int32_t* out) {
  if (handle == nullptr || out == nullptr) return FSWTCH_AGC2_FULL_ERR_NULL;
  auto* h = reinterpret_cast<Agc2FullHandle*>(handle);
  try {
    const std::optional<int> volume = h->gc2_.recommended_input_volume();
    if (!volume.has_value()) return 0;
    *out = *volume;
    return 1;
  } catch (...) {
    return FSWTCH_AGC2_FULL_ERR_EXCEPTION;
  }
}

int32_t fswtch_agc2_full_set_fixed_gain_db(fswtch_agc2_full_t* handle,
                                           float gain_db) {
  if (handle == nullptr) return FSWTCH_AGC2_FULL_ERR_NULL;
  if (!std::isfinite(gain_db) || gain_db < 0.0f || gain_db >= 50.0f)
    return FSWTCH_AGC2_FULL_ERR_CONFIG;
  auto* h = reinterpret_cast<Agc2FullHandle*>(handle);
  try {
    h->gc2_.SetFixedGainDb(gain_db);
  } catch (...) {
    return FSWTCH_AGC2_FULL_ERR_EXCEPTION;
  }
  return FSWTCH_AGC2_FULL_OK;
}

int32_t fswtch_agc2_full_set_capture_output_used(fswtch_agc2_full_t* handle,
                                                 int32_t capture_output_used) {
  if (handle == nullptr) return FSWTCH_AGC2_FULL_ERR_NULL;
  auto* h = reinterpret_cast<Agc2FullHandle*>(handle);
  try {
    h->gc2_.SetCaptureOutputUsed(capture_output_used != 0);
  } catch (...) {
    return FSWTCH_AGC2_FULL_ERR_EXCEPTION;
  }
  return FSWTCH_AGC2_FULL_OK;
}

}  // extern "C"
