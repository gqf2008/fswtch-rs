#include "aec3_c_api.h"

#include <cmath>
#include <optional>

#include "common_audio/third_party/ooura/fft_size_128/ooura_fft.h"

#include "api/audio/echo_canceller3_config.h"
#include "api/audio/echo_control.h"
#include "api/audio/neural_residual_echo_estimator.h"
#include "api/environment/environment.h"
#include "api/field_trials_view.h"
#include "modules/audio_processing/aec3/echo_canceller3.h"
#include "modules/audio_processing/audio_buffer.h"

namespace {

// Builds a WebRTC EchoCanceller3Config from the v2 C config struct: start from
// the WebRTC defaults, then override every exposed tuning field.
webrtc::EchoCanceller3Config BuildConfig(const fswtch_aec3_config_v2_t& cfg) {
  webrtc::EchoCanceller3Config c;  // WebRTC defaults via in-header member initializers.
  c.filter.refined.length_blocks = cfg.filter_refined_length_blocks;
  c.filter.coarse.length_blocks = cfg.filter_coarse_length_blocks;
  c.delay.delay_headroom_samples = cfg.delay_headroom_samples;
  c.ep_strength.default_len = cfg.ep_strength_default_len;
  c.erle.min = cfg.erle_min;
  c.erle.max_l = cfg.erle_max_l;
  c.erle.max_h = cfg.erle_max_h;
  c.delay.default_delay = cfg.delay_default_delay;
  c.delay.down_sampling_factor = cfg.delay_down_sampling_factor;
  c.delay.num_filters = cfg.delay_num_filters;
  c.delay.hysteresis_limit_blocks = cfg.delay_hysteresis_limit_blocks;
  c.delay.fixed_capture_delay_samples = cfg.delay_fixed_capture_delay_samples;
  c.delay.delay_estimate_smoothing = cfg.delay_estimate_smoothing;
  c.delay.delay_estimate_smoothing_delay_found =
      cfg.delay_estimate_smoothing_delay_found;
  c.delay.delay_candidate_detection_threshold =
      cfg.delay_candidate_detection_threshold;
  c.delay.delay_selection_thresholds.initial =
      cfg.delay_selection_threshold_initial;
  c.delay.delay_selection_thresholds.converged =
      cfg.delay_selection_threshold_converged;
  c.delay.use_external_delay_estimator =
      cfg.delay_use_external_delay_estimator != 0;
  return c;
}

bool IsValidV2(const fswtch_aec3_config_v2_t& c) {
  if (c.struct_size < sizeof(fswtch_aec3_config_v2_t)) return false;
  if (c.abi_version != FSWTCH_AEC3_CONFIG_V2_ABI_VERSION) return false;
  if (!std::isfinite(c.ep_strength_default_len) ||
      !std::isfinite(c.erle_min) || !std::isfinite(c.erle_max_l) ||
      !std::isfinite(c.erle_max_h) ||
      !std::isfinite(c.delay_estimate_smoothing) ||
      !std::isfinite(c.delay_estimate_smoothing_delay_found) ||
      !std::isfinite(c.delay_candidate_detection_threshold)) {
    return false;
  }
  // Reject values that would make the estimator allocate unbounded state or
  // divide by zero. The defaults are all far below these caps.
  if (c.delay_down_sampling_factor == 0 || c.delay_num_filters == 0 ||
      c.delay_down_sampling_factor > 64 || c.delay_num_filters > 256 ||
      c.delay_default_delay > 10000 ||
      c.delay_hysteresis_limit_blocks > 1000) {
    return false;
  }
  if (c.delay_estimate_smoothing < 0.0f ||
      c.delay_estimate_smoothing > 1.0f ||
      c.delay_estimate_smoothing_delay_found < 0.0f ||
      c.delay_estimate_smoothing_delay_found > 1.0f ||
      c.delay_candidate_detection_threshold < 0.0f ||
      c.delay_candidate_detection_threshold > 1.0f ||
      c.delay_selection_threshold_initial < 0 ||
      c.delay_selection_threshold_converged < 0) {
    return false;
  }
  return true;
}

// One EchoCanceller3 instance plus the reusable render/capture AudioBuffers it
// operates on. Member declaration order == construction order, which matters:
// `field_trials_` must outlive `env_` (Environment stores a const ref to it),
// and `env_`/`config_` must exist before `aec_` is constructed. FieldTrialsView
// (the shim) has no pure-virtuals, so it is concrete and instantiable directly.
struct Aec3Handle {
  webrtc::FieldTrialsView field_trials_;
  webrtc::Environment env_;
  webrtc::EchoCanceller3Config config_;
  webrtc::EchoCanceller3 aec_;
  webrtc::AudioBuffer render_buf_;
  webrtc::AudioBuffer capture_buf_;
  webrtc::StreamConfig render_cfg_;
  webrtc::StreamConfig capture_cfg_;
  const int sample_rate_hz_;

  Aec3Handle(int sample_rate_hz,
             size_t num_render_channels,
             size_t num_capture_channels,
             const fswtch_aec3_config_v2_t& cfg)
      : field_trials_(),
        env_(field_trials_),
        config_(BuildConfig(cfg)),
        aec_(env_,
             config_,
             std::nullopt,  // no per-multichannel config
             nullptr,       // neural residual echo estimator disabled
             sample_rate_hz,
             num_render_channels,
             num_capture_channels),
        render_buf_(static_cast<size_t>(sample_rate_hz),
                    num_render_channels,
                    static_cast<size_t>(sample_rate_hz),
                    num_render_channels,
                    static_cast<size_t>(sample_rate_hz),
                    num_render_channels),
        capture_buf_(static_cast<size_t>(sample_rate_hz),
                     num_capture_channels,
                     static_cast<size_t>(sample_rate_hz),
                     num_capture_channels,
                     static_cast<size_t>(sample_rate_hz),
                     num_capture_channels),
        render_cfg_(sample_rate_hz, num_render_channels),
        capture_cfg_(sample_rate_hz, num_capture_channels),
        sample_rate_hz_(sample_rate_hz) {}
};

}  // namespace

int32_t fswtch_aec3_api_version(void) {
  return 1;
}

int32_t fswtch_aec3_ooura_smoke(void) {
  // Scalar mode: `sse2_available=false` resolves to the portable C path on
  // non-x86/non-NEON builds (see the dispatch in ooura_fft.cc).
  webrtc::OouraFft fft(false);
  float buf[128] = {};
  fft.Fft(buf);
  return 1;
}

const fswtch_aec3_config_t* fswtch_aec3_default_config(void) {
  static const fswtch_aec3_config_t defaults = {
      13,     // filter_refined_length_blocks
      13,     // filter_coarse_length_blocks
      32,     // delay_headroom_samples
      0.83f,  // ep_strength.default_len
      1.0f,   // erle.min
      4.0f,   // erle.max_l
      1.5f,   // erle.max_h
  };
  return &defaults;
}

namespace {

fswtch_aec3_t* CreateImpl(const fswtch_aec3_config_v2_t& config,
                          int32_t sample_rate_hz,
                          size_t num_render_channels,
                          size_t num_capture_channels) {
  // Only WebRTC's full-band rates are valid: AudioBuffer derives its band
  // count from rate/100 frames while AEC3 uses NumBandsForRate(rate) =
  // rate/16000, so any other rate (e.g. 8000 -> 0 bands, 44100 -> 2 vs 1)
  // leaves the two inconsistent and crashes on the first process call.
  if (sample_rate_hz != 16000 && sample_rate_hz != 32000 &&
      sample_rate_hz != 48000)
    return nullptr;
  if (num_render_channels == 0 || num_capture_channels == 0)
    return nullptr;
  try {
    auto* h = new Aec3Handle(static_cast<int>(sample_rate_hz),
                             num_render_channels, num_capture_channels, config);
    return reinterpret_cast<fswtch_aec3_t*>(h);
  } catch (...) {
    return nullptr;
  }
}

}  // namespace

int32_t fswtch_aec3_config_v2_abi_version(void) {
  return static_cast<int32_t>(FSWTCH_AEC3_CONFIG_V2_ABI_VERSION);
}

const fswtch_aec3_config_v2_t* fswtch_aec3_default_config_v2(void) {
  static const fswtch_aec3_config_v2_t defaults = {
      sizeof(fswtch_aec3_config_v2_t),
      FSWTCH_AEC3_CONFIG_V2_ABI_VERSION,
      13,     // filter_refined_length_blocks
      13,     // filter_coarse_length_blocks
      32,     // delay_headroom_samples
      0.83f,  // ep_strength.default_len
      1.0f,   // erle.min
      4.0f,   // erle.max_l
      1.5f,   // erle.max_h
      5,      // delay.default_delay (blocks)
      4,      // delay.down_sampling_factor
      5,      // delay.num_filters
      1,      // delay.hysteresis_limit_blocks
      0,      // delay.fixed_capture_delay_samples
      0.7f,   // delay.delay_estimate_smoothing
      0.7f,   // delay.delay_estimate_smoothing_delay_found
      0.2f,   // delay.delay_candidate_detection_threshold
      5,      // delay.delay_selection_thresholds.initial
      20,     // delay.delay_selection_thresholds.converged
      0,      // delay.use_external_delay_estimator
  };
  return &defaults;
}

fswtch_aec3_t* fswtch_aec3_create_v2(const fswtch_aec3_config_v2_t* config,
                                     int32_t sample_rate_hz,
                                     size_t num_render_channels,
                                     size_t num_capture_channels) {
  if (config == nullptr || !IsValidV2(*config)) return nullptr;
  return CreateImpl(*config, sample_rate_hz, num_render_channels,
                    num_capture_channels);
}

fswtch_aec3_t* fswtch_aec3_create(const fswtch_aec3_config_t* config,
                                  int32_t sample_rate_hz,
                                  size_t num_render_channels,
                                  size_t num_capture_channels) {
  // Keep the v1 ABI: start from the v2 defaults and copy the seven v1 fields.
  // Both entry points then share one construction path, so a NULL v1 config and
  // a v2 default config produce identical DSP state.
  fswtch_aec3_config_v2_t cfg = *fswtch_aec3_default_config_v2();
  if (config) {
    cfg.filter_refined_length_blocks = config->filter_refined_length_blocks;
    cfg.filter_coarse_length_blocks = config->filter_coarse_length_blocks;
    cfg.delay_headroom_samples = config->delay_headroom_samples;
    cfg.ep_strength_default_len = config->ep_strength_default_len;
    cfg.erle_min = config->erle_min;
    cfg.erle_max_l = config->erle_max_l;
    cfg.erle_max_h = config->erle_max_h;
  }
  return fswtch_aec3_create_v2(&cfg, sample_rate_hz, num_render_channels,
                               num_capture_channels);
}

void fswtch_aec3_destroy(fswtch_aec3_t* aec) {
  delete reinterpret_cast<Aec3Handle*>(aec);
}

int32_t fswtch_aec3_analyze_render(fswtch_aec3_t* aec,
                                   const int16_t* render,
                                   size_t num_channels) {
  if (aec == nullptr || render == nullptr)
    return FSWTCH_AEC3_E_NULL_ARG;
  auto* h = reinterpret_cast<Aec3Handle*>(aec);
  if (num_channels != h->render_cfg_.num_channels())
    return FSWTCH_AEC3_E_CHANNELS;
  try {
    // CopyFrom loads interleaved int16 -> deinterleaved float. Split is only valid
    // when num_bands > 1: AudioBuffer only creates `splitting_filter_` then, and
    // SplitIntoFrequencyBands unconditionally derefs it. At 1 band (16 kHz) AEC3
    // reads `data_` directly via the `split_bands_const` fallback, so skip split.
    h->render_buf_.CopyFrom(render, h->render_cfg_);
    if (h->render_buf_.num_bands() > 1)
      h->render_buf_.SplitIntoFrequencyBands();
    h->aec_.AnalyzeRender(&h->render_buf_);
  } catch (...) {
    return FSWTCH_AEC3_E_EXCEPTION;
  }
  return FSWTCH_AEC3_OK;
}

int32_t fswtch_aec3_process_capture(fswtch_aec3_t* aec,
                                    int16_t* capture,
                                    size_t num_channels,
                                    int32_t level_change) {
  if (aec == nullptr || capture == nullptr)
    return FSWTCH_AEC3_E_NULL_ARG;
  auto* h = reinterpret_cast<Aec3Handle*>(aec);
  if (num_channels != h->capture_cfg_.num_channels())
    return FSWTCH_AEC3_E_CHANNELS;
  try {
    // Full per-frame capture path APM uses: load -> split (only if >1 band) ->
    // analyze saturation -> remove echo -> merge (only if >1 band) -> write back.
    // At 16 kHz / 1 band, split/merge are skipped (see analyze_render) and the
    // cleaned full-band signal is written straight back into `capture`.
    h->capture_buf_.CopyFrom(capture, h->capture_cfg_);
    if (h->capture_buf_.num_bands() > 1)
      h->capture_buf_.SplitIntoFrequencyBands();
    h->aec_.AnalyzeCapture(&h->capture_buf_);
    h->aec_.ProcessCapture(&h->capture_buf_, level_change != 0);
    if (h->capture_buf_.num_bands() > 1)
      h->capture_buf_.MergeFrequencyBands();
    h->capture_buf_.CopyTo(h->capture_cfg_, capture);
  } catch (...) {
    return FSWTCH_AEC3_E_EXCEPTION;
  }
  return FSWTCH_AEC3_OK;
}

void fswtch_aec3_set_audio_buffer_delay(fswtch_aec3_t* aec, int32_t delay_ms) {
  if (aec == nullptr)
    return;
  reinterpret_cast<Aec3Handle*>(aec)->aec_.SetAudioBufferDelay(
      static_cast<int>(delay_ms));
}

int32_t fswtch_aec3_active_processing(const fswtch_aec3_t* aec) {
  if (aec == nullptr)
    return 0;
  return reinterpret_cast<const Aec3Handle*>(aec)->aec_.ActiveProcessing() ? 1
                                                                           : 0;
}

void fswtch_aec3_get_metrics(const fswtch_aec3_t* aec,
                             double* echo_return_loss,
                             double* echo_return_loss_enhancement,
                             int32_t* delay_ms) {
  if (aec == nullptr) {
    if (echo_return_loss) *echo_return_loss = 0.0;
    if (echo_return_loss_enhancement) *echo_return_loss_enhancement = 0.0;
    if (delay_ms) *delay_ms = 0;
    return;
  }
  webrtc::EchoControl::Metrics m =
      reinterpret_cast<const Aec3Handle*>(aec)->aec_.GetMetrics();
  if (echo_return_loss) *echo_return_loss = m.echo_return_loss;
  if (echo_return_loss_enhancement)
    *echo_return_loss_enhancement = m.echo_return_loss_enhancement;
  if (delay_ms) *delay_ms = static_cast<int32_t>(m.delay_ms);
}
