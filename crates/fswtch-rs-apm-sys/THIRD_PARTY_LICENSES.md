# Third-party licenses

This crate vendors source code from the following projects. The Rust wrapper
itself is MIT-licensed; the vendored C/C++ keeps its upstream licenses.

## WebRTC

- Upstream: https://webrtc.googlesource.com/src
- Pin: `f08981a244cd587d22ca7b465539596a6c20afdf` (2026-12-01)
- License: BSD-3-Clause, plus the Additional IP Rights Grant in `cpp/PATENTS`.
- Files: `cpp/LICENSE`, `cpp/PATENTS`, `cpp/AUTHORS`.
- Vendored subset: AEC3, noise suppressor (NS), full AGC2, high-pass filter, and
  the `common_audio` / `rtc_base` / `api` / `system_wrappers` files those
  modules need. No `webrtc::AudioProcessing` runtime is built.

## pffft

- Upstream: `chromium/src/third_party/pffft` at Chromium
  `c98c507bf3cd60f6efe8291e03bbb1ccf5b11fdd` (2026-12-04).
- License: FFTPACK license, see `cpp/third_party/pffft/LICENSE`.

## rnnoise (RNN VAD weights)

- Upstream: `chromium/src/third_party/rnnoise` at the same Chromium revision.
- License: BSD-3-Clause, see `cpp/third_party/rnnoise/COPYING`.

## Abseil / Perfetto

Not vendored. The few `absl/*` headers used by this subset are replaced by
std-mapping compatibility shims under `cpp/shims/absl/`; Perfetto is not needed
because the WebRTC tracing path is not compiled.
