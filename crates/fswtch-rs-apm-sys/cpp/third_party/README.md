# Vendored third-party code

Everything under this directory is copied from upstream at the pins recorded in
`../VENDORED_PIN`. Do not reformat or refactor it. Each dependency keeps its own
license file next to its sources.

| Directory | Upstream | Pin | License |
|---|---|---|---|
| `pffft/` | `chromium/src/third_party/pffft` | Chromium `c98c507b` | FFTPACK (see `pffft/LICENSE`) |
| `rnnoise/` | `chromium/src/third_party/rnnoise` | Chromium `c98c507b` | BSD-3 (see `rnnoise/COPYING`) |

Not vendored, intentionally:

- **Abseil** — the three `absl/*` headers this subset needs are provided by the
  std-mapping shims under `cpp/shims/absl/`.
- **Perfetto** — no `rtc_base/trace_event.h` consumer is compiled; `rtc_base`
  logging/checks stay behind the minimal shims.
- **WebRTC's generated field trials / platform task queues / event log** — the
  `webrtc::AudioProcessing` root is not built, so none of that closure is needed.

Updating a dependency: copy the new tree from the new pin, replace it wholesale,
update `../VENDORED_PIN` and this table, then rebuild and run
`cargo test -p fswtch-rs-apm --lib`.
