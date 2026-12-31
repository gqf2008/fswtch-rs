# fswtch-rs-tinyasr-src

The source of [tinyasr](https://github.com/dkaraush/tinyasr) (Apache-2.0), packaged as a crate
so `fswtch-rs-tinyasr` can depend on it from crates.io without the upstream repository's ~2 GB
of model files and without the GPL-3.0-or-later `tinyasr` 0.1.0 release on crates.io.

- Upstream: `https://github.com/dkaraush/tinyasr` at commit
  `c2e03f26442ab2e4b9e14c3919a85eede2f86d84` (2026-12-29, the first Apache-2.0 tree).
- `src/`, `include/` and `LICENSE` are copied verbatim; only `Cargo.toml` differs (package name,
  workspace version, `doctest = false`, no `staticlib`).
- The package name is not `tinyasr`: that name on crates.io belongs to the older
  GPL-3.0-or-later release. Import it as `fswtch_rs_tinyasr` (the wrapper crate), or depend on
  this crate directly.

Upstream's own unit tests are not run (`test = false`, `doctest = false`): they fail in a
debug build on aarch64 because the MMLA kernel's index arithmetic relies on wrapping (they pass
in release), and the doc examples name the crate `tinyasr`. The wrapper crate tests the
vendored code against a real model; `cargo test --workspace --lib` skips this crate.

Upstream README and model downloads: <https://huggingface.co/TelegramMessenger/TinyASR>.
