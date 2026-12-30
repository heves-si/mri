# Changelog

All notable changes to `mri` will be documented in this file.

## Unreleased · 0.3.0-dev

- Inspect a path directly, get per-command help and export filtered tensor names, shapes, dtypes and byte sizes with `--json`.
- Check Safetensors shard assignments against the index. Reject invalid offsets, duplicate names, unknown GGUF tensor types and malformed headers before reading weights.
- Use `scan --check` to fail on invalid files or an empty inventory and `diff --check` to fail on structural changes.
- Audits report coverage and skipped bytes. Invalid layouts and zero coverage now fail. Use `--require-full` for complete coverage and `--allow-zero` for intentionally zero-initialized weights.
- Stream Safetensors headers, store 0D–4D tensor shapes inline (eliminating per-tensor heap allocations), avoid allocating GGUF vocabulary arrays, map single-file GGUF inspection headers, add `u32x8`/`u8x32` SIMD unsigned-max kernels for F32/FP8 audits, sort tensors before slicing (`O(T log T)`), coalesce worker results in registers, and tune worker slices to 128 KiB with Full LTO (877 KiB binary). Run `mri demo` to try verification and auditing in memory.
- Verify the zero-network / zero-exec binary seal in CI alongside upstream conformance tests and native head-to-head benchmarks.
- Exclude alignment padding from bits per weight and include quantization scales in KV estimates. Report unknown cache sizes when dimensions are missing.
- Require a matching SHA-256 checksum in the release installer. Download errors stop installation instead of silently building main.
- Replace standalone performance fixtures with [upstream tests and native head-to-head benchmarks](bench/README.md).

## [0.2.1] — 2026-12-30

### Fixed
- **Symlinked Hugging Face model directories (`dir.blood`):** `mri inspect`, `verify`, `vram`, `audit`, `diff`, and `meta` now follow symlinks pointing to model directories.

### Docs
- Moved canonical repository to [`heves-si/mri`](https://github.com/heves-si/mri).
- Added real macOS Terminal screenshot and verified `matplotlib` benchmark chart.

## [0.2.0] — 2026-12-29

Performance & weight-health release.

### Added
- **Parallel branchless SWAR weight health auditor (`mri audit <file|dir>`):**
  - Scans every float tensor (`BF16`, `F16`, `F32`, `F64`, `F8_E5M2`, `F8_E4M3`) for `NaN`, `Inf`, and all-zero dead tensors using 4×-unrolled 64-bit bit-parallel SWAR kernels (`std.bytes.load_u64_le`) with zero float conversions.
  - Per-core work-stealing buckets (`std.tasks.par_map_dynamic` + `PoolTasks`) with a reusable 256 KiB L2-resident streaming buffer and cached file descriptor — hitting **26.7 GiB/s median (27.7 GiB/s peak)** on Apple M3 Pro (**38× faster** than Python `safetensors+numpy`, **~3× faster** than single-threaded `clang -O3 -mcpu=native` C) with **0 `unsafe`** and constant RAM.
- **Parallel recursive model cache scanner (`mri scan <dir>`):**
  - Discovers and inspects every `.gguf` and `.safetensors` model under a directory tree (e.g. `~/.cache/huggingface/hub`) concurrently across all CPU cores.
- **Expanded reproducible benchmark suite (`bench/benchmark.sh`):**
  - Cold-start inspect/verify, 20,000-tensor MoE header verification, and 512 MiB full-payload SWAR audit head-to-head against `clang -O3 -mcpu=native` C and Python `safetensors+numpy`.

### Changed
- **Single-pass Safetensors header parser (`safetensors.blood`):**
  - Replaced 3× per-tensor field re-scans with single-pass forward scanning, stack-allocated `[u64; 15]` dtype counters, and an `O(N)` zero-allocation fast path for contiguous span overlap verification — cutting 20,000-tensor MoE header verification to **9.18 ms** (`7.7×` faster than Python `safetensors`) and 904-tensor Qwen3-4B `verify` to **2.51 ms** (`0.47 ms` compute above the macOS OS floor).
- Release builds now enable **LLVM `-O3` + ThinLTO** (`blood build --release --lto=thin`).

## [0.1.0] — 2026-12-29

Initial public release of `mri`, written from scratch in pure Blood (`v0.0.26`, zero `unsafe`, zero C/FFI).

### Added
- Zero-load header parsers for Safetensors, GGUF v2/v3, LoRA adapters, and multi-shard Hugging Face directories.
- Integrity verifier (`mri verify`), GQA KV-cache VRAM estimator (`mri vram`), structural checkpoint diff (`mri diff`), metadata browser (`mri meta`), and `--json` output on every command.
- Deterministic native LLVM unit tests (`MemFs` + `Stdio.Capture`) + `std.Tape` property-based parser fuzzer.
