# Changelog

All notable changes to `mri` are documented in this file.

## [0.3.2] - 2026-12-30

- Expand GGML quantized super-block scale auditing from 17 to 25 formats by adding `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, and `IQ4_XS` (verified against `llama.cpp` `ggml-common.h`).
- Seal package capabilities in `package.blood` (`caps: [.Env, .Fs, .Stdio, .Scheduler]`) so Blood enforces zero-network / zero-process isolation at the manifest level.
- Decode signed GGUF integer metadata (`INT8`, `INT16`, `INT32`, `INT64`) accurately as signed values and format `FLOAT32`/`FLOAT64` metadata with real IEEE values via `std.f32.from_bits` / `std.f64.from_bits`.
- Handle POSIX partial/short `pread` calls in `mri audit` workers by looping until full slice length or EOF.
- Detect duplicate tensor names across unindexed multi-shard directories and guard `fmt_bpw` against `u64` multiplication overflow.

## [0.3.1] - 2026-12-30

- Audit IEEE `F16`/`F32` super-block scales (`d`, `dmin`, `m`, `s`) across 17 GGML quantized formats (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `TQ1_0`, `TQ2_0`, `Q1_0`, `Q2_0`, `PTQ1_0`) with block-aligned worker slices, giving 100% coverage (`0 skipped`) on quantized GGUF checkpoints at up to 32 GiB/s (12.3 ms for 403 MiB Qwen2.5-0.5B).
- Reuse sorted tensor index order (`name_order`) from duplicate-key validation and pre-allocate Safetensors header reads in a single buffer, cutting 20,000-tensor MoE inspect to 6.6 ms (8.7 MiB RSS, 3.5x faster than `stprobe`) and Qwen2.5 GGUF inspect to 2.6 ms.
- Publish Homebrew tap (`brew install heves-si/tap/mri`) tested on macOS and Linux.

## [0.3.0] - 2026-12-30

### Features and CLI
- Inspect a path directly (`mri <path>`), get per-command help (`mri <cmd> --help`) and export filtered tensor inventories with `--json`.
- Validate Safetensors shard assignments against `model.safetensors.index.json`; reject invalid offsets, duplicate names, unknown GGUF tensor types and malformed headers before reading weights.
- Add `--check` to `scan` (fail on invalid files or empty inventory) and `diff` (fail on structural changes).
- Report audit coverage (`full`, `partial`, `none`, `incomplete`) and skipped bytes; fail on invalid layouts or zero coverage; add `--require-full` and `--allow-zero`.
- Add `mri demo` to run `verify` and `audit` in memory with no model download.
- Exclude alignment padding from bits per weight, include quantization scales in KV cache estimates, and return `kv_cache_known: false` when dimensions are missing.
- Require SHA-256 verification in `install.sh` and stop on download errors.

### Performance and security
- Store 0D-4D tensor shapes inline (`TensorShape`), eliminating per-tensor shape heap allocations (129 total allocations on `qwen25.gguf`, 8.80 ms on 20,000-tensor MoE Safetensors).
- Stream Safetensors headers, avoid allocating GGUF vocabulary string arrays, map single-file GGUF inspection headers, and append chunks incrementally for buffered `verify`.
- Add `u32x8` (F32) and `u8x32` (FP8) SIMD unsigned-max kernels alongside `u16x16` (BF16/F16), sort tensors before slicing (`O(T log T)`), coalesce worker results in registers and tune worker reads to 128 KiB (reaching 41.0 GiB/s on Qwen3.5-2B BF16+F32 and 40.4 GiB/s on 512 MiB F32).
- Switch release builds to LLVM `-O3` with Full LTO (893 KiB binary on macOS ARM64) and assert zero network/exec symbols in CI and release workflows.
- Validate against Hugging Face Safetensors v0.8.0, llama.cpp `GGUFReader`, PyTorch and native C/Rust/Go tools in [bench/README.md](bench/README.md).

## [0.2.1] - 2026-12-30

- Follow symlinks pointing to Hugging Face model directories in `dir.blood`.
- Move canonical repository to `heves-si/mri` and add real macOS terminal screenshot.

## [0.2.0] - 2026-12-29

- Add parallel weight health auditor (`mri audit`) for `BF16`, `F16`, `F32`, `F64`, `F8_E5M2` and `F8_E4M3`.
- Add parallel recursive cache scanner (`mri scan`).
- Single-pass Safetensors header parsing with stack-allocated dtype counters and `O(N)` sorted-span overlap verification.

## [0.1.0] - 2026-12-29

- Initial release in pure Blood (`0 unsafe`, zero external dependencies): header parsers for Safetensors, GGUF v2/v3, LoRA adapters and sharded directories, plus `verify`, `vram`, `diff`, `meta` and `--json`.
