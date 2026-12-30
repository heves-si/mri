<div align="center">

<img src="docs/assets/logo.svg" alt="mri" width="220">

**Zero-dependency checkpoint inspector and weight auditor for GGUF and Safetensors, written in pure [Blood](https://blood-lang.org).**

[![CI](https://github.com/heves-si/mri/actions/workflows/ci.yml/badge.svg)](https://github.com/heves-si/mri/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/heves-si/mri?color=e11d48)](https://github.com/heves-si/mri/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Blood 0.0.26](https://img.shields.io/badge/blood-0.0.26-9f1239.svg)](.blood-version)
[![Zero Unsafe](https://img.shields.io/badge/unsafe-0-10b981.svg)](CONTRIBUTING.md)

[Install](#install) · [Benchmarks](#benchmarks) · [Verify](#verify-and-scan) · [Inspect](#inspect-and-diff) · [Audit](#audit-weights) · [VRAM](#estimate-vram) · [CI](#scripts-and-ci)

[**1.91 ms** Qwen3-4B Safetensors · **3.50 ms** Qwen2.5 GGUF (151k vocab) · **8.80 ms** 20k-tensor MoE · **41.0 GiB/s** float audit](bench/README.md#head-to-head-against-native-tools)

<br>

<img src="docs/assets/screenshot.jpg" alt="mri live terminal screenshot on macOS" width="800">

</div>

Check a GGUF, Safetensors or LoRA checkpoint before you load, ship or deploy it. MRI reads headers to verify offsets and shard indexes, list or filter tensors, diff revisions and estimate GPU memory. Run `mri audit` to scan floating-point weights for NaNs, infinities and zeroed tensors.

One 893 KiB native binary. No Python, GPU, network access or model runtime. `mri.main` declares only `{ Env, Fs, Stdio }` (no `.Net`, no `.Process`, `0 unsafe`), and CI verifies zero network or exec symbols in every release binary.

## Install

Homebrew (Apple Silicon macOS and Linux):

```sh
brew install heves-si/tap/mri
mri demo
```

Or install the latest release directly to `~/.local/bin` with SHA-256 verification:

```sh
curl -fsSL https://raw.githubusercontent.com/heves-si/mri/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
mri demo
```

`mri demo` builds a 3-tensor checkpoint in memory and runs `verify` and `audit` without downloading a model.

<details>
<summary>Build from source</summary>

```sh
git clone https://github.com/heves-si/mri.git && cd mri
curl -fsSL https://blood-lang.org/install.sh | sh -s -- --version "$(cat .blood-version)"
export PATH="$HOME/.blood/bin:$PATH"
make build
```

</details>

## Benchmarks

Fresh-process medians from rotated-order runs on Apple M3 Pro with a warm filesystem cache (60 samples per tool for inspect, 30 for native audit and 20k MoE, 10 for PyTorch; [methodology and raw samples](bench/README.md#head-to-head-against-native-tools)):

| Workload | **mri** (893 KiB) | Closest native tool | Other tools tested |
| --- | ---: | --- | --- |
| Safetensors list all: Qwen3-4B 4-bit (904 tensors, 2.1 GiB) | **1.91 ms** (2.5 MiB) | `stprobe` (Rust): 4.46 ms (2.34x) | `apr` (Rust): 8.84 ms |
| Safetensors list all: Qwen3.5-2B 4-bit (991 tensors, 1.6 GiB) | **2.31 ms** (2.5 MiB) | `stprobe` (Rust): 5.51 ms (2.38x) | `apr` (Rust): 10.14 ms |
| Safetensors scale: 20,000-tensor MoE header | **8.80 ms** (11.4 MiB) | `stprobe` (Rust): 24.77 ms (2.81x) | `apr` (Rust): 57.02 ms |
| GGUF list all: Qwen2.5-0.5B Q4_0 (291 tensors, 151k vocab) | **3.50 ms** (p95 4.10) | `gguf-tools` (C): 3.98 ms (p95 4.56) | `gguf-inspect` 18.1 ms · `gguf-parser` 20.8 ms · `gguf-analyzer` 28.9 ms · `apr` 33.1 ms |
| GGUF list all: SmolLM2-135M (272 tensors, 49k vocab) | **2.27 ms** (p95 2.55) | `gguf-tools` (C): 2.48 ms (p95 3.48) | `gguf-inspect` 7.80 ms · `gguf-analyzer` 12.9 ms · `gguf-parser` 13.5 ms · `apr` 16.2 ms |
| Full BF16 audit: SmolLM2-135M (257 MiB, 272 tensors) | **9.51 ms** (**26.4 GiB/s**, 4.6 MiB) | `apr validate`: 186.4 ms (19.6x, 428 MiB) | PyTorch: 929.6 ms (97.8x, 548 MiB) |
| BF16+F32 audit: Qwen3.5-2B 4-bit (745 MiB scanned) | **17.75 ms** (**41.0 GiB/s**, 5.2 MiB) | n/a | `apr validate` fails on MLX `U32` |

**Trade-offs:** On the small 100 KiB header in `stories.gguf` (57 tensors), antirez's C `gguf-tools` is 0.14 ms faster (`2.01 ms` vs `2.15 ms`) and uses ~0.6-0.7 MiB less peak RSS across GGUF files, while MRI also checks alignment, bounds, overlaps and GGML block sizes. `mri --version` takes ~1.6 ms min for macOS process launch, so listing 904 Safetensors tensors adds ~0.3 ms of compute. Full results, F32 SIMD audit (`40.4 GiB/s`), `verify` timings and upstream conformance checks are in [bench/README.md](bench/README.md).

## Verify and scan

```sh
mri verify ./checkpoint/
mri scan ~/.cache/huggingface/hub --check --json > inventory.json
```

- `verify` checks tensor sizes, alignment, overlaps, bounds and `model.safetensors.index.json` shard coverage using buffered reads (no `mmap`, so truncated downloads cannot `SIGBUS`).
- `scan` walks a directory recursively across all CPU cores, skipping `.git` and cache internals.

A valid layout does not prove exact byte equality. Compare the file SHA-256 against the publisher digest when cryptographic verification is needed.

## Inspect and diff

```sh
mri ./model.gguf
mri meta ./model.gguf --filter tokenizer
mri inspect ./model.gguf --filter blk.0. --json | jq '.tensors[] | {name, dtype, shape, bytes}'
mri diff ./before/ ./after/ --check --json > changes.json
```

`--filter` matches a substring. Text shows up to 30 matches by default (`--all` for all matches); JSON returns every requested match. `diff` compares tensor names, shapes and dtypes.

## Audit weights

```sh
mri audit ./checkpoint/ --require-full --allow-zero --json > audit.json
```

Scans `F16`, `BF16`, `F32`, `F64`, `F8_E4M3` and `F8_E5M2` weights across all CPU cores using SIMD unsigned-max kernels (`u16x16`, `u32x8`, `u8x32`) and bounded 128 KiB per-worker `pread` buffers. Flags NaNs, infinities and all-zero tensors by default (`--allow-zero` keeps the zero count without flagging zero-initialized tensors).

On quantized models (for example Stories15M Q4_0, where 13 of 57 tensors are floats), the default audit can pass with `coverage: "partial"`. Pass `--require-full` to fail whenever any weight bytes are skipped. Zero coverage and read errors always fail.

## Estimate VRAM

```sh
mri vram ./checkpoint/ --ctx 32768 --batch 2 --json
```

Totals stored weights, full-attention KV cache per sequence (FP16, Q8_0 and Q4_0) and a workspace allowance of 10% of weights plus 256 MiB. Keep `config.json` beside Safetensors weights; if attention dimensions are missing, MRI reports `kv_cache_known: false` and `null` for cache sizes and totals.

## Scripts and CI

Run `mri <command> --help` for flags. With `--json`, parse stdout on any exit code (`error`, `issues` or `findings`).

| Exit | Meaning |
| --- | --- |
| `0` | Command succeeded and requested checks passed |
| `1` | Invalid arguments or path could not be opened |
| `2` | Invalid checkpoint, failed audit, or failed `--check` condition |

<details>
<summary>GitHub Actions checkpoint gate</summary>

```yaml
- name: Verify and audit checkpoint
  run: |
    curl -fsSL https://raw.githubusercontent.com/heves-si/mri/main/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    mri verify ./artifacts/checkpoint/
    mri audit ./artifacts/checkpoint/ --require-full --json > audit.json
```

</details>

[Benchmarks and upstream compatibility](bench/README.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
