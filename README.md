<div align="center">

<img src="docs/assets/logo.svg" alt="mri" width="220">

**A zero-dependency scanner and weight auditor for LLM checkpoints, written in pure [Blood](https://blood-lang.org).**

[![CI](https://github.com/heves-si/mri/actions/workflows/ci.yml/badge.svg)](https://github.com/heves-si/mri/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/heves-si/mri?color=e11d48)](https://github.com/heves-si/mri/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Blood 0.0.26](https://img.shields.io/badge/blood-0.0.26-9f1239.svg)](.blood-version)
[![Zero Unsafe](https://img.shields.io/badge/unsafe-0-10b981.svg)](CONTRIBUTING.md)

[Install](#install) · [Speed](#how-fast-is-it) · [Verify](#check-a-download) · [Inspect & diff](#find-a-tensor-or-compare-revisions) · [Audit](#check-for-bad-training-values) · [VRAM](#estimate-gpu-memory) · [Benchmarks](bench/README.md)

[**2.05 ms** to list 904 Qwen3 tensors · **2.97 ms** on Qwen2.5 GGUF (151k vocab) · **33.9 GiB/s** float weight audit](bench/README.md#head-to-head-against-native-tools) on Apple M3 Pro

<br>

<img src="docs/assets/screenshot.jpg" alt="mri live terminal screenshot on macOS" width="800">

</div>

Check a GGUF or Safetensors checkpoint before you load, ship or deploy it. MRI reads the header to verify offsets and shard indexes, list or filter tensors, estimate GPU memory and diff revisions. Run `mri audit` when you also need to scan floating-point weights for NaNs, infinities or zeroed tensors.

One ~925 KiB native binary. No Python, GPU, network access or model runtime needed.

## Install

The installer downloads the [latest release](https://github.com/heves-si/mri/releases/latest), verifies its SHA-256 against the release manifest and installs to `~/.local/bin`. Supports Apple Silicon macOS and Linux (x86-64 / ARM64).

```sh
curl -fsSL https://raw.githubusercontent.com/heves-si/mri/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
mri --version
```

```sh
mri scan ~/.cache/huggingface/hub
mri verify ./checkpoint/
mri inspect ./model.gguf --tensors --filter attn_q
mri audit ./model.safetensors
mri diff ./before/ ./after/
mri vram ./model.gguf --ctx 8192 --batch 1
```

### Try `main` (0.3.0-dev)

The benchmarks and `mri demo` below are on `main`. Build with the pinned [Blood](https://blood-lang.org) compiler to try them before the v0.3.0 release (`mri demo` runs in memory and needs no model download):

```sh
git clone https://github.com/heves-si/mri.git
cd mri
curl -fsSL https://blood-lang.org/install.sh | sh -s -- --version "$(cat .blood-version)"
export PATH="$HOME/.blood/bin:$PATH"
make build
./mri demo
```

## How fast is it?

Medians from fresh-process, rotated-order runs on an Apple M3 Pro with a warm filesystem cache (60 samples per tool for inspect, 30 for native audit, 10 for PyTorch; [raw samples and methodology](bench/README.md#head-to-head-against-native-tools)):

| Task & real checkpoint | **mri** (Blood) | Closest native competitor | Other tools tested |
| --- | ---: | --- | --- |
| **Safetensors list all** — Qwen3.5-2B 4-bit (991 tensors, 1.6 GiB) | **2.17 ms** (2.5 MiB) | `stprobe` (Rust) — 4.99 ms (2.3× slower) | `apr` (Rust) — 9.75 ms |
| **Safetensors list all** — Qwen3-4B 4-bit (904 tensors, 2.1 GiB) | **2.05 ms** (2.4 MiB) | `stprobe` (Rust) — 3.86 ms (1.9× slower) | `apr` (Rust) — 8.11 ms |
| **GGUF list all** — Qwen2.5-0.5B Q4_0 (291 tensors, 5.7 MiB hdr / 151k vocab) | **2.97 ms** (7.2 MiB) | `gguf-tools` (C, antirez) — 3.53 ms (1.2× slower) | `gguf-inspect` 17.6 ms · `gguf-parser` 21.1 ms · `gguf-analyzer` 29.3 ms · `apr` 33.1 ms |
| **GGUF list all** — SmolLM2-135M (272 tensors, 1.7 MiB hdr) | **2.20 ms** (3.6 MiB) | `gguf-tools` (C, antirez) — 2.23 ms (tied; lower RSS) | `gguf-inspect` 7.58 ms · `gguf-analyzer` 12.6 ms · `gguf-parser` 13.6 ms · `apr` 16.0 ms |
| **Full BF16 weight audit** — SmolLM2-135M (257 MiB, 272 tensors) | **9.47 ms** (5.0 MiB, **26.5 GiB/s**) | `apr validate` (Rust) — 186.7 ms (429 MiB, 19.7× slower) | Python + PyTorch — 891 ms (548 MiB, 94× slower) |
| **Partial BF16+F32 audit** — Qwen3.5-2B 4-bit (745 MiB scanned) | **21.46 ms** (6.0 MiB, **33.9 GiB/s**) | — | `apr validate` rejects MLX `U32` weights |

On this hardware, `mri --version` alone takes ~1.6 ms minimum for macOS process launch, so listing 991 Safetensors tensors adds ~0.4–0.6 ms of work. On GGUF, antirez's C `gguf-tools` uses ~0.6–0.7 MiB less peak RSS and has tighter p95 tail latency on `smol.gguf`, while MRI also verifies offsets, alignment, overlaps and GGML block sizes. See [bench/README.md](bench/README.md) for all six models, p95 numbers, `verify` timings and upstream conformance checks.

## Check a download

```sh
./mri verify ./checkpoint/
./mri scan ~/.cache/huggingface/hub --check --json > inventory.json
```

- **One model** — Pass a file or directory to `verify`. MRI checks tensor sizes, alignment, overlaps and bounds. If `model.safetensors.index.json` exists, every referenced shard must be readable and match the index.
- **Several models** — Use `scan` to check files recursively across a cache directory. It skips Git and cache storage internals. Without an index, `verify` treats top-level Safetensors files as one model, falling back to GGUF files if none exist.

A valid layout can still contain altered bytes. Compare the file SHA-256 against the publisher's digest when you need cryptographic verification.

## Find a tensor or compare revisions

```sh
./mri ./model.gguf
./mri meta ./model.gguf --filter tokenizer
./mri inspect ./model.gguf --filter blk.0. --json | jq '.tensors[] | {name, dtype, shape, bytes}'
./mri diff ./before/ ./after/ --check --json > changes.json
```

`--filter` matches a substring. Text shows up to 30 matches by default; pass `--all` for every match. JSON returns every match when you request tensors with `--tensors`, `--filter` or `--all`. `diff` compares tensor names, shapes and dtypes (not weight values).

## Check for bad training values

```sh
./mri audit ./checkpoint/ --require-full --allow-zero --json > audit.json
```

MRI scans `F16`, `BF16`, `F32`, `F64`, `F8_E4M3` and `F8_E5M2` weights across all CPU cores using bounded 128 KiB per-worker reads. By default it flags NaNs, infinities and all-zero tensors. For intentionally zero-initialized weights, `--allow-zero` keeps the zero count without flagging them.

**Check coverage on quantized models.** On llama.cpp's Stories15M Q4_0 checkpoint, only 13 of 57 tensors are supported floats; the other 44 account for 18,335,232 skipped bytes. The default audit can pass with `coverage: "partial"`. Pass `--require-full` to fail when any weight bytes were skipped. Zero coverage and read errors always fail.

## Estimate GPU memory

```sh
./mri vram ./checkpoint/ --ctx 32768 --batch 2 --json
```

Includes stored weights, a full-attention KV cache for each sequence and a working allowance of 10% of weights plus 256 MiB. Runtime overhead, hybrid attention, sliding windows and offloading can change real usage. Keep `config.json` beside Safetensors weights; if dimensions are missing, MRI reports `kv_cache_known: false` and returns `null` for cache sizes and totals.

## Use in scripts

Run `./mri <command> --help` for options. With `--json`, parse stdout even on failure: check `error`, `issues` on layout reports, or `findings` on audits.

| Exit | Meaning on `main` |
| --- | --- |
| `0` | Command completed and requested checks passed |
| `1` | Invalid arguments or a file or directory could not be opened |
| `2` | Invalid checkpoint, failed audit, or failed `--check` condition |

By default `diff` and `scan` only report. Add `--check` to exit `2` on structural changes (`diff`) or invalid files / empty inventories (`scan`).

[Upstream compatibility & full benchmarks](bench/README.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
