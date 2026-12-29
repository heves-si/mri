<div align="center">

<img src="docs/assets/logo.svg" alt="mri" width="220">

**A zero-dependency scanner and weight auditor for LLM checkpoints, written in pure [Blood](https://blood-lang.org).**

[![CI](https://github.com/heves-si/mri/actions/workflows/ci.yml/badge.svg)](https://github.com/heves-si/mri/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/heves-si/mri?color=e11d48)](https://github.com/heves-si/mri/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Blood 0.0.26](https://img.shields.io/badge/blood-0.0.26-9f1239.svg)](.blood-version)
[![Zero Unsafe](https://img.shields.io/badge/unsafe-0-10b981.svg)](CONTRIBUTING.md)

[Install](#install) · [Verify](#check-a-download) · [Inspect & diff](#find-a-tensor-or-compare-revisions) · [Audit](#check-for-bad-training-values) · [VRAM](#estimate-gpu-memory) · [Benchmarks](bench/README.md)

[**2.50 ms** to list 904 Qwen3 tensors · **29.3 GiB/s** auditing the GPT-2 test fixture](bench/README.md#native-cli-and-weight-audit-timings) on Apple M3 Pro

<br>

<img src="docs/assets/screenshot.jpg" alt="mri live terminal screenshot on macOS" width="800">

</div>

Check a GGUF or Safetensors checkpoint before you load it. MRI reads the header to list tensors, spot truncated downloads and compare model revisions. Run an audit when you also need to check the floating-point values.

One local binary. No Python, GPU, network access or model runtime needed to inspect files.

## Install

The installer downloads the [latest release](https://github.com/heves-si/mri/releases/latest), checks its SHA-256 against the release manifest and installs to `~/.local/bin`. It supports Apple Silicon macOS and Linux on x86-64 or ARM64.

```sh
curl -fsSL https://raw.githubusercontent.com/heves-si/mri/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
mri --version
```

These commands work on v0.2.1 and main. Point them at your own files.

```sh
mri scan ~/.cache/huggingface/hub
mri verify ./checkpoint/
mri inspect ./model.gguf --tensors --filter attn_q
mri audit ./model.safetensors
mri diff ./before/ ./after/
mri vram ./model.gguf --ctx 8192 --batch 1
```

### Try the development version

The features below are on `main` (0.3.0-dev). Build with the pinned [Blood](https://blood-lang.org) compiler to use them before release. The demo runs in memory and shows how a file can pass verification while containing a NaN and an infinity.

```sh
git clone https://github.com/heves-si/mri.git
cd mri
curl -fsSL https://blood-lang.org/install.sh | sh -s -- --version "$(cat .blood-version)"
export PATH="$HOME/.blood/bin:$PATH"
make build
./mri demo
```

## Check a download

```sh
./mri verify ./checkpoint/
./mri scan ~/.cache/huggingface/hub --check --json > inventory.json
```

- **One model** — Pass its directory to `verify`. MRI checks tensor sizes and ranges. If `model.safetensors.index.json` exists, every referenced shard must be readable and its tensor names must match the index. A missing shard usually means the download is incomplete.
- **Several models** — Use `scan` to check files individually. It searches recursively and skips Git and cache storage directories. Use `verify` on each snapshot to check the shard index. Without an index, MRI treats all top-level Safetensors files in a directory as one model, falling back to GGUF files if none exist.

A valid layout can still contain changed bytes. Compare the file checksum with the publisher's digest when you need to verify an exact download.

## Find a tensor or compare revisions

```sh
./mri ./model.gguf
./mri meta ./model.gguf --filter tokenizer
./mri inspect ./model.gguf --filter blk.0. --json | jq '.tensors[] | {name, dtype, shape, bytes}'
./mri diff ./before/ ./after/ --check --json > changes.json
```

`--filter` matches a substring. Text shows up to 30 matches by default. Use `--all` for the full list. JSON includes every match when you request tensors with `--tensors`, `--filter` or `--all`. GGUF dimensions follow the file's order. `diff` compares names, shapes and dtypes. Two revisions can have the same structure and different weights.

## Check for bad training values

```sh
./mri audit ./checkpoint/ --require-full --allow-zero --json > audit.json
```

MRI reads F16, BF16, F32, F64, F8_E4M3 and F8_E5M2 weights. By default it flags NaNs, infinities and all-zero tensors. For intentionally zero-initialized weights, `--allow-zero` keeps the zero count and excludes zero-only findings.

**Check coverage on quantized models.** For example, on llama.cpp's Stories15M Q4_0 checkpoint, only 13 of 57 tensors are supported floats. The other 44 account for 18,335,232 skipped bytes. The default audit can pass with `coverage: "partial"`. Use `--require-full` to fail when any weight bytes were skipped. Zero coverage and failed reads always fail the audit.

## Estimate GPU memory

```sh
./mri vram ./checkpoint/ --ctx 32768 --batch 2 --json
```

The estimate includes stored weights, a full-attention KV cache for each sequence and an allowance of 10% of weights plus 256 MiB. Runtime overhead, hybrid attention, sliding windows and offloading can change actual usage. Keep `config.json` beside Safetensors weights. If dimensions are missing, MRI reports `kv_cache_known: false` and returns null for cache sizes and totals.

## Use in scripts

Run `./mri <command> --help` for command options. With `--json`, parse stdout even on failure. Look for an `error` message, `issues` on a layout report or `findings` on an audit.

| Exit | Meaning on main |
| --- | --- |
| 0 | Command completed and requested checks passed |
| 1 | Invalid arguments or a file or directory could not be opened |
| 2 | Invalid checkpoint, failed audit, or failed `--check` condition |

By default `diff` and `scan` produce reports. Add `--check` to fail on structural changes for `diff`, or invalid files and empty inventories for `scan`.

[Upstream compatibility and timings](bench/README.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
