<div align="center">

<img src="docs/assets/logo.svg" alt="mri" width="220">

**877 KB zero-network GGUF & Safetensors inspector and 41 GiB/s weight auditor — written from scratch in pure [Blood](https://blood-lang.org).**

<p>
  <a href="https://github.com/heves-si/mri/stargazers"><img src="https://img.shields.io/github/stars/heves-si/mri?style=flat-square&color=E81728" alt="GitHub stars"></a>
  <a href="https://github.com/heves-si/mri/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/heves-si/mri/CI?style=flat-square&label=CI" alt="CI"></a>
  <a href="https://github.com/heves-si/mri/releases"><img src="https://img.shields.io/github/v/release/heves-si/mri?style=flat-square&color=E81728" alt="Release"></a>
  <a href=".blood-version"><img src="https://img.shields.io/badge/Blood-0.0.26-E81728?style=flat-square" alt="Blood 0.0.26"></a>
  <img src="https://img.shields.io/badge/binary-877_KB-111111?style=flat-square" alt="877 KB binary">
  <img src="https://img.shields.io/badge/unsafe-0-10b981?style=flat-square" alt="Zero unsafe">
  <img src="https://img.shields.io/badge/network-no_.Net_cap-111111?style=flat-square" alt="No network capability">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="MIT License"></a>
</p>

<p>
  <a href="#install"><b>Install</b></a> ·
  <a href="#how-fast-is-it"><b>Benchmarks</b></a> ·
  <a href="#check-a-download"><b>Verify</b></a> ·
  <a href="#find-a-tensor-or-compare-revisions"><b>Inspect &amp; Diff</b></a> ·
  <a href="#check-for-bad-training-values"><b>Audit</b></a> ·
  <a href="#estimate-gpu-memory"><b>VRAM</b></a> ·
  <a href="bench/README.md"><b>Full Methodology</b></a>
</p>

[**1.91 ms** on Qwen3-4B Safetensors · **3.50 ms** on Qwen2.5 GGUF (151k vocab) · **8.80 ms** on 20,000-tensor MoE · **41.0 GiB/s** float weight audit](bench/README.md#head-to-head-against-native-tools)

<p>
  <sub>If you like fast, air-gapped ML tooling with zero Python overhead, drop a star ⭐</sub>
</p>

<br>

<img src="docs/assets/screenshot.jpg" alt="mri live terminal screenshot on macOS" width="800">

</div>

Check any GGUF, Safetensors or LoRA checkpoint before you load, upload or deploy it — in ~2 milliseconds. One **877 KB** native binary. No Python, no PyTorch, no GPU, no model runtime.

- **Compile-time air-gapped:** `mri.main` declares `needs { std.sys.Env, std.sys.Fs, std.sys.Stdio }` — no `.Net`, no `.Process`, `0 unsafe`. CI also asserts **0 network or exec symbols** (`socket`, `connect`, `posix_spawn`, `execve`, `system`) in the compiled binary. Safe for unreleased, proprietary weights.
- **Beats native C & Rust tools on real models:** **2.3× faster** than Rust `stprobe` on Qwen3/Qwen3.5 (and **2.8× faster** on 20,000-tensor MoE headers), faster than antirez's C `gguf-tools` on SmolLM2 & Qwen2.5 GGUF (both median and p95), and **41.0 GiB/s** parallel SIMD float auditing (**19.6× faster** than Rust `apr validate`, **97.8× faster** than PyTorch).
- **Verified against upstream readers:** agreed with Hugging Face `safetensors` and `llama.cpp` `GGUFReader` on 55 upstream conformance cases + 6 real checkpoints, and matched PyTorch across 2,887 real float tensors.

## Install

Downloads the [latest release](https://github.com/heves-si/mri/releases/latest), verifies its SHA-256 against the release manifest and installs to `~/.local/bin` (Apple Silicon macOS and Linux x86-64 / ARM64):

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

### Build `main` (0.3.0-dev) & try `mri demo`

The V2 benchmarks, 877 KB Full-LTO build and `mri demo` below are on `main`. Build with the pinned [Blood](https://blood-lang.org) compiler (`mri demo` runs entirely in memory — no model download needed):

```sh
git clone https://github.com/heves-si/mri.git && cd mri
curl -fsSL https://blood-lang.org/install.sh | sh -s -- --version "$(cat .blood-version)"
export PATH="$HOME/.blood/bin:$PATH"
make build
./mri demo
```

## How fast is it?

Fresh-process medians from rotated-order runs on an Apple M3 Pro (warm filesystem cache, 60 samples/tool for inspect, 30 for native audit/MoE, 10 for PyTorch; [all raw samples & methodology](bench/README.md#head-to-head-against-native-tools)):

| Workload & checkpoint | **mri** (Blood, 877 KB) | Closest native tool | Other tools tested |
| --- | ---: | --- | --- |
| **Safetensors list all** — Qwen3-4B 4-bit (904 tensors, 2.1 GiB) | **1.91 ms** (2.5 MiB) | `stprobe` (Rust) — 4.46 ms (2.34×) | `apr` (Rust) — 8.84 ms (4.64×) |
| **Safetensors list all** — Qwen3.5-2B 4-bit (991 tensors, 1.6 GiB) | **2.31 ms** (2.5 MiB) | `stprobe` (Rust) — 5.51 ms (2.38×) | `apr` (Rust) — 10.14 ms (4.38×) |
| **Safetensors 20k MoE scale** — 20,000-tensor MoE header | **8.80 ms** (11.4 MiB) | `stprobe` (Rust) — 24.77 ms (2.81×, 27 MiB) | `apr` (Rust) — 57.02 ms (6.48×, 64 MiB) |
| **GGUF list all** — Qwen2.5-0.5B Q4_0 (291 tensors, 5.7 MiB hdr / 151k vocab) | **3.50 ms** (p95 4.10, 7.2 MiB) | `gguf-tools` (C, antirez) — 3.98 ms (p95 4.56, 6.5 MiB) | `gguf-inspect` 18.1 ms · `gguf-parser` 20.8 ms · `gguf-analyzer` 28.9 ms · `apr` 33.1 ms |
| **GGUF list all** — SmolLM2-135M (272 tensors, 1.7 MiB hdr) | **2.27 ms** (p95 2.55, 3.7 MiB) | `gguf-tools` (C, antirez) — 2.48 ms (p95 3.48, 3.0 MiB) | `gguf-inspect` 7.80 ms · `gguf-analyzer` 12.9 ms · `gguf-parser` 13.5 ms · `apr` 16.2 ms |
| **Full BF16 weight audit** — SmolLM2-135M (257 MiB, 272 tensors) | **9.51 ms** (4.6 MiB, **26.4 GiB/s**) | `apr validate` (Rust) — 186.4 ms (428 MiB, 19.6×) | Python + PyTorch — 929.6 ms (548 MiB, 97.8×) |
| **BF16+F32 weight audit** — Qwen3.5-2B 4-bit (745 MiB scanned) | **17.75 ms** (5.2 MiB, **41.0 GiB/s**) | — | `apr validate` errors on MLX `U32` weights |
| **Full F32 weight audit** — 512 MiB F32 checkpoint (`u32x8` SIMD) | **12.37 ms** (4.6 MiB, **40.4 GiB/s**) | — | Bounded 128 KiB `pread` buffers (no `SIGBUS`) |

**Honest trade-offs:** On the tiny 100 KiB header in `stories.gguf` (57 tensors), antirez's C `gguf-tools` edges MRI out by 0.14 ms (`2.01 ms` vs `2.15 ms`) and uses ~0.6–0.7 MiB less peak RSS across GGUF files, while MRI also checks alignment, bounds, overlaps and GGML block sizes. On this Mac, `mri --version` alone takes ~1.6 ms min for OS process launch — listing 904 Safetensors tensors adds ~0.3 ms of compute. See [bench/README.md](bench/README.md) for all six models, `verify` timings and p95 numbers.

## Check a download

```sh
./mri verify ./checkpoint/
./mri scan ~/.cache/huggingface/hub --check --json > inventory.json
```

- **One model** — Pass a file or directory to `verify`. Checks tensor sizes, alignment, overlaps, bounds and `model.safetensors.index.json` shard coverage using buffered reads (no `mmap`, so truncated downloads cannot `SIGBUS`).
- **Several models** — `scan` walks a model cache recursively in parallel across all cores, skipping Git and cache internals.

A valid layout can still contain altered bytes. Compare the file SHA-256 against the publisher's digest when you need cryptographic integrity.

## Find a tensor or compare revisions

```sh
./mri ./model.gguf
./mri meta ./model.gguf --filter tokenizer
./mri inspect ./model.gguf --filter blk.0. --json | jq '.tensors[] | {name, dtype, shape, bytes}'
./mri diff ./before/ ./after/ --check --json > changes.json
```

`--filter` matches a substring. Text shows up to 30 matches by default (`--all` for every match); JSON returns every requested match. `diff` compares tensor names, shapes and dtypes.

## Check for bad training values

```sh
./mri audit ./checkpoint/ --require-full --allow-zero --json > audit.json
```

Scans `F16`, `BF16`, `F32`, `F64`, `F8_E4M3` and `F8_E5M2` weights across all CPU cores using 4×-unrolled SIMD unsigned-max kernels (`u16x16`, `u32x8`, `u8x32`) and bounded 128 KiB L1d-sized worker reads. Flags NaNs, infinities and all-zero tensors by default (`--allow-zero` keeps the zero count without flagging intentionally zeroed weights).

**Check coverage on quantized models.** On llama.cpp's Stories15M Q4_0 checkpoint, 13 of 57 tensors are supported floats and 44 quantized tensors (18,335,232 bytes) are skipped (`coverage: "partial"`). Pass `--require-full` to fail whenever any weight bytes are skipped. Zero coverage and read errors always fail.

## Estimate GPU memory

```sh
./mri vram ./checkpoint/ --ctx 32768 --batch 2 --json
```

Includes stored weights, full-attention KV cache per sequence and a working allowance of 10% of weights plus 256 MiB. Keep `config.json` beside Safetensors weights; if dimensions are missing, MRI reports `kv_cache_known: false` and returns `null` for cache sizes and totals.

## Use in scripts & CI

Run `./mri <command> --help` for options. With `--json`, parse stdout even on failure (`error`, `issues` or `findings`).

| Exit | Meaning on `main` |
| --- | --- |
| `0` | Command completed and requested checks passed |
| `1` | Invalid arguments or a file or directory could not be opened |
| `2` | Invalid checkpoint, failed audit, or failed `--check` condition |

<details>
<summary><b>Drop-in GitHub Actions checkpoint gate</b></summary>

```yaml
- name: Verify & audit model checkpoint before release
  run: |
    curl -fsSL https://raw.githubusercontent.com/heves-si/mri/main/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    mri verify ./artifacts/checkpoint/
    mri audit ./artifacts/checkpoint/ --require-full --json > audit.json
```

</details>

---

[Upstream compatibility & full benchmarks](bench/README.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE)
