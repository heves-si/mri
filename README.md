<div align="center">

<img src="docs/assets/mri.svg" alt="mri" width="220">

**A stupidly fast, zero-dependency scanner & 28 GiB/s SWAR weight auditor for LLM checkpoints — written in pure [Blood](https://blood-lang.org).**

[![CI](https://github.com/frannjs/mri/actions/workflows/ci.yml/badge.svg)](https://github.com/frannjs/mri/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/frannjs/mri?color=e11d48)](https://github.com/frannjs/mri/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Blood 0.0.26](https://img.shields.io/badge/blood-0.0.26-9f1239.svg)](.blood-version)
[![Zero Unsafe](https://img.shields.io/badge/unsafe-0-10b981.svg)](#why-blood)

[Install](#get-started) · [Commands](#commands) · [Benchmarks](#benchmarks) · [Examples](#examples) · [Why Blood](#why-blood) · [Architecture](#architecture)

<br>

<img src="docs/assets/demo.png" alt="mri live terminal output" width="760">

</div>

> [!NOTE]
> `mri` is built with **Blood [`0.0.26`](.blood-version)** (`0` `unsafe`, `0` C/FFI, `0` external dependencies, LLVM `-O3` + ThinLTO). Prebuilt binaries run anywhere on **macOS Apple Silicon**, **Linux x86-64**, and **Linux ARM64** with zero dependencies — no Python, no PyTorch, no Blood compiler required to run.

`mri` is `ffprobe` + a multi-core health scanner for AI model weights. Point it at any `.gguf` file, `.safetensors` shard, LoRA adapter, multi-shard Hugging Face directory, or your entire `~/.cache/huggingface/hub` — inspect headers in **~3 ms** (~0.5 ms compute above OS process spawn) and audit full multi-GB checkpoints for `NaN`, `Inf`, and dead all-zero tensors at **28.1 GiB/s (`31.0 GiB/s` peak)** without booting Python or loading gigabytes into RAM.

- **Single ~780 KiB native binary.** Compiles straight to native machine code via Blood's LLVM `-O3` + ThinLTO backend with zero runtime dependencies and zero `unsafe`.
- **28.1 GiB/s parallel SWAR weight auditor (`mri audit`).** Scans every `BF16`, `F16`, `F32`, `F64`, `F8_E5M2`, and `F8_E4M3` tensor across all CPU cores using branchless 64-bit bit-parallel SWAR kernels (8× ILP unrolled) and L2-resident 256 KiB streaming buffers — **40.0× faster** than Python `safetensors + numpy` and **3.45× faster** than single-threaded `clang -O3 -mcpu=native` C, with ~3 MiB constant working buffers even on 70B+ checkpoints.
- **Sub-millisecond header parsing.** Single-pass Safetensors & GGUF v2/v3 header `pread` with stack dtype counters and an `O(N)` zero-allocation overlap fast path: **3.1 ms** cold-start on a 2.11 GiB Qwen3-4B shard (`904` tensors) and **10.6 ms** on a **20,000-tensor MoE header** (`7.3×` faster than Python `safetensors`).
- **Parallel cache scanner (`mri scan`).** Walks `~/.cache/huggingface/hub` or checkpoint directories and inspects every `.gguf` and `.safetensors` file concurrently across all CPU cores.
- **Unified format & MLX/LoRA intelligence.** Supports GGUF v2/v3 (13 KV types, 30+ GGML blocks), Safetensors, PEFT/MLX LoRA rank detection, multi-shard `model.safetensors.index.json`, explicit `head_dim` GQA KV-cache VRAM (FP16 / Q8\_0 / Q4\_0), and **MLX packed `U32` 4-bit/8-bit parameter unpacking**.
- **Deep structural integrity checks.** Verifies magic bytes, header bounds, inverted offsets, payload truncation, exact dtype/block byte lengths, GGUF offset alignment, and overlapping tensor byte ranges.
- **100% deterministic tests.** All 12 native LLVM tests — including SWAR bit-kernel tests, `MemFs` multi-shard/CLI tests, and a `std.Tape` property-based parser fuzzer — run with `0` `blood lint` findings.

---

## Get started

### One-line install (macOS Apple Silicon, Linux x86-64, Linux ARM64)

```sh
curl -fsSL https://raw.githubusercontent.com/frannjs/mri/main/install.sh | sh
```

### Build from source (requires [Blood](https://blood-lang.org) `0.0.26`)

```sh
curl -fsSL https://blood-lang.org/install.sh | sh
export PATH="$HOME/.blood/bin:$PATH"

git clone https://github.com/frannjs/mri && cd mri
blood check .
blood lint .
blood test --engine native .
blood build --release --lto=thin -o ./mri
```

Or install into `/usr/local/bin`:

```sh
make install
```

| Platform | Prebuilt Release | Build from Source |
|---|---|---|
| macOS 15+ (Apple Silicon) | `mri-macos-arm64.tar.gz` | Xcode Command Line Tools |
| Linux x86-64 | `mri-linux-x86_64.tar.gz` | glibc 2.27+, Clang 16+ |
| Linux arm64 (Graviton / Jetson / RPi5) | `mri-linux-arm64.tar.gz` | glibc 2.27+, Clang 16+ |
| Windows 10/11 x86-64 | Build from source | Experimental Blood toolchain |

---

## Benchmarks

<div align="center">
<img src="docs/assets/benchmarks.png" alt="mri v0.2.0 verified benchmarks on Apple M3 Pro" width="860">
</div>

Measured live with [`bench/benchmark.sh`](bench/benchmark.sh) on **Apple M3 Pro (macOS, ARM64)** — cold subprocess spawns (`15` trials after `2` warmups), built with `blood build --release --lto=thin`:

### 1. Full-Payload Weight Health Audit (`512 MiB` F16, `268M` weights — `NaN` + `Inf` + dead tensors)

| Tool | Median | Min | Throughput | Relative | Safety / RAM |
|---|---:|---:|---:|---:|---|
| **`mri audit` (Blood 0.0.26 parallel SWAR, 256 KiB L2 slices)** | **`17.82 ms`** | **`16.13 ms`** | **`28.1 GiB/s`** (peak **`31.0`**) | **`1.0×`** | `0 unsafe`, ~3 MiB buffers |
| `clang -O3 -mcpu=native` C (single-threaded SWAR) | `61.48 ms` | `60.97 ms` | `8.1 GiB/s` | `3.45× slower` | C raw pointers |
| Python 3 `safetensors` + `numpy` | `713.61 ms` | `695.61 ms` | `0.7 GiB/s` | **`40.0× slower`** | No native BF16/FP8 |

### 2. DeepSeek-V3 / MoE-Scale Header Verification (`20,000` tensors, `2.16 MB` JSON header)

| Tool | Median | Min | Relative |
|---|---:|---:|---:|
| **`mri verify` (Blood ThinLTO, single-pass + `O(N)` overlap)** | **`10.56 ms`** | **`10.30 ms`** | **`1.0×`** |
| Python 3 stdlib (`struct` + `json`, parse only) | `35.44 ms` | `31.32 ms` | `3.4× slower` |
| Python 3 `safetensors` + `numpy` (`safe_open`) | `77.15 ms` | `76.44 ms` | **`7.3× slower`** |

### 3. Cold-Start Real Checkpoint (`2.11 GiB` Qwen3-4B shard, `904` tensors)

| Tool | Median | Min | Notes |
|---|---:|---:|---|
| Empty `clang -O3` C binary (`int main(){return 0;}`) | `1.97 ms` | `1.73 ms` | macOS `posix_spawn` + dyld floor |
| **`mri verify` (Blood ThinLTO)** | **`3.13 ms`** | **`2.91 ms`** | **~1 ms actual compute** |
| **`mri inspect` (Blood ThinLTO + `config.json`)** | **`3.33 ms`** | **`2.95 ms`** | **~1 ms actual compute** |
| Python 3 stdlib (`struct` + `json`, parse only) | `18.69 ms` | `18.27 ms` | `5.6× slower` |
| Python 3 `safetensors` + `numpy` | `54.57 ms` | `54.17 ms` | `16.4× slower` |
| Python 3 `safetensors` + `torch` (typical) | `~400–1200 ms` | — | `>120× slower` |

Reproduce all three benchmarks on your machine:

```sh
./bench/benchmark.sh /path/to/model.safetensors 15
```

### Honest Trade-offs & Scope

- **vs multi-threaded `mmap` C / Rust:** A hand-written multi-threaded C or Rust `mmap` scanner (`unsafe` in Rust because external file truncation raises `SIGBUS`) avoids kernel-to-user `pread` copies and can push even higher on RAM-cached files. `mri audit` deliberately uses safe bounded `pread` (`0 unsafe`, `0 SIGBUS`) with 256 KiB per-core L2-resident buffers and still hits **28.1 GiB/s** (`31.0 GiB/s` peak) — faster than every PCIe Gen4/Gen5 NVMe SSD on the market.
- **Single-file cold-start floor:** On small headers (<200 KiB), any native binary in C, Rust, Zig, or Blood hits the same ~2–3 ms OS process-spawn floor.
- **Quantized GGUF blocks in `audit`:** `mri audit` scans uncompressed float tensors (`BF16`, `F16`, `F32`, `F64`, `F8_E5M2`, `F8_E4M3`) and skips integer/block-quantized tensors (`Q4_K`, `Q8_0`, `U32`).

---

## Commands

Every inspection command accepts either a **single file** (`.gguf` or `.safetensors`) or a **Hugging Face model directory** (containing `model.safetensors.index.json`, `*.safetensors`, or `*.gguf`, plus optional `config.json`).

| Command | Description | Flags |
|---|---|---|
| `mri inspect <path>` | Architecture, effective params, bits-per-weight, dtype breakdown, integrity | `--tensors`, `--all`, `--filter SUBSTR`, `--json` |
| `mri verify <path>` | Fast header, bounds, alignment, byte-length & overlap verification | `--json` |
| `mri audit <path>` | Parallel SWAR full-payload scan for `NaN`, `Inf` & dead all-zero tensors | `--json` |
| `mri scan <dir>` | Parallel recursive inventory of all `.gguf` & `.safetensors` files under `<dir>` | `--json` |
| `mri vram <path>` | Exact GQA KV-cache (FP16 / Q8\_0 / Q4\_0) & hardware fit table | `--ctx N` (default `8192`), `--batch N` (default `1`), `--json` |
| `mri diff <a> <b>` | Structural tensor diff (added, removed, dtype, shape) across two checkpoints | `--all`, `--json` |
| `mri meta <path>` | Print GGUF KV metadata or Safetensors `__metadata__` | `--filter SUBSTR`, `--json` |

### Exit Codes

| Code | Meaning |
| :---: | :--- |
| `0` | Success (integrity verified OK / weight audit clean) |
| `1` | CLI usage error or unreadable path |
| `2` | Failure (`verify`/`inspect` found structural corruption, or `audit` found `NaN`/`Inf`/dead tensors) |

---

## Examples

### Scan your entire Hugging Face cache in parallel

```sh
mri scan ~/.cache/huggingface/hub
```

```text
mri scan — /Users/you/.cache/huggingface/hub (4 weight files, 5.42 GiB total, 4/4 OK)

  OK   828.38 MiB  1.54B    4.50 bpw   qwen2                  .../Qwen2.5-Coder-1.5B-Instruct-4bit/.../model.safetensors
  OK   923.23 MiB  1.72B    4.50 bpw   qwen3                  .../Qwen3-1.7B-4bit/.../model.safetensors
  OK   2.10 GiB    4.02B    4.50 bpw   qwen3                  .../Qwen3-4B-Instruct-2507-4bit/.../model.safetensors
  OK   1.60 GiB    2.21B    6.22 bpw   qwen3_5                .../Qwen3.5-2B-4bit/.../model.safetensors
```

### Filter tensors & diff LoRA checkpoints

```sh
mri inspect ./Qwen3-4B-Instruct-2507-4bit --filter layers.0.self_attn.q_proj
mri diff ./v1/adapters.safetensors ./v2/adapters.safetensors
```

```text
Checkpoint Diff
  A: ./v1/adapters.safetensors (17.43M params, 66.54 MiB)
  B: ./v2/adapters.safetensors (34.86M params, 133.04 MiB)
  Unchanged: 0 | Added: 0 | Removed: 0 | Changed: 392

Changed tensors:
  ~ model.layers.0.mlp.down_proj.lora_a [shape]: F32 [6144, 16] -> F32 [6144, 32]
  ~ model.layers.0.mlp.down_proj.lora_b [shape]: F32 [16, 2048] -> F32 [32, 2048]
  ... and 372 more (pass --all)
```

### Pipe `--json` into CI & `jq`

```sh
mri verify ./model-q4_k_m.gguf
mri audit ./checkpoint.safetensors --json | jq '{clean, nans: .total_nans, zeros: .zero_tensors}'
mri inspect ./Qwen3-4B-Instruct-2507-4bit --json | jq '{arch: .architecture, params: .total_params, bpw: .bits_per_weight}'
mri vram ./model.gguf --ctx 65536 --json | jq '.total_q8_bytes'
mri meta ./model.gguf --filter rope --json
```

---

## What `mri verify` checks

| Integrity Check | Safetensors | GGUF v2/v3 |
|---|:---:|:---:|
| Magic bytes & format version (`GGUF` v2/v3, 8-byte header length) | Yes | Yes |
| Guard against oversized / corrupt header allocation (>128 MiB / >1M tensors) | Yes | Yes |
| Exact file-bounds check (catches truncated downloads) | Yes | Yes |
| Inverted offset check (`byte_end < byte_start`) | Yes | Yes |
| Exact dtype / GGML quantization block byte-length validation (30+ types) | Yes | Yes |
| Data section & per-tensor alignment check (`general.alignment`, default 32 B) | — | Yes |
| `O(N)` fast-path **overlapping tensor byte-range** detection | Yes | Yes |

---

## Why Blood

`mri` is written from scratch in pure [Blood](https://blood-lang.org) with **zero `unsafe`**, **zero C/FFI**, and **zero `blood lint` findings**:

### 1. Branchless 8×-ILP SWAR `NaN`/`Inf` detection (zero float conversions)

Every `u64` holds 4 `BF16` weights. Adding `0x0080` to `(w & 0x7F80)` carries into bit 15 (`0x8000`) **if and only if** all 8 exponent bits are `1` (`NaN` or `Inf`) — with zero cross-lane carry and four independent accumulator chains per 64-byte cache line:

```rust
let exp_mask: u64  = 0x7F80_7F80_7F80_7F80u64
let add_lsb: u64   = 0x0080_0080_0080_0080u64
let sign_mask: u64 = 0x8000_8000_8000_8000u64

while i + 64 <= n {
    let w0 = std.bytes.load_u64_le(buf, i)
    let w1 = std.bytes.load_u64_le(buf, i + 8)
    let w2 = std.bytes.load_u64_le(buf, i + 16)
    let w3 = std.bytes.load_u64_le(buf, i + 24)
    let w4 = std.bytes.load_u64_le(buf, i + 32)
    let w5 = std.bytes.load_u64_le(buf, i + 40)
    let w6 = std.bytes.load_u64_le(buf, i + 48)
    let w7 = std.bytes.load_u64_le(buf, i + 56)
    s0 |= ((w0 & exp_mask) + add_lsb) | ((w4 & exp_mask) + add_lsb)
    s1 |= ((w1 & exp_mask) + add_lsb) | ((w5 & exp_mask) + add_lsb)
    s2 |= ((w2 & exp_mask) + add_lsb) | ((w6 & exp_mask) + add_lsb)
    s3 |= ((w3 & exp_mask) + add_lsb) | ((w7 & exp_mask) + add_lsb)
    nz0 |= (w0 | w1 | w2 | w3)
    nz1 |= (w4 | w5 | w6 | w7)
    i += 64
}
```

### 2. Linear file descriptors + capability-typed effects (`MemFs`)

Forgetting to close a file descriptor is a **compile-time error** in Blood, and because every I/O function declares `needs { std.sys.Fs, std.sys.Stdio }`, the entire CLI and multi-shard loader are tested deterministically in memory:

```rust
test "safetensors catches truncated payload and byte-length mismatch" {
    let hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[4,4],\"data_offsets\":[0,64]}}"
    let truncated = make_safetensors_bytes(hdr, 32)
    provide { std.sys.MemFs, std.sys.Stdio.Capture } {
        std.sys.Fs.write("/bad.safetensors", truncated)?
        let code = run_cli(["verify", "/bad.safetensors"])
        assert code == 2u8
        assert std.sys.Stdio.Capture.stdout_text()?.contains("FAIL")
    }
}
```

### 3. Built-in property-based parser fuzzing (`std.Tape`)

```rust
test "property: parsers never crash on arbitrary fuzzed bytes" (seed: u64, mut random: std.Tape) {
    let _ = seed
    let n = random.pick(96)
    let buf: Vec<u8> = []
    for _ in 0..n { buf.push(random.pick(256).to_u8()) }
    let _ = try parse_gguf_bytes("fuzz.gguf", n, buf.view_of())
    let _ = try parse_safetensors_header("fuzz.safetensors", n + 8, buf.view_of())
    assert true
}
```

---

## Architecture

```text
mri/
├── .blood-version                # Pinned Blood compiler release (0.0.26)
├── package.blood                 # Blood package manifest (v0.2.0, entry: mri.main)
├── main.blood                    # CLI router, lazy PoolTasks wiring, text/JSON formatters
├── audit.blood                   # Parallel 8x-ILP SWAR NaN/Inf/dead-tensor auditor (28.1 GiB/s)
├── scan.blood                    # Parallel recursive directory cache scanner (`mri scan`)
├── dir.blood                     # File & multi-shard HF directory dispatcher (index.json + scan)
├── safetensors.blood             # Single-pass Safetensors parser, stack dtype counters, O(N) overlap
├── gguf.blood                    # Full GGUF v2/v3 binary parser (13 KV types, 30+ GGML blocks)
├── vram.blood                    # GQA KV-cache estimator (FP16/Q8_0/Q4_0) & config.json reader
├── diff.blood                    # Structural checkpoint diff engine (text + JSON)
├── format.blood                  # Unaligned LE loads, JSON escaping, byte/param/bpw formatting
├── tests.blood                   # 12 native LLVM unit + SWAR + MemFs + std.Tape property tests
├── install.sh                    # Universal 1-line installer (macOS arm64, Linux x86_64/arm64)
├── bench/
│   ├── benchmark.sh              # Reproducible benchmark suite vs clang -O3 C & Python safetensors
│   └── gen_assets.py             # Generates verified live terminal screenshot & matplotlib chart
├── docs/assets/
│   ├── mri.svg                   # Minimalist vector logo
│   ├── demo.png                  # Real live terminal output screenshot (2x Retina)
│   └── benchmarks.png            # Matplotlib verified benchmark chart (2x Retina)
├── .github/workflows/
│   ├── ci.yml                    # Check, lint, native test & ThinLTO build CI
│   └── release.yml               # Automated multi-platform release builds + SHA256SUMS
└── Makefile                      # Build, test, lint & install targets
```

---

## License

MIT License — see [LICENSE](LICENSE). Built by **[heves](https://heves.si)**.
