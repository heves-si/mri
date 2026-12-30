# Upstream compatibility and benchmarks

Compatibility checks use [Safetensors v0.8.0](https://github.com/safetensors/safetensors/tree/v0.8.0) and [llama.cpp 2bbde6c](https://github.com/ggml-org/llama.cpp/tree/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d). Python and PyTorch are needed for comparisons only.

## Compatibility

MRI and the reference readers agreed on **55 upstream inputs** in the full suite (accepting 41 and rejecting 14), plus all **6 real checkpoints** in the head-to-head comparison below. For every accepted file, [compare.py](compare.py) verifies every tensor name, dtype and shape against `safe_open` or `GGUFReader`, and checks GGUF tensor byte lengths.

- 16 serialized cases from Hugging Face's [Rust tests](https://github.com/safetensors/safetensors/blob/v0.8.0/safetensors/src/tensor.rs).
- 11 files from llama.cpp's [reader validation](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/gguf-py/tests/test_gguf_reader_validation.py) and [writer tests](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/gguf-py/tests/test_gguf_writer.py).
- 6 files from Hugging Face's [Python tests](https://github.com/safetensors/safetensors/blob/v0.8.0/bindings/python/tests/test_simple.py), GPT-2 and LoRA benchmark fixtures, 19 llama.cpp vocabulary files and the [Stories15M Q4_0 checkpoint](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/tests/CMakeLists.txt).
- **Weight audit cross-check:** `compare.py --audit` matched PyTorch (`isnan`, `isinf`, `count_nonzero`) across all 1,160 tensors in GPT-2/LoRA and all **1,727 real float tensors** in SmolLM2-135M (272), Qwen3-4B 4-bit (651) and Qwen3.5-2B 4-bit (804).

CI runs the Rust test cases, llama.cpp reader/writer suites, 22 native unit/property tests and a binary zero-network seal check on every push. The upstream suites ran separately (18/18 Hugging Face Python tests passed; 9/9 non-quantizer llama.cpp tests passed, with 3 optional `ptq1_quantize_cli_roundtrip` tests failing inside llama.cpp before MRI ran due to two extra leading size-1 dimensions).

## Head-to-head against native tools

Measured on one Apple M3 Pro running macOS 26.6.2, Blood 0.0.26 release build (`--release --lto=full`, 893 KiB binary) and Hyperfine 2.0.0 (`--shell=none`, warm filesystem cache, output discarded). To remove execution-order bias, every multi-tool benchmark rotates tool order across repeated batches and pools all samples. [Full raw samples and peak RSS](results/competitors-m3-pro.json).

Before timing, every tool's output was checked to verify it printed every tensor name (and exact dtypes, shapes, element counts and byte counts for `stprobe`).

### Checkpoints used

| File | Model | Format | Size | Header | Tensors | SHA-256 / revision |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `smol.safetensors` | SmolLM2-135M-Instruct | Safetensors (BF16) | 256.6 MiB | 29.8 KiB | 272 | `5af571cb…` |
| `qwen.safetensors` | MLX Qwen3-4B-Instruct 4-bit | Safetensors (BF16+U32) | 2.11 GiB | 109.7 KiB | 904 | `mlx-community/Qwen3-4B-Instruct-2507-4bit` `50d4277` |
| `qwen35.safetensors` | MLX Qwen3.5-2B 4-bit | Safetensors (BF16+F32+U32) | 1.60 GiB | 119.8 KiB | 991 | `mlx-community/Qwen3.5-2B-4bit` `674aaa7` |
| `stories.gguf` | Stories15M Q4_0 | GGUF v3 | 18.2 MiB | 100 KiB | 57 | `66967fbe…` |
| `smol.gguf` | SmolLM2-135M Q4_K/Q5_0 | GGUF v3 (49k vocab) | 100.6 MiB | 1.70 MiB | 272 | `2e8040ce…` |
| `qwen25.gguf` | Qwen2.5-0.5B-Instruct Q4_0 | GGUF v3 (151k vocab) | 408.9 MiB | 5.67 MiB | 291 | `7671c0c3…` |
| `moe20k.safetensors` | Synthetic 20k-tensor MoE scale | Safetensors (BF16) | 3.1 MiB | 2.4 MiB | 20,000 | Generated for scale stress |
| `f32_512m.safetensors` | Synthetic 512 MiB clean F32 | Safetensors (F32) | 512.0 MiB | 5.3 KiB | 64 | Generated for F32 SIMD check |

### Safetensors: list all tensors (60 rotated runs each; 30 for 20k MoE)

| Model | **mri** (Blood) | [`stprobe` 0.2.3](https://github.com/Xyc2016/stprobe/releases/tag/v0.2.3) (Rust) | `apr` 0.83.1 (Rust) |
| --- | ---: | ---: | ---: |
| `smol.safetensors` (272) | **2.14 ms** (p95 2.65, 2.3 MiB) | 2.53 ms (p95 4.44, 2.6 MiB) | 8.88 ms (p95 18.00, 17.9 MiB) |
| `qwen.safetensors` (904) | **1.91 ms** (p95 2.29, 2.5 MiB) | 4.46 ms (p95 10.61, 3.3 MiB) | 8.84 ms (p95 10.37, 19.3 MiB) |
| `qwen35.safetensors` (991) | **2.31 ms** (p95 2.55, 2.5 MiB) | 5.51 ms (p95 6.29, 3.4 MiB) | 10.14 ms (p95 10.72, 19.4 MiB) |
| `moe20k.safetensors` (20,000) | **8.80 ms** (p95 9.46, 11.4 MiB) | 24.77 ms (p95 26.11, 27.0 MiB) | 57.02 ms (p95 59.60, 64.3 MiB) |

Commands: `mri inspect <file> --all`, `stprobe <file>`, `apr tensors --offline <file>`.

### GGUF: list all tensors (60 rotated runs each)

| Model | **mri** (Blood) | [`gguf-tools`](https://github.com/antirez/gguf-tools/tree/fdfafbe) (C) | `gguf-inspect` (Rust) | [`gguf-parser` v0.32.1](https://github.com/gpustack/gguf-parser-go) (Go) | `gguf-analyzer` 0.1.4 (Rust) | `apr` 0.83.1 (Rust) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stories.gguf` (57) | 2.15 ms (p95 3.06, 2.5 MiB) | **2.01 ms** (**p95 2.35**, **1.9 MiB**) | 4.42 ms (5.8 MiB) | 10.08 ms (14.6 MiB) | 6.97 ms (13.0 MiB) | 10.14 ms (19.1 MiB) |
| `smol.gguf` (272) | **2.27 ms** (**p95 2.55**, 3.7 MiB) | 2.48 ms (p95 3.48, **3.0 MiB**) | 7.80 ms (8.9 MiB) | 13.45 ms (16.4 MiB) | 12.92 ms (17.8 MiB) | 16.18 ms (23.0 MiB) |
| `qwen25.gguf` (291, 151k vocab) | **3.50 ms** (**p95 4.10**, 7.2 MiB) | 3.98 ms (p95 4.56, **6.5 MiB**) | 18.05 ms (22.0 MiB) | 20.80 ms (22.3 MiB) | 28.90 ms (39.5 MiB) | 33.12 ms (37.2 MiB) |

Commands: `mri inspect <file> --all`, `gguf-tools show <file>`, `gguf-inspect --tensors <file>`, `gguf-parser -m <file> --raw --json-pretty=false`, `gguf-analyzer tensors <file>`, `apr tensors --offline <file>`.

**Notes on trade-offs:** On the tiny 100 KiB header in `stories.gguf`, antirez's C `gguf-tools` edges MRI out by 0.14 ms and uses ~0.6–0.7 MiB less peak RSS across GGUF files. On real LLM headers with 49k–151k vocabularies (`smol.gguf`, `qwen25.gguf`), MRI wins on both median and p95 wall time while also verifying alignment, bounds, overlaps and GGML block sizes. `gguf-parser` and `apr` perform extra architecture analysis beyond tensor listing.

### Weight health audit (`NaN` / `Inf` / all-zero)

| Model | Bytes scanned | **mri audit** | Throughput | `apr validate --offline` (Rust) | Python + PyTorch (`safe_open`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `smol.safetensors` (full 100% BF16) | 269,030,016 B (256.6 MiB) | **9.51 ms** (p95 16.36, 4.6 MiB) | **26.4 GiB/s** | 186.40 ms (428.3 MiB, 19.6× slower) | 929.62 ms (548.5 MiB, 97.8× slower) |
| `qwen.safetensors` (partial BF16) | 251,784,192 B (240.1 MiB) | **7.83 ms** (p95 10.04, 4.9 MiB) | **29.9 GiB/s** | *(exits 5 on U32 weights)* | n/a |
| `qwen35.safetensors` (partial BF16+F32) | 781,510,848 B (745.3 MiB) | **17.75 ms** (p95 27.65, 5.2 MiB) | **41.0 GiB/s** | *(exits 5 on U32 weights)* | n/a |
| `f32_512m.safetensors` (full 100% F32) | 536,870,912 B (512.0 MiB) | **12.37 ms** (p95 21.19, 4.6 MiB) | **40.4 GiB/s** | n/a | n/a |
| `stories.gguf` (full 100%: 13 F32 + 44 Q4_0) | 18,350,208 B (17.5 MiB) | **2.9 ms** (6.5 MiB) | 5.9 GiB/s | 59.4 ms (116.9 MiB, 20.4x slower) | n/a |
| `smol.gguf` (full 100%: 61 F32 + 211 Q4_K/Q5_0) | 103,668,480 B (98.9 MiB) | **5.0 ms** (6.6 MiB) | **19.3 GiB/s** | 12.5 ms (22.1 MiB, 2.5x slower) | n/a |
| `qwen25.gguf` (full 100%: 121 F32 + 170 Q4_0/Q8_0) | 422,782,464 B (403.2 MiB) | **12.3 ms** (14.8 MiB) | **32.0 GiB/s** | 27.1 ms (36.3 MiB, 2.2x slower) | n/a |

Throughput divides scanned weight bytes by median end-to-end wall time (including process startup, header parse, I/O and JSON output). `mri audit` sorts tensors before slicing (`O(T log T)`), coalesces per-tensor worker results in registers and uses bounded 128 KiB `pread` worker buffers (no `mmap`) so truncated files return clean I/O errors instead of `SIGBUS`. `mri` and `apr validate` ran 30 rotated samples each on `smol.safetensors`; PyTorch ran 10 samples; `qwen` and `qwen35` ran 50 samples each; `f32_512m` ran 40 rotated samples.

### Buffered verification (`mri verify` vs `apr validate`)

`mri verify` stays on incremental buffered reads (no `mmap`) so incomplete downloads cannot fault. 30 rotated samples per tool:

| Model | **mri verify** | `apr validate --offline` |
| --- | ---: | ---: |
| `stories.gguf` | **2.18 ms** (4.3 MiB) | 67.93 ms (117.0 MiB, 31.1× slower) |
| `smol.gguf` | **2.63 ms** (4.3 MiB) | 14.73 ms (22.2 MiB, 5.6× slower) |
| `qwen25.gguf` | **4.64 ms** (12.3 MiB) | 30.29 ms (36.4 MiB, 6.5× slower) |

Note: `apr validate` runs additional model-contract checks beyond structural header verification.

## Upstream CLI & Python reference timings

Medians on the same M3 Pro (2 warmups, 15 runs, output discarded; raw samples linked):

| Upstream input | MRI tensor JSON | Other commands |
| --- | ---: | --- |
| [GPT-2, 160 tensors](results/gpt2.json) | 1.98 ms | Python + Safetensors `safe_open` 82.15 ms |
| [LoRA, 1,000 tensors](results/lora.json) | 3.66 ms | Python + Safetensors `safe_open` 85.85 ms |
| [Stories15M Q4_0, 57 tensors](results/stories.json) | 2.62 ms | `llama-gguf` 16.72 ms, `gguf-dump --json` 747.66 ms |

For an already-running Python process, Hugging Face's [pytest-benchmark suite](https://github.com/safetensors/safetensors/blob/v0.8.0/bindings/python/benches/test_pt.py) measured median CPU tensor load times with PyTorch 2.16.0: GPT-2 1.09 ms (`safetensors` default) / 98.10 ms (`torch.load`), LoRA 4.45 ms (`safetensors` default) / 31.64 ms (`torch.load`). Loading weights into a runtime is separate from inspecting a header.

## Reproduce

From the MRI repository, install [Hyperfine](https://github.com/sharkdp/hyperfine) and have CMake, a C++ compiler, Python 3.12 and the [pinned Blood compiler](../CONTRIBUTING.md) on `PATH`.

```sh
make build
work=$(mktemp -d)
git clone --depth 1 --branch v0.8.0 https://github.com/safetensors/safetensors.git "$work/st"
git init "$work/llama"
git -C "$work/llama" fetch --depth 1 https://github.com/ggml-org/llama.cpp.git 2bbde6cd123cb9e344cb7fe4f58746c7f28a204d
git -C "$work/llama" checkout --detach FETCH_HEAD
python3.12 -m venv "$work/venv"
. "$work/venv/bin/activate"
python -m pip install safetensors==0.8.0 pytest "$work/llama/gguf-py"

# Fast CI subset
python -m pytest -q -c /dev/null --basetemp="$work/gguf-data" \
  "$work/llama/gguf-py/tests/test_gguf_reader_validation.py" \
  "$work/llama/gguf-py/tests/test_gguf_writer.py"
python bench/compare.py "$work/st/safetensors/src/tensor.rs" "$work/gguf-data"

# Full upstream comparison
python -m pip install torch==2.16.0 pytest-benchmark==5.3.1
cmake -S "$work/llama" -B "$work/cpu" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DGGML_BLAS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build "$work/cpu" --target llama-gguf llama-quantize --parallel 6
export PATH="$work/cpu/bin:$PATH"
./bench/benchmark.sh "$work/st" "$work/llama" "$work/results"
```

To verify any local model against upstream readers or PyTorch:

```sh
python bench/compare.py path/to/model.gguf
python bench/compare.py --audit path/to/model.safetensors
```
