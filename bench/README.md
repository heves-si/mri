# Upstream compatibility and timings

The comparison uses [Safetensors v0.8.0](https://github.com/safetensors/safetensors/tree/v0.8.0) and [llama.cpp 2bbde6c](https://github.com/ggml-org/llama.cpp/tree/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d). Python and PyTorch are needed for comparisons only.

## Compatibility

MRI and the reference readers agreed on **55 inputs** in the full run, accepting 41 and rejecting 14. For accepted files, [compare.py](compare.py) checks every tensor name, dtype and shape against `safe_open` or `GGUFReader`. It also compares GGUF tensor byte lengths. The full set includes these files.

- 16 serialized cases from Hugging Face's [Rust tests](https://github.com/safetensors/safetensors/blob/v0.8.0/safetensors/src/tensor.rs).
- 11 files from llama.cpp's [reader validation](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/gguf-py/tests/test_gguf_reader_validation.py) and [writer tests](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/gguf-py/tests/test_gguf_writer.py).
- Six files left by Hugging Face's [Python tests](https://github.com/safetensors/safetensors/blob/v0.8.0/bindings/python/tests/test_simple.py), the two benchmark files below, 19 llama.cpp vocabulary files and the [Stories15M Q4_0 test checkpoint](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/tests/CMakeLists.txt).

CI runs the first two groups on each change. The full run also compares the audit with PyTorch's `isnan`, `isinf` and `count_nonzero` on all 1,160 tensors in the GPT-2 and LoRA benchmark inputs. Hugging Face initializes these tensors to zero. MRI flagged all 1,160 by default and passed both files with `--allow-zero`. These inputs exercise intentional zeros, not nonfinite values.

The upstream projects' own suites ran separately. Hugging Face passed 18 Python tests and six CPU load benchmarks. llama.cpp passed nine tests, skipping three optional PTQ1_0 round trips. Running those three with `LLAMA_TEST_QUANTIZE_BIN` set to the matching CPU build failed inside llama.cpp, before MRI ran. The arrays read back had two extra leading dimensions of size one. MRI agreed with GGUFReader on the tensor inventories of the nine additional files. That comparison does not establish quantization correctness.

## Time to inspect from a terminal

Medians on one Apple M3 Pro running macOS 26.6.2, Blood 0.0.26 release build, Python 3.12.10 and Hyperfine 2.0.0. Each command ran twice to warm up, then 15 times as a fresh process with output discarded. Links include the exact commands and raw samples.

| Upstream input | MRI tensor JSON | Other commands |
| --- | ---: | --- |
| [GPT-2, 160 tensors](results/gpt2.json) | 1.98 ms | Python + Safetensors `safe_open` 82.15 ms |
| [LoRA, 1,000 tensors](results/lora.json) | 3.66 ms | Python + Safetensors `safe_open` 85.85 ms |
| [Stories15M Q4_0, 57 tensors](results/stories.json) | 2.62 ms | `llama-gguf` 16.72 ms, `gguf-dump --json` 747.66 ms |

The Safetensors command emits names, dtypes and shapes. Python startup and imports count toward the time. The GGUF tools do different work. `gguf-dump` includes extra metadata and [llama-gguf](https://github.com/ggml-org/llama.cpp/blob/2bbde6cd123cb9e344cb7fe4f58746c7f28a204d/examples/gguf/gguf.cpp) opens the model twice and loads tensor data. MRI reads headers for inspection. These samples measure command latency only.

For a running Python process, Hugging Face's [own pytest-benchmark suite](https://github.com/safetensors/safetensors/blob/v0.8.0/bindings/python/benches/test_pt.py) measured these median CPU load times with PyTorch 2.16.0. Loading tensors into a runtime is a separate task from inspecting a header.

| Input | Safetensors default | Safetensors pread | torch.load |
| --- | ---: | ---: | ---: |
| GPT-2 | 1.09 ms | 127.53 ms | 98.10 ms |
| LoRA | 4.45 ms | 32.16 ms | 31.64 ms |

## Native CLI and weight audit timings

[Raw wall times in milliseconds](results/native-m3-pro.csv) from [MRI a7fb4d1](https://github.com/heves-si/mri/commit/a7fb4d191e89eae0e0c7741a62311ac3446e0b8f) on the same M3 Pro. Hyperfine 2.0.0 ran each command in a fresh process with five warmups, a warm filesystem cache and output discarded.

| Operation | Median | 95th percentile | Data examined |
| --- | ---: | ---: | --- |
| MRI list all tensors | 2.50 ms | 3.01 ms | Qwen3 header |
| [stprobe 0.2.3](https://github.com/Xyc2016/stprobe/releases/tag/v0.2.3) list all tensors | 4.55 ms | 5.06 ms | Qwen3 header |
| MRI partial audit | 11.64 ms | 23.69 ms | 251,784,192 BF16 bytes, 20.2 GiB/s |
| MRI full audit | 17.40 ms | 21.99 ms | 548,090,880 F32 bytes, 29.3 GiB/s |

Both native tools listed all 904 tensors in the standalone [MLX Qwen3-4B 4-bit file](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/tree/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b). Names, shapes, dtypes, element counts and byte counts agreed. Text formatting differs. We ran 50 trials in each order and pooled the 100 samples per tool.

Each audit ran 50 times. Qwen3 has 651 BF16 tensors and 253 packed U32 tensors. MRI skipped the 2,011,136,000 packed bytes. The full audit used the zero-filled GPT-2 fixture from Hugging Face's CPU benchmark above. Throughput divides scanned bytes by median wall time. Disk speed, weight values and tensor layout can change the result.

To repeat, use the standalone Qwen3 file as `model.safetensors` in a directory without a sibling config. Use the same `create_gpt2(12)` and `save_file` calls as [benchmark.sh](benchmark.sh) for `gpt2.safetensors`. Place both binaries in that directory.

```sh
hyperfine --shell=none --warmup 5 --runs 50 './mri inspect model.safetensors --all' './stprobe model.safetensors'
hyperfine --shell=none --warmup 5 --runs 50 './stprobe model.safetensors' './mri inspect model.safetensors --all'
hyperfine --shell=none --warmup 5 --runs 50 './mri audit model.safetensors --json'
hyperfine --shell=none --warmup 5 --runs 50 './mri audit gpt2.safetensors --allow-zero --require-full --json'
```

## Reproduce

From the MRI repository, install [Hyperfine](https://github.com/sharkdp/hyperfine) and have CMake, a C++ compiler, Python 3.12 and the [pinned Blood compiler](../CONTRIBUTING.md) on PATH. The full run downloads source trees, PyTorch and a checksum-verified 19 MB checkpoint. Allow several GB of temporary space.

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

# Full comparison
python -m pip install torch==2.16.0 pytest-benchmark==5.3.1
cmake -S "$work/llama" -B "$work/cpu" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DGGML_BLAS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build "$work/cpu" --target llama-gguf llama-quantize --parallel 6
export PATH="$work/cpu/bin:$PATH"
./bench/benchmark.sh "$work/st" "$work/llama" "$work/results"
```

To check a local file, run `python bench/compare.py path/to/model.gguf` or `python bench/compare.py --audit path/to/model.safetensors`. The PyTorch comparison supports F16, BF16, F32 and F64. To reproduce the separate optional quantizer tests, run the following in the same shell.

```sh
LLAMA_TEST_QUANTIZE_BIN="$work/cpu/bin/llama-quantize" python -m pytest -q -c /dev/null \
  --basetemp="$work/quantized" "$work/llama/gguf-py/tests/test_gguf_writer.py" -k ptq1_quantize_cli_roundtrip
python bench/compare.py "$work/quantized"
```
