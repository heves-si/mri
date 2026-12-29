#!/usr/bin/env bash
# Use Hugging Face's own benchmark inputs and llama.cpp's test checkpoint.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$root:$PATH"
sf=$(cd "${1:?Pass the safetensors v0.8.0 checkout}" && pwd)
llama=$(cd "${2:?Pass the llama.cpp checkout}" && pwd)
result=${3:-"$PWD/results"}
mkdir -p "$result"
result=$(cd "$result" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
python -m pytest -q -c /dev/null "$sf/bindings/python/tests/test_simple.py"
python -m pytest -q -c /dev/null --basetemp=gguf-data \
  "$llama/gguf-py/tests/test_gguf_reader_validation.py" "$llama/gguf-py/tests/test_gguf_writer.py"
python -m pytest -q -c /dev/null "$sf/bindings/python/benches/test_pt.py" \
  -k 'test_pt_sf_load_cpu or test_pt_pt_load_cpu' --benchmark-min-rounds=5 --benchmark-max-time=1
python - "$sf" <<'PY'
import runpy
import sys
from safetensors.torch import save_file
bench = runpy.run_path(sys.argv[1] + "/bindings/python/benches/test_pt.py")
save_file(bench["create_gpt2"](12), "gpt2.safetensors")
save_file(bench["create_lora"](500), "lora.safetensors")
PY
curl -fsSL --retry 2 -o stories15M-q4_0.gguf \
    https://huggingface.co/ggml-org-dev/stories15M/resolve/main/stories15M-q4_0.gguf
python - <<'PY'
import hashlib
from pathlib import Path
# tests/CMakeLists.txt in the pinned llama.cpp tree.
sha = hashlib.sha256(Path("stories15M-q4_0.gguf").read_bytes()).hexdigest()
if sha != "66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739":
    raise SystemExit("Unexpected Stories15M checkpoint")
PY
python "$root/bench/compare.py" "$sf/safetensors/src/tensor.rs" . "$llama/models"

python "$root/bench/compare.py" --audit gpt2.safetensors lora.safetensors

for model in gpt2 lora; do
    hyperfine --shell=none --warmup 2 --runs 15 --export-json "$result/$model.json" \
        "mri inspect $model.safetensors --tensors --json" \
        "python -c 'from safetensors import safe_open; import json; f=safe_open(\"$model.safetensors\",framework=\"numpy\"); print(json.dumps({k:[t.get_dtype(),t.get_shape()] for k in f.keys() for t in [f.get_slice(k)]}))'"
done
hyperfine --shell=none --warmup 2 --runs 15 --export-json "$result/stories.json" \
    'mri inspect stories15M-q4_0.gguf --tensors --json' \
    'llama-gguf stories15M-q4_0.gguf r n' \
    'gguf-dump stories15M-q4_0.gguf --json'
