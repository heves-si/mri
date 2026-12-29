"""Compare MRI output with upstream readers on upstream files. No generated test cases."""
import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import tempfile

from gguf import GGUFReader
from safetensors import SafetensorError, safe_open

MRI = Path(__file__).resolve().parents[1] / "mri"


def inventory(path):
    if path.suffix == ".gguf":
        return {t.name: (t.tensor_type.name, t.shape.tolist(), t.n_bytes)
                for t in GGUFReader(path).tensors}
    with safe_open(path, framework="numpy") as f:
        return {name: (t.get_dtype(), t.get_shape(), None)
                for name in f.keys() for t in [f.get_slice(name)]}


def compare(path):
    try:
        expected = inventory(path)
    except (ValueError, KeyError, SafetensorError):
        expected = None
    proc = subprocess.run([MRI, "inspect", path, "--all", "--json"], capture_output=True)
    data = json.loads(proc.stdout)
    if proc.returncode != (2 if expected is None else 0):
        raise SystemExit(f"{path}: upstream accepted={expected is not None}, "
                         f"mri exit {proc.returncode}, {data.get('error', data.get('issues'))}")
    if expected is None:
        return False
    if len(expected) != data["tensor_count"] or len(expected) != len(data["tensors"]):
        raise SystemExit(f"{path}: tensor count mismatch")
    for tensor in data["tensors"]:
        name = tensor["name"]
        dtype, shape, size = expected.pop(name)
        if (tensor["dtype"], tensor["shape"]) != (dtype, shape) or (
                size is not None and size != tensor["bytes"]):
            raise SystemExit(f"{path}: {name} expected {dtype} {shape} {size}, got {tensor}")
    return True


def check(paths):
    if not paths:
        raise SystemExit("No upstream inputs found")
    accepted = sum(compare(p) for p in paths)
    print(f"Matched readers on {len(paths)} files ({accepted} valid, {len(paths)-accepted} invalid)")


def compare_audit(path):
    import torch

    findings = {}
    count = 0
    with safe_open(path, framework="pt") as f:
        for name in f.keys():
            if f.get_slice(name).get_dtype() not in {"F16", "BF16", "F32", "F64"}:
                continue
            t = f.get_tensor(name)
            if not t.numel():
                continue
            count += 1
            nan = torch.isnan(t).sum().item()
            inf = torch.isinf(t).sum().item()
            zero = torch.count_nonzero(t).item() == 0
            if nan or inf or zero:
                findings[name] = (nan, inf, zero)
    for flags in ([], ["--allow-zero"]):
        expected = {k: v for k, v in findings.items() if not flags or not v[2]}
        proc = subprocess.run([MRI, "audit", path, "--json", *flags], capture_output=True)
        data = json.loads(proc.stdout)
        actual = {f["name"]: (f["nan"], f["inf"], f["all_zero"]) for f in data["findings"]}
        if (actual != expected or data["float_tensors"] != count or data["io_errors"]
                or data["zero_tensors"] != sum(v[2] for v in findings.values())
                or proc.returncode != (2 if expected or not count else 0)
                or data["clean"] != (proc.returncode == 0)):
            raise SystemExit(f"{path}: audit disagrees with PyTorch ({flags})")
    print(f"Matched PyTorch on {count} float tensors in {path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="compare F16/BF16/F32/F64 Safetensors files with PyTorch")
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    for source in args.sources:
        if args.audit:
            compare_audit(source)
            continue
        if source.name == "tensor.rs":
            # Use the byte literals from the pinned Rust tests verbatim. Each
            # literal is also parsed by the released Safetensors library.
            blobs = re.findall(r'^        let serialized = (b".*?");', source.read_text(), re.M)
            if len(blobs) != 16:
                raise SystemExit(f"Unexpected Safetensors test revision ({len(blobs)} cases)")
            with tempfile.TemporaryDirectory() as tmp:
                for i, blob in enumerate(blobs):
                    (Path(tmp) / f"{i}.safetensors").write_bytes(ast.literal_eval(blob))
                check(list(Path(tmp).glob("*.safetensors")))
        elif source.is_dir():
            check([p for p in source.rglob("*") if p.suffix in {".gguf", ".safetensors"}])
        else:
            check([source])
