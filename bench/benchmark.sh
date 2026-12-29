#!/usr/bin/env bash
set -euo pipefail

# Reproducible benchmark suite for `mri`:
#   1. Cold-start inspect & verify on a real checkpoint (if path provided)
#   2. 20,000-tensor MoE Safetensors header verification (2.16 MB JSON)
#   3. 512 MiB F16 full-payload NaN / Inf / all-zero weight audit (268M weights)
#      vs hand-tuned `clang -O3 -mcpu=native` C and Python `safetensors + numpy`.
#
# Usage: ./bench/benchmark.sh [/path/to/model.safetensors] [runs=15]

TARGET="${1:-}"
RUNS="${2:-15}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MRI_BIN="$REPO_DIR/mri"

if [[ ! -x "$MRI_BIN" ]]; then
  echo "Building release ThinLTO binary..."
  (cd "$REPO_DIR" && blood build --release --lto=thin -o ./mri)
fi

python3 - "$MRI_BIN" "$TARGET" "$RUNS" <<'PY'
import json
import os
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time

mri_bin, target, runs = sys.argv[1], sys.argv[2], int(sys.argv[3])

def bench(cmd, n, warm=2):
    for _ in range(warm):
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts), sorted(ts)[int(0.95 * (len(ts) - 1))], min(ts)

print(f"mri binary size : {os.path.getsize(mri_bin) / 1024:.1f} KiB")
print(f"Trials per tool : {runs} (cold subprocess spawn, 2 warmups)\n")

if target and os.path.exists(target):
    sz = os.path.getsize(target) / (1024 ** 3) if os.path.isfile(target) else 0.0
    print(f"=== 1. Cold-Start Inspect & Verify ({target}{f', {sz:.2f} GiB' if sz else ''}) ===")
    m_ins = bench([mri_bin, "inspect", target], runs)
    m_ver = bench([mri_bin, "verify", target], runs)
    print(f"mri inspect                : median {m_ins[0]:6.2f} ms | p95 {m_ins[1]:6.2f} ms | min {m_ins[2]:6.2f} ms")
    print(f"mri verify                 : median {m_ver[0]:6.2f} ms | p95 {m_ver[1]:6.2f} ms | min {m_ver[2]:6.2f} ms")
    if os.path.isfile(target) and target.endswith(".safetensors"):
        py_s = "import json,struct,sys; f=open(sys.argv[1],'rb'); n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); print(len(h))"
        bp = bench([sys.executable, "-c", py_s, target], runs)
        print(f"python3 (struct+json)      : median {bp[0]:6.2f} ms | p95 {bp[1]:6.2f} ms | min {bp[2]:6.2f} ms  ({bp[0]/m_ins[0]:.1f}x slower)")
    print()

with tempfile.TemporaryDirectory() as td:
    # 2. 20,000-tensor MoE Safetensors header
    moe = os.path.join(td, "moe_20k.safetensors")
    hdr = {}
    off = 0
    for i in range(20000):
        hdr[f"model.layers.{i//256}.experts.{i%256}.gate_proj.weight"] = {
            "dtype": "BF16", "shape": [4, 4], "data_offsets": [off, off + 32]
        }
        off += 32
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    with open(moe, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(b"\x00" * off)

    print(f"=== 2. 20,000-Tensor MoE Header Verification ({len(hb)/1e6:.2f} MB JSON) ===")
    bm = bench([mri_bin, "verify", moe], runs)
    print(f"mri verify (Blood ThinLTO) : median {bm[0]:6.2f} ms | p95 {bm[1]:6.2f} ms | min {bm[2]:6.2f} ms  (1.00x)")
    bp = bench([sys.executable, "-c", "import json,struct,sys; f=open(sys.argv[1],'rb'); n=struct.unpack('<Q',f.read(8))[0]; h=json.loads(f.read(n)); assert len(h)==20000", moe], runs)
    print(f"python3 (struct+json)      : median {bp[0]:6.2f} ms | p95 {bp[1]:6.2f} ms | min {bp[2]:6.2f} ms  ({bp[0]/bm[0]:.1f}x slower)")
    has_st = subprocess.run([sys.executable, "-c", "import safetensors, numpy"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if has_st:
        bs = bench([sys.executable, "-c", "from safetensors import safe_open; import sys; f=safe_open(sys.argv[1], framework='numpy'); assert len(f.keys())==20000", moe], min(runs, 10))
        print(f"python3 (safetensors+np)   : median {bs[0]:6.2f} ms | p95 {bs[1]:6.2f} ms | min {bs[2]:6.2f} ms  ({bs[0]/bm[0]:.1f}x slower)")

    # 3. 512 MiB F16 Full-Payload NaN/Inf/Zero Weight Audit
    f16_path = os.path.join(td, "weights_512m_f16.safetensors")
    tb = 8 * 1024 * 1024
    hdr2 = {f"model.layers.{i}.mlp.weight": {"dtype": "F16", "shape": [2048, 2048], "data_offsets": [i*tb, (i+1)*tb]} for i in range(64)}
    hb2 = json.dumps(hdr2, separators=(",", ":")).encode()
    c1 = b"\x00\x3c" * (512 * 1024)
    with open(f16_path, "wb") as f:
        f.write(struct.pack("<Q", len(hb2)))
        f.write(hb2)
        for _ in range(512):
            f.write(c1)

    print(f"\n=== 3. 512 MiB F16 Full-Payload NaN/Inf/Zero Audit (268M weights) ===")
    am = bench([mri_bin, "audit", f16_path], runs)
    print(f"mri audit (Blood SWAR)     : median {am[0]:6.2f} ms | min {am[2]:6.2f} ms | {0.5/(am[0]/1000):5.1f} GiB/s  (1.00x)")

    if shutil.which("clang"):
        c_src = os.path.join(td, "audit_c.c")
        c_bin = os.path.join(td, "audit_c")
        with open(c_src, "w") as f:
            f.write(
                "#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n"
                "#include <fcntl.h>\n#include <unistd.h>\n#include <sys/stat.h>\n"
                "int main(int argc, char **argv) {\n"
                "  int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st);\n"
                "  uint64_t hlen = 0; pread(fd, &hlen, 8, 0); uint64_t off = 8 + hlen, rem = st.st_size - off;\n"
                "  uint8_t *buf = malloc(262144); uint64_t spec = 0, nz = 0;\n"
                "  const uint64_t em=0x7C007C007C007C00ULL, al=0x0400040004000400ULL, sm=0x8000800080008000ULL, mm=0x7FFF7FFF7FFF7FFFULL;\n"
                "  while (rem > 0) {\n"
                "    size_t tk = rem > 262144 ? 262144 : rem; ssize_t g = pread(fd, buf, tk, off);\n"
                "    if (g <= 0) break; const uint64_t *p = (const uint64_t*)buf;\n"
                "    for (size_t i = 0; i < (size_t)g/8; i++) { uint64_t w=p[i]; spec |= ((w&em)+al)&sm; nz |= w&mm; }\n"
                "    off += g; rem -= g;\n"
                "  }\n"
                "  printf(\"%llu %llu\\n\", (unsigned long long)spec, (unsigned long long)nz); free(buf); close(fd); return 0;\n"
                "}\n"
            )
        subprocess.run(["clang", "-O3", "-mcpu=native", c_src, "-o", c_bin], check=True)
        ac = bench([c_bin, f16_path], runs)
        print(f"clang -O3 -mcpu=native (1T): median {ac[0]:6.2f} ms | min {ac[2]:6.2f} ms | {0.5/(ac[0]/1000):5.1f} GiB/s  ({ac[0]/am[0]:.2f}x slower)")

    if has_st:
        py_a = os.path.join(td, "py_audit.py")
        with open(py_a, "w") as f:
            f.write(
                "import numpy as np, sys\nfrom safetensors import safe_open\n"
                "f = safe_open(sys.argv[1], framework='numpy')\nb = 0; z = 0\n"
                "for k in f.keys():\n  a = f.get_tensor(k)\n  b += int(np.isnan(a).any() or np.isinf(a).any())\n  z += int(not np.any(a))\nprint(b, z)\n"
            )
        ap = bench([sys.executable, py_a, f16_path], min(runs, 5), warm=1)
        print(f"python3 (safetensors+np)   : median {ap[0]:6.2f} ms | min {ap[2]:6.2f} ms | {0.5/(ap[0]/1000):5.1f} GiB/s  ({ap[0]/am[0]:.1f}x slower)")
PY
