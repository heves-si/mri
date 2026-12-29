#!/usr/bin/env python3
"""
Generates verified, zero-clipping 2x Retina PNG assets for `mri`:
  1. docs/assets/demo.png       — Real verbatim stdout captured live from `./mri` rendered in SF Mono
  2. docs/assets/benchmarks.png — Real matplotlib 2-panel chart from verified benchmark receipts
"""
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MRI = os.path.join(REPO, "mri")
ASSETS = os.path.join(REPO, "docs", "assets")
os.makedirs(ASSETS, exist_ok=True)

QWEN_DIR = "/Users/francostratta/.cache/huggingface/hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"
LORA_FILE = "/Volumes/WD_BLACK/heves_website/models/heves-blood-1.7b/checkpoints/v2/adapter_sft/adapters.safetensors"


def run_mri(*args, replace_map=None):
    out = subprocess.check_output([MRI, *args], text=True)
    if replace_map:
        for k, v in replace_map.items():
            out = out.replace(k, v)
    return out.rstrip("\n")


def generate_terminal_screenshot():
    out1 = run_mri("inspect", QWEN_DIR, replace_map={QWEN_DIR: "./Qwen3-4B-Instruct-2507-4bit"})
    out2 = run_mri("audit", LORA_FILE, replace_map={LORA_FILE: "./v2/adapters.safetensors"})
    out3 = run_mri("vram", QWEN_DIR, "--ctx", "32768", replace_map={QWEN_DIR: "./Qwen3-4B-Instruct-2507-4bit"})

    # Keep the exact verbatim output of inspect + audit + vram (compactly stacked)
    sections = [
        ("$ mri inspect ./Qwen3-4B-Instruct-2507-4bit", out1),
        ("$ mri audit ./v2/adapters.safetensors", out2),
        ("$ mri vram ./Qwen3-4B-Instruct-2507-4bit --ctx 32768", out3),
    ]

    lines = []
    for idx, (cmd, body) in enumerate(sections):
        if idx > 0:
            lines.append(("blank", ""))
        lines.append(("cmd", cmd))
        for ln in body.splitlines():
            lines.append(("out", ln))

    font_path = "/System/Library/Fonts/SFNSMono.ttf"
    if not os.path.exists(font_path):
        font_path = "/System/Library/Fonts/Menlo.ttc"
    font = ImageFont.truetype(font_path, 24)
    title_font = ImageFont.truetype(font_path, 20)

    # Measure exact monospace cell width & line height
    dummy = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), "M", font=font)
    char_w = bbox[2] - bbox[0]
    line_h = 33
    max_cols = max((len(t) for _, t in lines), default=80)

    pad_x = 44
    pad_top = 86
    pad_bot = 36
    w = max(1440, int(max_cols * char_w + pad_x * 2 + 40))
    h = pad_top + len(lines) * line_h + pad_bot

    bg = (13, 17, 23)        # #0D1117
    bar_bg = (22, 27, 34)    # #161B22
    border = (48, 54, 61)    # #30363D

    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)

    # Outer border + titlebar
    d.rounded_rectangle([1, 1, w - 2, h - 2], radius=20, fill=bg, outline=border, width=2)
    d.rectangle([2, 2, w - 3, 60], fill=bar_bg)
    d.line([(2, 60), (w - 3, 60)], fill=border, width=2)

    # Traffic lights
    for cx, col in [(34, (255, 95, 86)), (64, (255, 189, 46)), (94, (39, 201, 63))]:
        d.ellipse([cx - 9, 21, cx + 9, 39], fill=col)

    title = "mri v0.2.0 — live terminal output (Apple M3 Pro)"
    tb = d.textbbox((0, 0), title, font=title_font)
    d.text(((w - (tb[2] - tb[0])) // 2, 18), title, font=title_font, fill=(139, 148, 158))

    y = pad_top
    for kind, text in lines:
        if kind == "blank":
            y += line_h // 2
            continue
        if kind == "cmd":
            # Highlight prompt '$' in crimson, command in bright white
            d.text((pad_x, y), "$", font=font, fill=(244, 63, 94))
            d.text((pad_x + char_w * 2, y), text[2:], font=font, fill=(248, 250, 252))
        else:
            color = (203, 213, 225)
            if "Integrity    : OK" in text or "Health          : CLEAN" in text:
                color = (52, 211, 153)
            elif text.startswith("mri —") or text.startswith("Weight Health Audit") or text.startswith("VRAM Estimate"):
                color = (125, 211, 252)
            elif text.startswith("Dtype Breakdown:") or text.startswith("Hardware Fit"):
                color = (251, 191, 36)
            elif ": FIT" in text:
                color = (167, 243, 208)
            d.text((pad_x, y), text, font=font, fill=color)
        y += line_h

    out_path = os.path.join(ASSETS, "demo.png")
    img.save(out_path, optimize=True)
    print(f"Wrote {out_path} ({w}x{h})")


def generate_benchmark_chart():
    plt.rcParams.update({
        "figure.facecolor": "#0D1117",
        "axes.facecolor": "#0D1117",
        "axes.edgecolor": "#30363D",
        "axes.labelcolor": "#E2E8F0",
        "text.color": "#E2E8F0",
        "xtick.color": "#94A3B8",
        "ytick.color": "#E2E8F0",
        "font.family": "monospace",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=200)
    fig.patch.set_facecolor("#0D1117")

    # Panel 1: 512 MiB F16 Full-Payload Audit (GiB/s — higher is better)
    labels1 = [
        "Python\nsafetensors+numpy",
        "clang -O3 C\n(1T SWAR)",
        "mri audit\n(Blood SWAR)",
    ]
    vals1 = [0.7, 8.1, 28.1]
    colors1 = ["#334155", "#475569", "#E11D48"]
    bars1 = ax1.barh(labels1, vals1, color=colors1, height=0.52, edgecolor="#1E293B", linewidth=1)
    ax1.set_xlim(0, 39)
    ax1.set_xlabel("Throughput (GiB/s — higher is better)", fontsize=10, labelpad=8)
    ax1.set_title("512 MiB F16 NaN/Inf/Zero Audit\n(268M weights · 0 unsafe)", fontsize=11.5, fontweight="bold", pad=12, color="#F8FAFC")
    ax1.grid(axis="x", color="#21262D", linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    notes1 = ["0.7 GiB/s (40.0x slower)", "8.1 GiB/s (3.45x slower)", "28.1 GiB/s (17.8 ms)"]
    for bar, note, is_best in zip(bars1, notes1, [False, False, True]):
        ax1.text(
            bar.get_width() + 0.7,
            bar.get_y() + bar.get_height() / 2,
            note,
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold" if is_best else "normal",
            color="#FDA4AF" if is_best else "#CBD5E1",
        )

    # Panel 2: 20,000-Tensor MoE Header Verify (ms — lower is better)
    labels2 = [
        "Python\nsafetensors+numpy",
        "Python stdlib\n(struct+json)",
        "mri verify\n(Blood ThinLTO)",
    ]
    vals2 = [77.2, 35.4, 10.6]
    colors2 = ["#334155", "#475569", "#E11D48"]
    bars2 = ax2.barh(labels2, vals2, color=colors2, height=0.52, edgecolor="#1E293B", linewidth=1)
    ax2.set_xlim(0, 112)
    ax2.set_xlabel("Cold-start latency (ms — lower is better)", fontsize=10, labelpad=8)
    ax2.set_title("20,000-Tensor MoE Header Verify\n(2.16 MB JSON · cold spawn)", fontsize=11.5, fontweight="bold", pad=12, color="#F8FAFC")
    ax2.grid(axis="x", color="#21262D", linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    notes2 = ["77.2 ms (7.3x slower)", "35.4 ms (3.4x slower)", "10.6 ms (1.0x)"]
    for bar, note, is_best in zip(bars2, notes2, [False, False, True]):
        ax2.text(
            bar.get_width() + 1.8,
            bar.get_y() + bar.get_height() / 2,
            note,
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold" if is_best else "normal",
            color="#FDA4AF" if is_best else "#CBD5E1",
        )

    fig.suptitle(
        "mri v0.2.0 — Verified Benchmarks on Apple M3 Pro (./bench/benchmark.sh)",
        fontsize=13,
        fontweight="bold",
        color="#F8FAFC",
        y=1.02,
    )
    plt.tight_layout(w_pad=3.2)
    out_path = os.path.join(ASSETS, "benchmarks.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.35, facecolor="#0D1117")
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    generate_terminal_screenshot()
    generate_benchmark_chart()
