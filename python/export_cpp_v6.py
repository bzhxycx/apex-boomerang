#!/usr/bin/env python3
"""Quantize a PyTorch BoomerangNetV6 (288->256, 2-ResBlock) checkpoint into 15-bit BMP Unicode C++ weights."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch

from model_v6 import BoomerangNetV6


def pack_bytes_to_u8_unicode(raw: bytes) -> str:
    """Pack arbitrary raw bytes at 15 bits per BMP char U+3400..U+B3FF."""
    chars = []
    buf = 0
    bits = 0
    for b in raw:
        buf |= (b << bits)
        bits += 8
        while bits >= 15:
            chars.append(chr(0x3400 + (buf & 0x7FFF)))
            buf >>= 15
            bits -= 15
    if bits > 0:
        chars.append(chr(0x3400 + buf))
    return "".join(chars)


def pack_int8_to_u8_unicode(w_float: np.ndarray) -> tuple[str, np.ndarray]:
    scales = np.maximum(np.max(np.abs(w_float), axis=1), 1e-8) / 127.0
    q = (np.clip(np.rint(w_float / scales[:, None]), -127, 127).astype(np.int32) + 128).astype(np.uint8)
    return pack_bytes_to_u8_unicode(q.reshape(-1).tobytes()), scales.astype(np.float32)


def fmt_u8_string(name: str, text: str, chunk: int = 8192) -> str:
    parts = [f'u8"{text[i:i+chunk]}"' for i in range(0, len(text), chunk)]
    return f"static constexpr const char* {name}=\n" + "\n".join(parts) + ";\n"


def emit_weights_header_v6(ckpt_path: Path, out_hpp: Path) -> dict[str, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    net = BoomerangNetV6()
    net.load_state_dict(sd)
    net.eval()

    layers = [
        ("fc1", net.fc1),
        ("r1a", net.r1a),
        ("r1b", net.r1b),
        ("r2a", net.r2a),
        ("r2b", net.r2b),
        ("mv", net.move_head),
        ("ac", net.act_head),
        ("am", net.aim_head),
        ("ds", net.dash_head),
        ("vl", net.value_head),
    ]
    lns = [("ln1", net.ln1), ("ln2", net.ln2), ("ln3", net.ln3)]

    lines = ["#pragma once\nnamespace apex_weights {\n"]
    total_chars = 0
    f32_parts: list[np.ndarray] = []
    for nm, mod in layers:
        w = mod.weight.detach().cpu().numpy().astype(np.float32)
        b = mod.bias.detach().cpu().numpy().astype(np.float32)
        u8s, sc = pack_int8_to_u8_unicode(w)
        total_chars += len(u8s)
        lines.append(fmt_u8_string(f"w_{nm}", u8s))
        f32_parts.append(sc.reshape(-1))
        f32_parts.append(b.reshape(-1))

    for _, mod in lns:
        f32_parts.append(mod.weight.detach().cpu().numpy().astype(np.float32).reshape(-1))
        f32_parts.append(mod.bias.detach().cpu().numpy().astype(np.float32).reshape(-1))

    all_f32 = np.concatenate(f32_parts).astype("<f4")
    f32_u8 = pack_bytes_to_u8_unicode(all_f32.tobytes())
    lines.append(fmt_u8_string("p_f32", f32_u8))
    lines.append(f"static constexpr int P_F32_CNT = {int(all_f32.size)};\n")

    lines.append("""
inline void load_into(apex_rl_v6::BoomerangNetInfer& net) {
    const char* ws[10] = {w_fc1, w_r1a, w_r1b, w_r2a, w_r2b, w_mv, w_ac, w_am, w_ds, w_vl};
    net.init_from_packed(ws, p_f32, P_F32_CNT);
}
} // namespace apex_weights
""")
    txt = "".join(lines)
    out_hpp.parent.mkdir(parents=True, exist_ok=True)
    out_hpp.write_text(txt, encoding="utf-8", newline="\n")
    return {"unicode_weight_chars": total_chars, "f32_chars": len(f32_u8), "header_chars": len(txt), "header_bytes": len(txt.encode("utf-8"))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--out", type=Path, default=Path("build/apex_weights_v6.hpp"))
    args = ap.parse_args()
    stats = emit_weights_header_v6(args.ckpt, args.out)
    print(f"Exported {args.out}: {stats}", flush=True)


if __name__ == "__main__":
    main()
