#!/usr/bin/env python3
"""Verify C++ int8 15-bit Unicode quantized BoomerangNetInfer (v6, 288-dim) matches PyTorch checkpoint."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
import numpy as np
import torch

from model_v6 import BoomerangNetV6, OBS_DIM
from export_cpp_v6 import emit_weights_header_v6

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    args = ap.parse_args()

    hdr = ROOT / "build" / "test_parity_weights_v6.hpp"
    stats = emit_weights_header_v6(args.ckpt, hdr)
    print("Header stats:", stats, flush=True)

    cpp_test = ROOT / "build" / "test_parity_v6.cpp"
    cpp_test.write_text("""
#include <cstdio>
#include <chrono>
#include <vector>
#include "../cpp/net_infer_v6.hpp"
#include "test_parity_weights_v6.hpp"

int main() {
    apex_rl_v6::BoomerangNetInfer net;
    apex_weights::load_into(net);
    std::vector<float> obs(288);
    for (int s = 0; s < 5; ++s) {
        for (int i = 0; i < 288; ++i) obs[i] = float(((s * 97 + i * 31) % 200) - 100) / 100.0f;
        auto out = net.eval(obs.data());
        for (int i = 0; i < 17; ++i) std::printf("%.6f ", out.move_logits[i]);
        for (int i = 0; i < 6; ++i) std::printf("%.6f ", out.act_logits[i]);
        for (int i = 0; i < 25; ++i) std::printf("%.6f ", out.aim_logits[i]);
        for (int i = 0; i < 17; ++i) std::printf("%.6f ", out.dash_logits[i]);
        std::printf("%.6f\\n", out.value);
    }
    auto t0 = std::chrono::steady_clock::now();
    volatile float sink = 0.0f;
    for (int r = 0; r < 1000; ++r) {
        auto out = net.eval(obs.data());
        sink = sink + out.value;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 1000.0;
    std::printf("BENCH_MS %.4f\\n", ms);
    return 0;
}
""", encoding="utf-8", newline="\n")

    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-I", "build", "build/test_parity_v6.cpp", "-o", "build/test_parity_v6.exe"],
        cwd=ROOT,
        check=True,
    )
    proc = subprocess.run(["build/test_parity_v6.exe"], cwd=ROOT, capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    net = BoomerangNetV6(qat=True)
    net.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    net.eval()

    max_err = 0.0
    mv_agree = ac_agree = am_agree = ds_agree = 0
    for s in range(5):
        cpp_vals = np.array([float(x) for x in lines[s].split()], dtype=np.float32)
        x = torch.tensor([[(((s * 97 + i * 31) % 200) - 100) / 100.0 for i in range(OBS_DIM)]], dtype=torch.float32)
        with torch.no_grad():
            ml, al, aml, dsl, v = net(x)
            py_vals = torch.cat([ml[0], al[0], aml[0], dsl[0], v.view(1)]).numpy()
        err = float(np.max(np.abs(cpp_vals - py_vals)))
        max_err = max(max_err, err)
        mv_agree += int(np.argmax(cpp_vals[:17]) == np.argmax(py_vals[:17]))
        ac_agree += int(np.argmax(cpp_vals[17:23]) == np.argmax(py_vals[17:23]))
        am_agree += int(np.argmax(cpp_vals[23:48]) == np.argmax(py_vals[23:48]))
        ds_agree += int(np.argmax(cpp_vals[48:65]) == np.argmax(py_vals[48:65]))

    bench_ms = float(lines[-1].split()[1])
    print(f"Parity v6(vs QAT-int8) max_abs_err={max_err:.5f} agree=(mv:{mv_agree}/5, ac:{ac_agree}/5, am:{am_agree}/5, ds:{ds_agree}/5) infer_ms={bench_ms:.4f}ms", flush=True)


if __name__ == "__main__":
    main()
