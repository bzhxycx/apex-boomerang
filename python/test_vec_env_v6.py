#!/usr/bin/env python3
"""Unit test & throughput benchmark for build/dart_vec_env_v6.dll (OBS_DIM=288)."""
from __future__ import annotations

import ctypes
import os
import shutil
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DLL = ROOT / "build" / "dart_vec_env_v6.dll"
OBS_DIM = 288
NUM_ACT = 6


def load_lib_v6():
    if os.name == "nt":
        gxx = shutil.which("g++")
        dll_dirs = [str(Path(gxx).resolve().parent)] if gxx else []
        if r"C:\msys64\ucrt64\bin" not in dll_dirs and Path(r"C:\msys64\ucrt64\bin").exists():
            dll_dirs.append(r"C:\msys64\ucrt64\bin")
        for d in dll_dirs:
            os.add_dll_directory(d)
    lib = ctypes.CDLL(str(DLL))
    lib.env_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.env_create.restype = ctypes.c_void_p
    lib.env_destroy.argtypes = [ctypes.c_void_p]
    lib.env_load_nv_params.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.env_load_nv_params.restype = ctypes.c_int
    lib.env_set_slot_modes.argtypes = [
        ctypes.c_void_p,
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
    ]
    lib.env_reset_all.argtypes = [
        ctypes.c_void_p,
        np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
    ]
    lib.env_step.argtypes = [
        ctypes.c_void_p,
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
        ctypes.c_float,
        np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
    ]
    lib.env_record_bc.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.env_record_bc.restype = ctypes.c_int
    lib.env_convert_replays_to_bc.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.env_convert_replays_to_bc.restype = ctypes.c_int
    return lib


def main() -> None:
    lib = load_lib_v6()
    n_envs = 128
    h = lib.env_create(n_envs, 12, 42)
    try:
        modes = np.zeros(n_envs, dtype=np.int32)
        opps = np.zeros(n_envs, dtype=np.int32)
        maps = np.arange(n_envs, dtype=np.int32) % 6
        lib.env_set_slot_modes(h, modes, opps, maps)

        obs0 = np.zeros((n_envs, OBS_DIM), dtype=np.float32)
        obs1 = np.zeros((n_envs, OBS_DIM), dtype=np.float32)
        m0 = np.zeros((n_envs, NUM_ACT), dtype=np.uint8)
        m1 = np.zeros((n_envs, NUM_ACT), dtype=np.uint8)
        rew0 = np.zeros(n_envs, dtype=np.float32)
        rew1 = np.zeros(n_envs, dtype=np.float32)
        done = np.zeros(n_envs, dtype=np.uint8)
        info = np.zeros((n_envs, 4), dtype=np.int32)

        lib.env_reset_all(h, obs0, m0, obs1, m1)
        assert np.all(np.isfinite(obs0)) and np.all(np.isfinite(obs1)), "Non-finite obs!"
        assert np.all(m0[:, 0] == 1) and np.all(m1[:, 0] == 1), "Mask 0 invalid!"

        rng = np.random.default_rng(1)
        steps = 200
        t0 = time.perf_counter()
        for _ in range(steps):
            a0 = np.column_stack([
                rng.integers(0, 17, size=n_envs, dtype=np.int32),
                rng.integers(0, 6, size=n_envs, dtype=np.int32),
                rng.integers(0, 25, size=n_envs, dtype=np.int32),
                rng.integers(0, 17, size=n_envs, dtype=np.int32),
            ])
            a1 = np.column_stack([
                rng.integers(0, 17, size=n_envs, dtype=np.int32),
                rng.integers(0, 6, size=n_envs, dtype=np.int32),
                rng.integers(0, 25, size=n_envs, dtype=np.int32),
                rng.integers(0, 17, size=n_envs, dtype=np.int32),
            ])
            lib.env_step(h, a0, a1, 1.0, obs0, m0, obs1, m1, rew0, rew1, done, info)
            assert np.all(np.isfinite(obs0)) and np.all(np.isfinite(obs1))
        dt = time.perf_counter() - t0
        sps = (n_envs * steps) / dt
        print(f"Pure self-play VecEnv v6: {n_envs * steps} env-steps in {dt:.3f}s -> {sps:,.0f} env-steps/s (2x={2*sps:,.0f} agent-steps/s)")
    finally:
        lib.env_destroy(h)


if __name__ == "__main__":
    main()
