#!/usr/bin/env python3
"""RTX 3070 PFSP Self-Play + Frozen-v5 Anchor + Scripted-League PPO Trainer for Boomerang v6 (288-dim)."""
from __future__ import annotations

import argparse
import copy
import os
import threading
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from model_v6 import BoomerangNetV6, OBS_DIM, NUM_ACT
from test_vec_env_v6 import load_lib_v6

class LeaguePoolV6:
    def __init__(self, max_keep: int = 32, device: torch.device = torch.device("cuda")) -> None:
        self.max_keep = max_keep
        self.device = device
        self.models: list[BoomerangNetV6] = []
        self.win_ema: list[float] = []
        self.games: list[int] = []

    def add_snapshot(self, state_dict: dict) -> None:
        m = BoomerangNetV6().to(self.device)
        m.load_state_dict(copy.deepcopy(state_dict))
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self.models.append(m)
        self.win_ema.append(0.50)
        self.games.append(0)
        if len(self.models) > self.max_keep:
            evict_i = 1
            self.models.pop(evict_i)
            self.win_ema.pop(evict_i)
            self.games.pop(evict_i)

    def sample_indices(self, k: int, rng: np.random.Generator) -> np.ndarray:
        n = len(self.models)
        if n == 0:
            return np.zeros(k, dtype=np.int64)
        w = np.array([(1.0 - np.clip(wr, 0.05, 0.95)) ** 2 for wr in self.win_ema], dtype=np.float64)
        w /= w.sum()
        return rng.choice(n, size=k, p=w)

    def update_wr(self, idx: int, score: float) -> None:
        if 0 <= idx < len(self.win_ema):
            alpha = 0.04
            self.win_ema[idx] = (1.0 - alpha) * self.win_ema[idx] + alpha * score
            self.games[idx] += 1


def main() -> None:
    wd = threading.Timer(21600.0, lambda: (print("[WATCHDOG] train_ppo_v6 max time reached", flush=True), os._exit(0)))
    wd.daemon = True
    wd.start()

    ap = argparse.ArgumentParser()
    ap.add_argument("--bc", type=Path, default=Path("weights/bc_v6_best.pt"))
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/rl_v6"))
    ap.add_argument("--total-steps", type=int, default=450_000_000)
    ap.add_argument("--n-envs", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--n-script", type=int, default=128)
    ap.add_argument("--script-weight", type=float, default=4.5)
    ap.add_argument("--rollout-len", type=int, default=128)
    ap.add_argument("--mb-size", type=int, default=52224)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--weight-decay", type=float, default=4e-4)
    ap.add_argument("--ent-start", type=float, default=0.0012)
    ap.add_argument("--ent-end", type=float, default=0.00015)
    ap.add_argument("--gamma", type=float, default=0.996)
    ap.add_argument("--league-min-m", type=int, default=40)
    ap.add_argument("--shaping-start", type=float, default=0.5)
    ap.add_argument("--kl-start", type=float, default=0.012)
    ap.add_argument("--kl-end", type=float, default=0.0)
    ap.add_argument("--qat", action="store_true")
    ap.add_argument("--n-buckets", type=int, default=2)
    ap.add_argument("--no-bf16-train", action="store_true")
    ap.add_argument("--target-total-steps", type=int, default=0)
    ap.add_argument("--sched-start-steps", type=int, default=-1)
    ap.add_argument("--snap-every", type=int, default=20_000_000)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "league").mkdir(parents=True, exist_ok=True)

    net = BoomerangNetV6(qat=args.qat).to(device)
    bc_ref = BoomerangNetV6().to(device)
    is_resume = bool(args.resume and args.resume.exists())
    if is_resume:
        ck = torch.load(args.resume, map_location=device, weights_only=True)
        net.load_state_dict(ck["model"])
        start_steps = int(ck.get("steps", 0))
        print(f"Resumed v6 PPO from {args.resume} at steps={start_steps:,}", flush=True)
    else:
        ck = torch.load(args.bc, map_location=device, weights_only=True)
        net.load_state_dict(ck["model"])
        start_steps = 0
        print(f"Initialized v6 PPO from BC checkpoint {args.bc}", flush=True)

    bc_ck = torch.load(args.bc, map_location=device, weights_only=True)
    bc_ref.load_state_dict(bc_ck["model"])
    bc_ref.eval()
    for p in bc_ref.parameters():
        p.requires_grad_(False)


    league = LeaguePoolV6(max_keep=32, device=device)
    if is_resume:
        snaps_all = sorted(
            [
                p for p in (args.out_dir / "league").glob("ckpt_*M.pt")
                if p.stem.startswith("ckpt_") and p.stem.endswith("M") and p.stem[5:-1].isdigit()
            ],
            key=lambda p: int(p.stem[5:-1]),
        )
        snaps_ge = [p for p in snaps_all if int(p.stem[5:-1]) >= args.league_min_m]
        pool_snaps = snaps_ge if snaps_ge else snaps_all
        if len(pool_snaps) > 16:
            idxs = sorted(set(int(round(i * (len(pool_snaps) - 1) / 15.0)) for i in range(16)))
            snaps = [pool_snaps[i] for i in idxs]
        else:
            snaps = pool_snaps
        for sp in snaps:
            s_ck = torch.load(sp, map_location=device, weights_only=True)
            league.add_snapshot(s_ck["model"] if isinstance(s_ck, dict) and "model" in s_ck else s_ck)
        if snaps:
            print(f"Loaded {len(snaps)} v6 league snapshots ({snaps[0].stem}..{snaps[-1].stem})", flush=True)
    league.add_snapshot(net.state_dict())

    opt = torch.optim.AdamW(
        net.parameters(), lr=args.lr, eps=1e-5, weight_decay=args.weight_decay,
        fused=(device.type == "cuda"),
    )

    N_ENVS = args.n_envs
    N_SCRIPT = args.n_script
    N_V5 = 0
    N_PFSP = min(512, max(64, (N_ENVS - N_SCRIPT - N_V5) // 3))
    N_SP = N_ENVS - N_SCRIPT - N_V5 - N_PFSP
    SLICE_SCRIPT = slice(0, N_SCRIPT)
    SLICE_V5 = slice(N_SCRIPT, N_SCRIPT + N_V5)
    SLICE_PFSP = slice(N_SCRIPT + N_V5, N_SCRIPT + N_V5 + N_PFSP)
    SLICE_SP = slice(N_SCRIPT + N_V5 + N_PFSP, N_ENVS)
    N_STREAMS = N_ENVS + N_SP

    lib = load_lib_v6()
    h = lib.env_create(N_ENVS, args.threads, args.seed)

    modes = np.zeros(N_ENVS, dtype=np.int32)
    opps = np.zeros(N_ENVS, dtype=np.int32)
    maps = np.arange(N_ENVS, dtype=np.int32) % 6
    # 0=TacticalRusher (built-in), 1..12=official/MIT opponents when compiled with -DAPEX_WITH_MIT_OPPS
    FAST_OPPS = list(range(13))
    n0 = max(1, N_SCRIPT // 4)
    other_opps = [oid for oid in FAST_OPPS if oid != 0]
    script_pool = [0] * n0 + (other_opps * (((N_SCRIPT - n0) // len(other_opps)) + 1))[:max(0, N_SCRIPT - n0)]
    if N_SCRIPT > 0:
        modes[SLICE_SCRIPT] = 1
        for i in range(N_SCRIPT):
            opps[i] = script_pool[i % len(script_pool)]
    lib.env_set_slot_modes(h, modes, opps, maps)

    use_pin = (device.type == "cuda")
    obs0_pin = torch.empty((N_ENVS, OBS_DIM), dtype=torch.float32, pin_memory=use_pin)
    obs1_pin = torch.empty((N_ENVS, OBS_DIM), dtype=torch.float32, pin_memory=use_pin)
    m0_pin = torch.empty((N_ENVS, NUM_ACT), dtype=torch.uint8, pin_memory=use_pin)
    m1_pin = torch.empty((N_ENVS, NUM_ACT), dtype=torch.uint8, pin_memory=use_pin)
    rew0_pin = torch.empty(N_ENVS, dtype=torch.float32, pin_memory=use_pin)
    rew1_pin = torch.empty(N_ENVS, dtype=torch.float32, pin_memory=use_pin)
    done_pin = torch.empty(N_ENVS, dtype=torch.uint8, pin_memory=use_pin)
    obs0, obs1 = obs0_pin.numpy(), obs1_pin.numpy()
    m0, m1 = m0_pin.numpy(), m1_pin.numpy()
    rew0, rew1, done = rew0_pin.numpy(), rew1_pin.numpy(), done_pin.numpy()
    info = np.zeros((N_ENVS, 4), dtype=np.int32)
    act_both_gpu = torch.zeros((2, N_ENVS, 4), dtype=torch.int32, device=device)
    act_both_pin = torch.zeros((2, N_ENVS, 4), dtype=torch.int32, pin_memory=use_pin)
    act0_np = act_both_pin[0].numpy()
    act1_np = act_both_pin[1].numpy()

    lib.env_reset_all(h, obs0, m0, obs1, m1)
    N_BUCKETS = max(1, args.n_buckets)
    bucket_slices = [
        slice(int(idx[0]), int(idx[-1]) + 1)
        for idx in np.array_split(np.arange(N_PFSP), N_BUCKETS)
        if len(idx) > 0
    ]
    slot_to_bucket = np.zeros(N_PFSP, dtype=np.int32)
    for b_i, b_sl in enumerate(bucket_slices):
        slot_to_bucket[b_sl] = b_i
    bucket_midx = league.sample_indices(len(bucket_slices), rng) if bucket_slices else np.zeros(0, dtype=np.int64)

    T = args.rollout_len
    buf_obs = torch.zeros((T, N_STREAMS, OBS_DIM), dtype=torch.float32, device=device)
    buf_mask = torch.zeros((T, N_STREAMS, NUM_ACT), dtype=torch.uint8, device=device)
    buf_act = torch.zeros((T, N_STREAMS, 4), dtype=torch.long, device=device)
    buf_logp = torch.zeros((T, N_STREAMS), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((T, N_STREAMS), dtype=torch.float32, device=device)
    buf_done = torch.zeros((T, N_STREAMS), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T, N_STREAMS), dtype=torch.float32, device=device)
    buf_w = torch.ones((T, N_STREAMS), dtype=torch.float32, device=device)
    if N_SCRIPT > 0:
        buf_w[:, :N_SCRIPT] = args.script_weight
    if N_V5 > 0:
        buf_w[:, SLICE_V5] = 2.0
    b_w = buf_w.reshape(-1)

    total_steps = start_steps
    target_steps = args.target_total_steps if args.target_total_steps > 0 else (start_steps + args.total_steps)
    sched_origin = args.sched_start_steps if args.sched_start_steps >= 0 else start_steps
    use_bf16_train = (device.type == "cuda") and not args.no_bf16_train
    next_snap = ((start_steps // args.snap_every) + 1) * args.snap_every
    t_start = time.time()
    update_idx = 0

    all_script_ids = list(FAST_OPPS)
    script_stats = {oid: [0, 0, 0] for oid in all_script_ids} if N_SCRIPT > 0 else {}
    script_wr_ema = {oid: 0.50 for oid in all_script_ids} if N_SCRIPT > 0 else {}
    sp_len_sum = 0
    sp_ep_cnt = 0
    pfsp_wins = [0.0, 0]
    v5_wins = [0.0, 0]
    acc_metrics = torch.zeros(4, dtype=torch.float32, device=device)
    acc_n_mb = 0
    log_every = 5 if (T * N_STREAMS) >= 300_000 else 10

    try:
        while total_steps < target_steps:
            update_idx += 1
            frac = min(1.0, max(0.0, (total_steps - sched_origin) / max(1, target_steps - sched_origin)))
            shaping_scale = args.shaping_start * max(0.0, 1.0 - frac / 0.35)
            ent_coef = args.ent_start * (1.0 - frac) + args.ent_end * frac
            if args.kl_end > 0.0:
                kl_coef = args.kl_start * (1.0 - frac) + args.kl_end * frac
            else:
                kl_coef = max(0.0, args.kl_start * (1.0 - frac / 0.30))
            cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            net.eval()
            for t in range(T):
                o0_t = obs0_pin.to(device, non_blocking=True)
                mk0_t = m0_pin.to(device, non_blocking=True)
                o1_all = obs1_pin[N_SCRIPT:].to(device, non_blocking=True)
                mk1_all = m1_pin[N_SCRIPT:].to(device, non_blocking=True)
                o1_v5 = o1_all[:N_V5]
                mk1_v5 = mk1_all[:N_V5]
                o1_pfsp = o1_all[N_V5:N_V5 + N_PFSP]
                mk1_pfsp = mk1_all[N_V5:N_V5 + N_PFSP]
                o1_sp = o1_all[N_V5 + N_PFSP:]
                mk1_sp = mk1_all[N_V5 + N_PFSP:]

                o_cat = torch.cat([o0_t, o1_sp], dim=0)
                mk_cat = torch.cat([mk0_t, mk1_sp], dim=0)

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    a_cat, lp_cat, _, v_cat, _ = net.get_action_and_value(o_cat, mk_cat)
                    act_both_gpu[0].copy_(a_cat[:N_ENVS])
                    act_both_gpu[1, SLICE_SP].copy_(a_cat[N_ENVS:])


                    if N_PFSP > 0:
                        a1_pfsp = torch.zeros((N_PFSP, 4), dtype=torch.long, device=device)
                        for b_i, b_sl in enumerate(bucket_slices):
                            a1_pfsp[b_sl] = league.models[int(bucket_midx[b_i])].sample_action_only(
                                o1_pfsp[b_sl], mk1_pfsp[b_sl], deterministic=(b_i % 2 == 0)
                            )
                        act_both_gpu[1, SLICE_PFSP].copy_(a1_pfsp)

                act_both_pin.copy_(act_both_gpu, non_blocking=False)

                buf_obs[t] = o_cat
                buf_mask[t] = mk_cat
                buf_act[t] = a_cat
                buf_logp[t] = lp_cat.float()
                buf_val[t] = v_cat.float()

                lib.env_step(h, act0_np, act1_np, float(shaping_scale),
                             obs0, m0, obs1, m1, rew0, rew1, done, info)

                buf_rew[t, :N_ENVS] = rew0_pin.to(device, non_blocking=True)
                buf_rew[t, N_ENVS:] = rew1_pin[SLICE_SP].to(device, non_blocking=True)
                d_gpu = done_pin.to(device, non_blocking=True).float()
                buf_done[t, :N_ENVS] = d_gpu
                buf_done[t, N_ENVS:] = d_gpu[SLICE_SP]

                done_idx = np.nonzero(done)[0]
                for ei in done_idx:
                    outc = int(info[ei, 0])
                    sc = 1.0 if outc == 1 else (0.5 if outc == 0 else 0.0)
                    if ei < N_SCRIPT:
                        oid = int(info[ei, 3])
                        script_stats[oid][0 if outc == 1 else (1 if outc == 0 else 2)] += 1
                        script_wr_ema[oid] = 0.97 * script_wr_ema[oid] + 0.03 * sc
                    elif ei < N_SCRIPT + N_V5:
                        v5_wins[0] += sc
                        v5_wins[1] += 1
                    elif ei < N_SCRIPT + N_V5 + N_PFSP:
                        p_slot = ei - (N_SCRIPT + N_V5)
                        b_i = int(slot_to_bucket[p_slot])
                        league.update_wr(int(bucket_midx[b_i]), sc)
                        pfsp_wins[0] += sc
                        pfsp_wins[1] += 1
                    else:
                        sp_len_sum += int(info[ei, 1])
                        sp_ep_cnt += 1

            if bucket_slices and (update_idx % 4 == 0):
                bucket_midx = league.sample_indices(len(bucket_slices), rng)

            if N_SCRIPT >= 32 and (update_idx % 20 == 0):
                n_fast = N_SCRIPT
                base_alloc = [N_SCRIPT // 4 if oid == 0 else max(2, N_SCRIPT // 32) for oid in FAST_OPPS]
                if sum(base_alloc) > n_fast:
                    base_alloc = [1 if oid != 0 else max(1, n_fast - (len(FAST_OPPS) - 1)) for oid in FAST_OPPS]
                rem = max(0, n_fast - sum(base_alloc))
                raw_w = np.array([
                    (2.0 if oid == 0 else 1.0) * (1.0 - np.clip(script_wr_ema[oid], 0.15, 0.88)) ** 2
                    for oid in FAST_OPPS
                ], dtype=np.float64)
                raw_w /= max(1e-9, raw_w.sum())
                extra = np.floor(raw_w * rem).astype(np.int32)
                leftover = int(rem - extra.sum())
                if leftover > 0:
                    frac_order = np.argsort(-(raw_w * rem - extra))
                    for idx_f in frac_order[:leftover]:
                        extra[idx_f] += 1
                new_fast = []
                for idx_f, oid in enumerate(FAST_OPPS):
                    new_fast.extend([oid] * (base_alloc[idx_f] + int(extra[idx_f])))
                opps[0:N_SCRIPT] = new_fast[:N_SCRIPT]
                maps_dyn = (np.arange(N_ENVS, dtype=np.int32) + update_idx) % 6
                lib.env_set_slot_modes(h, modes, opps, maps_dyn)

            total_steps += T * N_STREAMS

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o0_t = obs0_pin.to(device, non_blocking=True)
                mk0_t = m0_pin.to(device, non_blocking=True)
                o1_sp = obs1_pin[SLICE_SP].to(device, non_blocking=True)
                mk1_sp = m1_pin[SLICE_SP].to(device, non_blocking=True)
                _, _, _, next_val, _ = net.get_action_and_value(
                    torch.cat([o0_t, o1_sp], dim=0),
                    torch.cat([mk0_t, mk1_sp], dim=0),
                )
                next_val = next_val.float()

            adv = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(N_STREAMS, dtype=torch.float32, device=device)
            gamma, lam = args.gamma, 0.95
            for t in reversed(range(T)):
                nt = 1.0 - buf_done[t]
                nv = next_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * nv * nt - buf_val[t]
                last_gae = delta + gamma * lam * nt * last_gae
                adv[t] = last_gae
            ret = adv + buf_val

            b_obs = buf_obs.reshape(-1, OBS_DIM)
            b_mask = buf_mask.reshape(-1, NUM_ACT)
            b_act = buf_act.reshape(-1, 4)
            b_logp = buf_logp.reshape(-1)
            b_adv = adv.reshape(-1)
            b_ret = ret.reshape(-1)
            b_val = buf_val.reshape(-1)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            net.train()
            batch_sz = b_obs.shape[0]
            mb_sz = min(batch_sz, args.mb_size)
            for _ in range(4):
                perm = torch.randperm(batch_sz, device=device)
                for s in range(0, batch_sz, mb_sz):
                    mi = perm[s:s + mb_sz]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_train):
                        _, new_lp, ent, new_v, logits = net.get_action_and_value(b_obs[mi], b_mask[mi], b_act[mi])
                    new_lp = new_lp.float()
                    ent = ent.float()
                    new_v = new_v.float()
                    log_ratio = new_lp - b_logp[mi]
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()

                    w_mi = b_w[mi]
                    w_sum = w_mi.sum().clamp_min(1e-6)
                    pg1 = -b_adv[mi] * ratio
                    pg2 = -b_adv[mi] * torch.clamp(ratio, 0.8, 1.2)
                    pg_loss = (w_mi * torch.max(pg1, pg2)).sum() / w_sum

                    v_clip = b_val[mi] + torch.clamp(new_v - b_val[mi], -0.2, 0.2)
                    v_loss = 0.5 * (w_mi * torch.max((new_v - b_ret[mi]) ** 2, (v_clip - b_ret[mi]) ** 2)).sum() / w_sum

                    ent_loss = ent.mean()
                    loss = pg_loss + 0.5 * v_loss - ent_coef * ent_loss

                    if kl_coef > 0.0:
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16_train):
                            rm, ra, ram, rds, _ = bc_ref(b_obs[mi])
                        ra = torch.where(b_mask[mi] > 0, ra.float(), -1e9)
                        kl_bc = (
                            F.kl_div(F.log_softmax(logits[0].float(), -1), F.softmax(rm.float(), -1), reduction="batchmean")
                            + F.kl_div(F.log_softmax(logits[1].float(), -1), F.softmax(ra, -1), reduction="batchmean")
                            + F.kl_div(F.log_softmax(logits[2].float(), -1), F.softmax(ram.float(), -1), reduction="batchmean")
                            + F.kl_div(F.log_softmax(logits[3].float(), -1), F.softmax(rds.float(), -1), reduction="batchmean")
                        )
                        loss = loss + kl_coef * kl_bc

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()

                    acc_metrics[0] += pg_loss.detach()
                    acc_metrics[1] += v_loss.detach()
                    acc_metrics[2] += ent_loss.detach()
                    acc_metrics[3] += approx_kl.detach()
                    acc_n_mb += 1

            if total_steps >= next_snap:
                league.add_snapshot(net.state_dict())
                snap_p = args.out_dir / "league" / f"ckpt_{total_steps // 1_000_000}M.pt"
                torch.save({"model": net.state_dict(), "steps": total_steps}, snap_p)
                torch.save({"model": net.state_dict(), "steps": total_steps}, args.out_dir / "ppo_latest.pt")
                next_snap += args.snap_every

            if update_idx % log_every == 0 or total_steps >= target_steps:
                m_vals = (acc_metrics / max(1, acc_n_mb)).cpu().tolist()
                acc_metrics.zero_()
                acc_n_mb = 0
                sps = (total_steps - start_steps) / max(1e-3, time.time() - t_start)
                sp_len = sp_len_sum / max(1, sp_ep_cnt)
                pfsp_wr = pfsp_wins[0] / max(1, pfsp_wins[1])
                v5_wr = v5_wins[0] / max(1, v5_wins[1])
                v5_n = v5_wins[1]
                sp_len_sum = 0; sp_ep_cnt = 0
                pfsp_wins = [0.0, 0]; v5_wins = [0.0, 0]
                wr_parts = []
                for oid in sorted(script_stats.keys()):
                    w, d, l = script_stats[oid]
                    n = w + d + l
                    if n > 0:
                        wr_parts.append(f"o{oid}:{(w+0.5*d)/n:.2f}({n})")
                    script_stats[oid] = [0, 0, 0]
                sc_str = f" script=[{' '.join(wr_parts)}]" if wr_parts else ""
                print(
                    f"[PPOv6 {total_steps/1e6:6.2f}M] sps={sps:,.0f} pg={m_vals[0]:+.4f} "
                    f"vl={m_vals[1]:.4f} ent={m_vals[2]:.3f} kl={m_vals[3]:.4f} lr={cur_lr:.2e} ec={ent_coef:.5f} "
                    f"sp_len={sp_len:.0f} pfsp_wr={pfsp_wr:.2f} vs_v5_wr={v5_wr:.2f}({v5_n}){sc_str}",
                    flush=True,
                )

        torch.save({"model": net.state_dict(), "steps": total_steps}, args.out_dir / "ppo_latest.pt")
        print(f"Finished v6 PPO training at {total_steps:,} steps", flush=True)
    finally:
        lib.env_destroy(h)


if __name__ == "__main__":
    main()
