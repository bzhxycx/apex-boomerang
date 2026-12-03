#!/usr/bin/env python3
"""Behavior Cloning warm-start for BoomerangNetV6 (288-dim, A_BLOCK=5, wide aim) on RTX 3070."""
from __future__ import annotations

import argparse
import os
import threading
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from model_v6 import BoomerangNetV6, OBS_DIM, NUM_ACT

BC_DTYPE_V6 = np.dtype([
    ("obs", np.float32, (OBS_DIM,)),
    ("mask", np.uint8, (NUM_ACT,)),
    ("act", np.uint8, (4,)),
    ("outcome", np.float32),
    ("pad", np.uint8, (2,)),
], align=False)


def main() -> None:
    wd = threading.Timer(1200.0, lambda: (print("[WATCHDOG] train_bc_v6 timeout", flush=True), os._exit(1)))
    wd.daemon = True
    wd.start()

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--mix-data", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("runs/rl_v6/bc_v6_best.pt"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training BC v6 on {device} from {args.data}", flush=True)

    raw = np.fromfile(args.data, dtype=BC_DTYPE_V6)
    if args.mix_data and args.mix_data.exists():
        raw2 = np.fromfile(args.mix_data, dtype=BC_DTYPE_V6)
        print(f"Mixing secondary BC dataset {args.mix_data}: {len(raw2):,} transitions", flush=True)
        raw = np.concatenate([raw, raw2])
    n_total = len(raw)
    print(f"Loaded {n_total:,} v6 BC transitions ({raw.nbytes / 1e6:.1f} MB)", flush=True)
    act_counts = np.bincount(raw["act"][:, 1], minlength=NUM_ACT)
    print(f"Action class distribution (0:NONE,1:THROW,2:MELEE,3:DASH,4:RECALL,5:A_BLOCK): {act_counts.tolist()}", flush=True)

    rng = np.random.default_rng(2026)
    perm = rng.permutation(n_total)
    n_val = min(50000, max(5000, n_total // 20))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    obs_all = torch.from_numpy(np.ascontiguousarray(raw["obs"]))
    mask_all = torch.from_numpy(np.ascontiguousarray(raw["mask"]))
    act_all = torch.from_numpy(np.ascontiguousarray(raw["act"]).astype(np.int64))
    val_all = torch.from_numpy(np.ascontiguousarray(raw["outcome"]))

    net = BoomerangNetV6().to(device)
    act_w = torch.tensor([1.0, 2.4, 2.4, 2.2, 1.5, 4.0], device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = 1e9
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        net.train()
        ep_perm = tr_idx[rng.permutation(len(tr_idx))]
        tr_loss = 0.0
        nb = 0
        for s in range(0, len(ep_perm), args.batch_size):
            bi = ep_perm[s:s + args.batch_size]
            if len(bi) < 256:
                continue
            bx = obs_all[bi].to(device, non_blocking=True)
            bm = mask_all[bi].to(device, non_blocking=True)
            ba = act_all[bi].to(device, non_blocking=True)
            bv = val_all[bi].to(device, non_blocking=True)

            ml, al, aml, dsl, v = net(bx)
            al = torch.where(bm > 0, al, -1e9)

            is_win = bv > 0.5
            mv_mask = is_win & ((bx[:, 1] > 0.5) | (bx[:, 2] > 0.5) | (bx[:, 3] > 0.5)) & (ba[:, 1] != 5)
            ac_mask = is_win & (bm.sum(dim=-1) >= 2)
            am_mask = is_win & ((ba[:, 1] == 1) | (ba[:, 1] == 2))
            ds_mask = is_win & (ba[:, 1] == 3)

            loss_mv = F.cross_entropy(ml[mv_mask], ba[mv_mask, 0], label_smoothing=0.02) if mv_mask.any() else 0.0
            loss_ac = F.cross_entropy(al[ac_mask], ba[ac_mask, 1], weight=act_w) if ac_mask.any() else 0.0
            loss_am = F.cross_entropy(aml[am_mask], ba[am_mask, 2], label_smoothing=0.02) if am_mask.any() else 0.0
            loss_ds = F.cross_entropy(dsl[ds_mask], ba[ds_mask, 3], label_smoothing=0.02) if ds_mask.any() else 0.0
            loss_vl = F.mse_loss(v, bv)

            loss = loss_mv + 1.45 * loss_ac + 0.9 * loss_am + 0.7 * loss_ds + 0.45 * loss_vl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            nb += 1
        sched.step()

        net.eval()
        vloss = 0.0
        acc_mv = mv_cnt = acc_ac = ac_cnt = acc_am = aim_cnt = acc_blk = blk_cnt = 0
        with torch.no_grad():
            vnb = 0
            for s in range(0, len(val_idx), 4096):
                bi = val_idx[s:s + 4096]
                bx = obs_all[bi].to(device)
                bm = mask_all[bi].to(device)
                ba = act_all[bi].to(device)
                bv = val_all[bi].to(device)
                ml, al, aml, dsl, v = net(bx)
                al = torch.where(bm > 0, al, -1e9)
                is_win = bv > 0.5
                mv_mask = is_win & ((bx[:, 1] > 0.5) | (bx[:, 2] > 0.5) | (bx[:, 3] > 0.5)) & (ba[:, 1] != 5)
                ac_mask = is_win & (bm.sum(dim=-1) >= 2)
                am_mask = is_win & ((ba[:, 1] == 1) | (ba[:, 1] == 2))
                ds_mask = is_win & (ba[:, 1] == 3)
                blk_mask = is_win & (ba[:, 1] == 5)
                loss_mv = F.cross_entropy(ml[mv_mask], ba[mv_mask, 0]) if mv_mask.any() else 0.0
                loss_ac = F.cross_entropy(al[ac_mask], ba[ac_mask, 1], weight=act_w) if ac_mask.any() else 0.0
                loss_am = F.cross_entropy(aml[am_mask], ba[am_mask, 2]) if am_mask.any() else 0.0
                loss_ds = F.cross_entropy(dsl[ds_mask], ba[ds_mask, 3]) if ds_mask.any() else 0.0
                loss_vl = F.mse_loss(v, bv)
                vloss += float((loss_mv + 1.45 * loss_ac + 0.9 * loss_am + 0.7 * loss_ds + 0.45 * loss_vl).item())
                if mv_mask.any():
                    acc_mv += int((ml[mv_mask].argmax(-1) == ba[mv_mask, 0]).sum().item())
                    mv_cnt += int(mv_mask.sum().item())
                if ac_mask.any():
                    acc_ac += int((al[ac_mask].argmax(-1) == ba[ac_mask, 1]).sum().item())
                    ac_cnt += int(ac_mask.sum().item())
                if am_mask.any():
                    acc_am += int((aml[am_mask].argmax(-1) == ba[am_mask, 2]).sum().item())
                    aim_cnt += int(am_mask.sum().item())
                if blk_mask.any():
                    acc_blk += int((al[blk_mask].argmax(-1) == 5).sum().item())
                    blk_cnt += int(blk_mask.sum().item())
                vnb += 1
        vloss /= max(1, vnb)
        if vloss < best_val_loss:
            best_val_loss = vloss
            torch.save({"model": net.state_dict(), "epoch": ep, "val_loss": vloss}, args.out)
        print(
            f"[BCv6 Ep {ep:2d}/{args.epochs}] tr={tr_loss/max(1,nb):.4f} val={vloss:.4f} "
            f"mv={acc_mv/max(1,mv_cnt):.3f} ac={acc_ac/max(1,ac_cnt):.3f} "
            f"am={acc_am/max(1,aim_cnt):.3f} blk={acc_blk/max(1,blk_cnt):.3f} ({time.time()-t0:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
