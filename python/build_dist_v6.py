#!/usr/bin/env python3
"""Amalgamate Clean-Room obs_encoder_v6 + net_infer_v6 + quantized weights into single-file bot/player.cpp."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from export_cpp_v6 import emit_weights_header_v6  # noqa: E402


def strip_pragma_and_local_includes(text: str) -> str:
    out = []
    for line in text.splitlines():
        s = line.strip()
        if (
            not s
            or s.startswith("//")
            or s == "#pragma once"
            or s.startswith('#include "obs_encoder')
            or s.startswith('#include "net_infer')
            or s.startswith('#include "dart.hpp"')
        ):
            continue
        out.append(s)
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "bot" / "player.cpp")
    ap.add_argument("--dash-pit-veto", action="store_true", default=True)
    ap.add_argument("--no-dash-pit-veto", dest="dash_pit_veto", action="store_false")
    ap.add_argument("--safe-tactics", action="store_true")
    args = ap.parse_args()

    w_hdr = ROOT / "build" / "apex_weights_v6.hpp"
    w_stats = emit_weights_header_v6(args.ckpt, w_hdr)

    obs_hpp = strip_pragma_and_local_includes((ROOT / "cpp" / "obs_encoder_v6.hpp").read_text(encoding="utf-8"))
    net_hpp = strip_pragma_and_local_includes((ROOT / "cpp" / "net_infer_v6.hpp").read_text(encoding="utf-8"))
    w_txt = strip_pragma_and_local_includes(w_hdr.read_text(encoding="utf-8"))

    header = """/*
 * ApexBoomerang v6 - Clean-Room C++17 Residual Actor-Critic Bot for Boomerang 1v1 (dartfu-v3).
 * Architecture:
 *   - 288-dim ego-centric state with DELAY=4 exact physics forward-projection, 1..6 tick TTC/dodge/block checks,
 *     continuous wall/pit rays, exact 8-dir walk safety, 5x5 local ego terrain grid, 4-tick enemy/dart history
 *   - v6 2-ResBlock 256-wide MLP with LayerNorm + SiLU and factored (Move 17, Act 6 incl. A_BLOCK, Aim 25 [-82.5..+82.5], Dash 17)
 *   - Per-row int8 symmetric quantization packed into 15-bit BMP Unicode (U+3400..U+B3FF) with SSE2 matrix math
 */
#include "dart.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef __SSE2__
#include <emmintrin.h>
#endif
"""

    veto_helper = ""
    veto_block = ""
    if args.dash_pit_veto or args.safe_tactics:
        veto_helper += """
    static bool exact_dash_safe(const dart::GameInfo& ginfo, const dart::Map& lm, const dart::Player& self0,
                                dart::i64 ax, dart::i64 ay, dart::i64 t) {
        const auto& cf = ginfo.cfg;
        dart::i64 ux = 0, uy = 0;
        if (!dart::scale_to(ax, ay, dart::UNIT, ux, uy)) return false;
        dart::i64 cx = self0.x, cy = self0.y, vx = self0.vx, vy = self0.vy;
        dart::i64 sim_t = t;
        for (dart::i64 k = 0; k < cf.dash_pre; ++k) {
            dart::i64 dvx = -vx, dvy = -vy;
            dart::cap_len(dvx, dvy, cf.acc);
            vx += dvx; vy += dvy;
            dart::move_body(lm, cf.body_r, cx, cy, vx, vy);
            if (dart::cell_of_point(cf, ginfo.M(), cx, cy, sim_t) == dart::C_PIT) return false;
            ++sim_t;
        }
        const dart::i64 dvx = dart::rdiv(ux * cf.dash_v, dart::UNIT);
        const dart::i64 dvy = dart::rdiv(uy * cf.dash_v, dart::UNIT);
        dart::i64 svx = dvx, svy = dvy;
        for (dart::i64 k = 0; k < cf.dash_t; ++k) {
            svx = dvx; svy = dvy;
            dart::move_body(lm, cf.body_r, cx, cy, svx, svy);
            if (k == cf.dash_t - 1 && dart::cell_of_point(cf, ginfo.M(), cx, cy, sim_t) == dart::C_PIT) return false;
            ++sim_t;
        }
        vx = dart::rdiv(svx * cf.run_v, std::max<dart::i64>(1, cf.dash_v));
        vy = dart::rdiv(svy * cf.run_v, std::max<dart::i64>(1, cf.dash_v));
        for (dart::i64 k = 0; k < cf.dash_post; ++k) {
            dart::i64 pv = -vx, pw = -vy;
            dart::cap_len(pv, pw, cf.acc);
            vx += pv; vy += pw;
            dart::move_body(lm, cf.body_r, cx, cy, vx, vy);
            if (dart::cell_of_point(cf, ginfo.M(), cx, cy, sim_t) == dart::C_PIT) return false;
            ++sim_t;
        }
        return dart::cell_of_point(cf, ginfo.M(), cx, cy, sim_t + 1) != dart::C_PIT;
    }
"""
        veto_block += """
        if (prev_act.act == dart::A_DASH && !exact_dash_safe(*gi, enc.cached_lm, o.me(), prev_act.ax, prev_act.ay, o.t)) {
            bool fixed = false;
            for (double deg : {6.0, -6.0, 12.0, -12.0}) {
                const double rad = deg * apex_rl_v6::TWO_PI / 360.0;
                const double c = std::cos(rad), s = std::sin(rad);
                const dart::i64 nax = std::clamp<dart::i64>(std::llround(double(prev_act.ax) * c - double(prev_act.ay) * s), -1000000, 1000000);
                const dart::i64 nay = std::clamp<dart::i64>(std::llround(double(prev_act.ax) * s + double(prev_act.ay) * c), -1000000, 1000000);
                if (exact_dash_safe(*gi, enc.cached_lm, o.me(), nax, nay, o.t)) {
                    prev_act.ax = nax;
                    prev_act.ay = nay;
                    fixed = true;
                    break;
                }
            }
            if (!fixed) {
                int safe_ac = 0;
                if (mask[1] && out.act_logits[1] > out.act_logits[0]) safe_ac = 1;
                prev_act = enc.decode_action(mv, safe_ac, am, 0, o);
            }
        }"""

    if args.safe_tactics:
        veto_helper += """
    static bool exact_walk_step_safe_t1(const dart::GameInfo& ginfo, const dart::Map& lm, const dart::Player& self0,
                                        dart::i64 mx, dart::i64 my, dart::i64 act, dart::i64 t) {
        const auto& cf = ginfo.cfg;
        dart::i64 px = self0.x, py = self0.y, vx = self0.vx, vy = self0.vy;
        const dart::i64 pct = (act == dart::A_THROW || self0.st == dart::S_THROW || self0.st == dart::S_THROWN) ? cf.throw_move : 100;
        dart::i64 tvx = 0, tvy = 0;
        if (pct > 0 && (mx || my)) {
            const dart::i64 L = dart::ilen(mx, my);
            const dart::i64 sp = dart::rdiv(cf.run_v * pct * dart::imin(L, dart::i64(1000)), 100 * 1000);
            dart::scale_to(mx, my, sp, tvx, tvy);
        }
        for (int k = 0; k < 2; ++k) {
            dart::i64 dvx = tvx - vx, dvy = tvy - vy;
            dart::cap_len(dvx, dvy, cf.acc);
            vx += dvx; vy += dvy;
            dart::move_body(lm, cf.body_r, px, py, vx, vy);
            if (dart::cell_of_point(cf, ginfo.M(), px, py, t + k) == dart::C_PIT) return false;
        }
        return true;
    }

    static bool survives_darts_h3(const dart::GameInfo& ginfo, const dart::Map& lm, const dart::Player& self0,
                                  const dart::Action& cand, const std::array<apex_rl_v6::DartSeg, 8>& fd_future, int horizon = 3) {
        const auto& cf = ginfo.cfg;
        dart::Player S = self0;
        if (S.st == dart::S_RECALL && (cand.mx || cand.my || (cand.act != dart::A_NONE && cand.act != dart::A_RECALL))) {
            S.st = dart::S_FREE; S.timer = 0;
        }
        if (cf.dash_slash && cand.act == dart::A_MELEE && S.st == dart::S_DASH &&
            S.timer > cf.dash_post && S.timer <= cf.dash_t + cf.dash_post) {
            S.st = dart::S_FREE; S.timer = 0;
        }
        if (S.st == dart::S_FREE) {
            if (cand.act == dart::A_THROW) { S.st = dart::S_THROW; S.timer = cf.throw_pre; }
            else if (cand.act == dart::A_MELEE) { S.st = dart::S_SLASH; S.timer = cf.slash_pre; }
            else if (cand.act == dart::A_RECALL) { S.st = dart::S_RECALL; S.timer = cf.recall_pre; }
            else if (cand.act == dart::A_DASH && S.cd == 0) {
                dart::i64 ux = 0, uy = 0;
                if (dart::scale_to(cand.ax, cand.ay, dart::UNIT, ux, uy)) {
                    S.ax = ux; S.ay = uy;
                    S.st = dart::S_DASH; S.timer = cf.dash_pre + cf.dash_t + cf.dash_post;
                }
            }
        }
        const dart::i64 R = cf.body_r + cf.dart_r + 25;
        for (int k = 0; k < horizon; ++k) {
            const dart::i64 px = S.x, py = S.y;
            const bool dmv = (S.st == dart::S_DASH && S.timer > cf.dash_post && S.timer <= cf.dash_t + cf.dash_post);
            if (dmv) {
                dart::i64 vx = dart::rdiv(S.ax * cf.dash_v, dart::UNIT);
                dart::i64 vy = dart::rdiv(S.ay * cf.dash_v, dart::UNIT);
                dart::move_body(lm, cf.body_r, S.x, S.y, vx, vy);
                if (S.timer == cf.dash_post + 1) {
                    S.vx = dart::rdiv(vx * cf.run_v, std::max<dart::i64>(1, cf.dash_v));
                    S.vy = dart::rdiv(vy * cf.run_v, std::max<dart::i64>(1, cf.dash_v));
                } else {
                    S.vx = vx; S.vy = vy;
                }
            } else {
                dart::i64 pct = 0;
                if (S.st == dart::S_FREE) pct = 100;
                else if (S.st == dart::S_THROW || S.st == dart::S_THROWN) pct = cf.throw_move;
                dart::i64 tvx = 0, tvy = 0;
                if (pct > 0 && (cand.mx || cand.my)) {
                    const dart::i64 L = dart::ilen(cand.mx, cand.my);
                    const dart::i64 sp = dart::rdiv(cf.run_v * pct * dart::imin(L, dart::i64(1000)), 100 * 1000);
                    dart::scale_to(cand.mx, cand.my, sp, tvx, tvy);
                }
                dart::i64 dvx = tvx - S.vx, dvy = tvy - S.vy;
                dart::cap_len(dvx, dvy, cf.acc);
                dart::i64 vx = S.vx + dvx, vy = S.vy + dvy;
                dart::move_body(lm, cf.body_r, S.x, S.y, vx, vy);
                S.vx = vx; S.vy = vy;
            }
            const auto& seg = fd_future[size_t(k)];
            if (seg.flying && dart::seg_near_origin(seg.x0 - px, seg.y0 - py, seg.x1 - S.x, seg.y1 - S.y, R)) {
                return false;
            }
            if (S.st != dart::S_FREE && S.timer > 0 && --S.timer <= 0) {
                if (S.st == dart::S_THROW) { S.st = dart::S_THROWN; S.timer = cf.throw_post; }
                else { S.st = dart::S_FREE; S.timer = 0; }
            }
        }
        return true;
    }
"""
        veto_block += """
        {
            const auto& self_now = o.me();
            const auto& cf = gi->cfg;
            const auto& proj = enc.last_proj;
            const bool free_st = (self_now.st == dart::S_FREE || self_now.st == dart::S_RECALL);
            if (prev_act.act == dart::A_RECALL ||
                (self_now.st == dart::S_RECALL && prev_act.act == dart::A_NONE && prev_act.mx == 0 && prev_act.my == 0)) {
                const dart::i64 rt = (self_now.st == dart::S_RECALL) ? (o.t + std::max<dart::i64>(1, self_now.timer)) : (o.t + cf.recall_pre);
                if (dart::cell_of_point(cf, gi->M(), self_now.x, self_now.y, rt) == dart::C_PIT) {
                    prev_act = enc.decode_action(mv, 0, am, 0, o);
                }
            }
            if ((prev_act.act == dart::A_NONE || prev_act.act == dart::A_THROW) &&
                (self_now.st == dart::S_FREE || self_now.st == dart::S_THROW || self_now.st == dart::S_THROWN) &&
                !exact_walk_step_safe_t1(*gi, enc.cached_lm, self_now, prev_act.mx, prev_act.my, prev_act.act, o.t)) {
                std::array<int, apex_rl_v6::NUM_MOVE> mv_ord{};
                for (int i = 0; i < apex_rl_v6::NUM_MOVE; ++i) mv_ord[size_t(i)] = i;
                std::sort(mv_ord.begin(), mv_ord.end(), [&](int a, int b) {
                    return out.move_logits[size_t(a)] > out.move_logits[size_t(b)];
                });
                bool fixed = false;
                const int use_ac = (prev_act.act == dart::A_THROW) ? 1 : 0;
                for (int k = 0; k < apex_rl_v6::NUM_MOVE; ++k) {
                    dart::Action cand = enc.decode_action(mv_ord[size_t(k)], use_ac, am, 0, o);
                    if (exact_walk_step_safe_t1(*gi, enc.cached_lm, self_now, cand.mx, cand.my, cand.act, o.t)) {
                        prev_act = cand; fixed = true; break;
                    }
                }
                if (!fixed && mask[3]) {
                    for (int k = 0; k < apex_rl_v6::NUM_MOVE; ++k) {
                        if (mv_ord[size_t(k)] == 0) continue;
                        dart::Action cand = enc.decode_action(mv_ord[size_t(k)], dart::A_DASH, 0, 0, o);
                        if (exact_dash_safe(*gi, enc.cached_lm, self_now, cand.ax, cand.ay, o.t)) {
                            prev_act = cand; break;
                        }
                    }
                }
            }
            if (ac != 5 && (proj.fd_future[0].flying || proj.fd_future[1].flying) &&
                !survives_darts_h3(*gi, enc.cached_lm, self_now, prev_act, proj.fd_future, 3)) {
                std::array<int, apex_rl_v6::NUM_MOVE> mv_ord{};
                for (int i = 0; i < apex_rl_v6::NUM_MOVE; ++i) mv_ord[size_t(i)] = i;
                std::sort(mv_ord.begin(), mv_ord.end(), [&](int a, int b) {
                    return out.move_logits[size_t(a)] > out.move_logits[size_t(b)];
                });
                bool saved = false;
                if (free_st) {
                    for (int k = 0; k < apex_rl_v6::NUM_MOVE; ++k) {
                        dart::Action cand = enc.decode_action(mv_ord[size_t(k)], 0, 0, 0, o);
                        if (exact_walk_step_safe_t1(*gi, enc.cached_lm, self_now, cand.mx, cand.my, cand.act, o.t) &&
                            survives_darts_h3(*gi, enc.cached_lm, self_now, cand, proj.fd_future, 3)) {
                            prev_act = cand; saved = true; break;
                        }
                    }
                }
                if (!saved && mask[5]) {
                    prev_act = enc.decode_action(0, 5, 0, 0, o);
                    saved = true;
                }
                if (!saved && mask[3]) {
                    for (int k = 0; k < apex_rl_v6::NUM_MOVE; ++k) {
                        if (mv_ord[size_t(k)] == 0) continue;
                        dart::Action cand = enc.decode_action(mv_ord[size_t(k)], dart::A_DASH, 0, 0, o);
                        if (exact_dash_safe(*gi, enc.cached_lm, self_now, cand.ax, cand.ay, o.t) &&
                            survives_darts_h3(*gi, enc.cached_lm, self_now, cand, proj.fd_future, 3)) {
                            prev_act = cand; break;
                        }
                    }
                }
            }
        }"""

    decide_body = f"""        if (o.t == 0) prev_act = dart::Action{{}};
        std::array<float, apex_rl_v6::OBS_DIM> feat{{}};
        std::array<uint8_t, apex_rl_v6::NUM_ACT> mask{{}};
        enc.encode(o, feat, mask, o.t > 0 ? &prev_act : nullptr);
        const apex_rl_v6::NetOut out = net.eval(feat.data());
        int mv = 0, ac = 0, am = 0, ds = 0;
        float bmv = -1e30f, bac = -1e30f, bam = -1e30f, bds = -1e30f;
        for (int i = 0; i < apex_rl_v6::NUM_MOVE; ++i) if (out.move_logits[size_t(i)] > bmv) {{ bmv = out.move_logits[size_t(i)]; mv = i; }}
        for (int i = 0; i < apex_rl_v6::NUM_ACT; ++i) if (mask[size_t(i)] && out.act_logits[size_t(i)] > bac) {{ bac = out.act_logits[size_t(i)]; ac = i; }}
        for (int i = 0; i < apex_rl_v6::NUM_AIM; ++i) if (out.aim_logits[size_t(i)] > bam) {{ bam = out.aim_logits[size_t(i)]; am = i; }}
        for (int i = 0; i < apex_rl_v6::NUM_DASH; ++i) if (out.dash_logits[size_t(i)] > bds) {{ bds = out.dash_logits[size_t(i)]; ds = i; }}
        prev_act = enc.decode_action(mv, ac, am, ds, o);{veto_block}
        return prev_act;"""

    bot_main = f"""
struct ApexBot {{
    apex_rl_v6::Encoder enc;
    apex_rl_v6::BoomerangNetInfer net;
    dart::Action prev_act{{}};
    const dart::GameInfo* gi = nullptr;
{veto_helper}
    void init(const dart::GameInfo& ginfo) {{
        gi = &ginfo;
        prev_act = dart::Action{{}};
        enc.init(ginfo);
        if (!net.loaded) apex_weights::load_into(net);
    }}

    dart::Action decide(const dart::Obs& o) {{
{decide_body}
    }}
}};

DART_MAIN(ApexBot)
"""

    full = "\n".join([header, obs_hpp, net_hpp, w_txt, bot_main])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(full, encoding="utf-8", newline="\n")

    n_chars = len(full)
    n_bytes = len(full.encode("utf-8"))
    print(f"Built {args.out}: chars={n_chars:,}/262,144  bytes={n_bytes:,}/1,048,576  weights={w_stats}", flush=True)
    assert n_chars <= 262144, f"Exceeded 262,144 Unicode char limit: {n_chars}"
    assert n_bytes <= 1048576, f"Exceeded 1,048,576 UTF-8 byte limit: {n_bytes}"


if __name__ == "__main__":
    main()
