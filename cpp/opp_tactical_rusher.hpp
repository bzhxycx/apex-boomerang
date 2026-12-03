#pragma once
#define DART_NO_MAIN
#include "dart.hpp"
#include "obs_encoder_v6.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>

namespace opp_tactical_rusher {

struct TacticalRusher {
    const dart::GameInfo* gi = nullptr;
    dart::Player last_foe{};
    bool have_foe = false;
    dart::i64 seen_at = 0;
    dart::i64 last_blocked_t = -10000;
    dart::i64 last_clash_t = -10000;
    dart::Dart prev_my_dart{};
    int cached_phase = -1;
    dart::Map cached_lm{};
    uint64_t rng_s = 1;
    double aggro = 0.65;
    double lead_bias = 0.85;
    int strafe_sign = 1;

    uint64_t next_u64() {
        uint64_t z = (rng_s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    double rand01() {
        return double(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    void init(const dart::GameInfo& ginfo) {
        gi = &ginfo;
        have_foe = false;
        seen_at = 0;
        last_blocked_t = -10000;
        last_clash_t = -10000;
        prev_my_dart = dart::Dart{};
        cached_phase = -1;
        const int fs = 1 - ginfo.seat;
        last_foe = dart::Player{};
        last_foe.x = ginfo.spx[fs];
        last_foe.y = ginfo.spy[fs];
        last_foe.alive = 1;
        rng_s = uint64_t(ginfo.spx[ginfo.seat] * 1315423911LL) ^
                uint64_t(ginfo.spy[ginfo.seat] * 2654435761LL) ^
                uint64_t(ginfo.seat + 7);
        aggro = 0.45 + 0.45 * rand01();
        lead_bias = 0.65 + 0.40 * rand01();
        strafe_sign = (next_u64() & 1ULL) ? 1 : -1;
    }

    bool exact_dash_safe(const dart::Player& s0, dart::i64 ax, dart::i64 ay, dart::i64 t) const {
        const auto& cf = gi->cfg;
        dart::i64 ux = 0, uy = 0;
        if (!dart::scale_to(ax, ay, dart::UNIT, ux, uy)) return false;
        dart::i64 cx = s0.x, cy = s0.y, vx = s0.vx, vy = s0.vy;
        dart::i64 st = t;
        for (dart::i64 k = 0; k < cf.dash_pre; ++k) {
            dart::i64 dvx = -vx, dvy = -vy;
            dart::cap_len(dvx, dvy, cf.acc);
            vx += dvx; vy += dvy;
            dart::move_body(cached_lm, cf.body_r, cx, cy, vx, vy);
            if (dart::cell_of_point(cf, gi->M(), cx, cy, st) == dart::C_PIT) return false;
            ++st;
        }
        const dart::i64 dvx = dart::rdiv(ux * cf.dash_v, dart::UNIT);
        const dart::i64 dvy = dart::rdiv(uy * cf.dash_v, dart::UNIT);
        dart::i64 svx = dvx, svy = dvy;
        for (dart::i64 k = 0; k < cf.dash_t; ++k) {
            svx = dvx; svy = dvy;
            dart::move_body(cached_lm, cf.body_r, cx, cy, svx, svy);
            if (k == cf.dash_t - 1 && dart::cell_of_point(cf, gi->M(), cx, cy, st) == dart::C_PIT) return false;
            ++st;
        }
        vx = dart::rdiv(svx * cf.run_v, std::max<dart::i64>(1, cf.dash_v));
        vy = dart::rdiv(svy * cf.run_v, std::max<dart::i64>(1, cf.dash_v));
        for (dart::i64 k = 0; k < cf.dash_post; ++k) {
            dart::i64 pv = -vx, pw = -vy;
            dart::cap_len(pv, pw, cf.acc);
            vx += pv; vy += pw;
            dart::move_body(cached_lm, cf.body_r, cx, cy, vx, vy);
            if (dart::cell_of_point(cf, gi->M(), cx, cy, st) == dart::C_PIT) return false;
            ++st;
        }
        return dart::cell_of_point(cf, gi->M(), cx, cy, st + 2) != dart::C_PIT;
    }

    double dart_clearance(dart::i64 tx, dart::i64 ty, const std::array<apex_rl_v6::DartSeg, 8>& segs) const {
        double min_d = 1e9;
        for (int k = 0; k < 5; ++k) {
            if (!segs[size_t(k)].flying) continue;
            const double x0 = double(segs[size_t(k)].x0), y0 = double(segs[size_t(k)].y0);
            const double x1 = double(segs[size_t(k)].x1), y1 = double(segs[size_t(k)].y1);
            const double dx = x1 - x0, dy = y1 - y0;
            const double dd = dx * dx + dy * dy;
            double u = 0.0;
            if (dd > 1.0) u = std::clamp(((double(tx) - x0) * dx + (double(ty) - y0) * dy) / dd, 0.0, 1.0);
            const double d = std::hypot(double(tx) - (x0 + u * dx), double(ty) - (y0 + u * dy));
            min_d = std::min(min_d, d);
        }
        return min_d;
    }

    bool find_best_kick_aim(const dart::Player& self, const dart::Player& foe, dart::i64 t, dart::i64& ox, dart::i64& oy) const {
        const auto& cf = gi->cfg;
        const dart::i64 fx = foe.x + foe.vx, fy = foe.y + foe.vy;
        const double base_ang = std::atan2(double(fy - self.y), double(fx - self.x));
        double best_sc = -1e9;
        bool found = false;
        for (int k = -4; k <= 4; ++k) {
            const double ang = base_ang + double(k) * 0.22;
            const dart::i64 ux = std::llround(std::cos(ang) * 1000.0);
            const dart::i64 uy = std::llround(std::sin(ang) * 1000.0);
            dart::i64 kx = 0, ky = 0;
            if (!dart::scale_to(ux, uy, cf.kick_v, kx, ky)) continue;
            // Kick cone checks foe direction dot kick dir >= kick_cos / 1000
            const double fl = std::hypot(double(fx - self.x), double(fy - self.y));
            if (fl > 1.0) {
                const double dot = ((double(fx - self.x) / fl) * std::cos(ang) + (double(fy - self.y) / fl) * std::sin(ang));
                if (dot < double(cf.kick_cos) * 0.001 + 0.05) continue;
            }
            dart::i64 sx = fx, sy = fy, svx = kx, svy = ky;
            bool pit = false;
            int steps_to_pit = 99;
            for (int st = 0; st < cf.kick_stun; ++st) {
                dart::i64 pvx = svx, pvy = svy;
                dart::move_body(cached_lm, cf.body_r, sx, sy, pvx, pvy);
                svx = dart::rdiv(pvx * cf.kick_keep, 1000);
                svy = dart::rdiv(pvy * cf.kick_keep, 1000);
                if (dart::cell_of_point(cf, gi->M(), sx, sy, t + cf.kick_pre + st + 1) == dart::C_PIT) {
                    pit = true;
                    steps_to_pit = st;
                    break;
                }
            }
            double sc = pit ? (1000.0 - 20.0 * steps_to_pit) : std::hypot(double(sx - self.x), double(sy - self.y)) * 0.01;
            if (sc > best_sc) {
                best_sc = sc;
                ox = ux; oy = uy;
                found = true;
            }
        }
        return found;
    }

    dart::Action decide(const dart::Obs& o) {
        const auto& cf = gi->cfg;
        const auto& m = gi->M();
        const int foe_seat = 1 - o.seat;
        const auto& self = o.me();
        const auto& md = o.my_dart();
        const auto& vis_foe = o.p[foe_seat];

        if ((o.t % 67) == 0 && rand01() < 0.35) strafe_sign = -strafe_sign;
        if (o.t > 0 && dart::dart_flying(prev_my_dart.st) && md.st == dart::D_GROUND) {
            const double sp = std::hypot(double(md.x - prev_my_dart.x), double(md.y - prev_my_dart.y));
            if (sp < double(cf.dart_v) + 50.0) {
                const double df = std::hypot(double(md.x - last_foe.x), double(md.y - last_foe.y));
                if (df < double(cf.slash_reach + 1100)) last_blocked_t = o.t;
                else last_clash_t = o.t;
            }
        }
        prev_my_dart = md;

        if (vis_foe.vis) {
            last_foe = vis_foe;
            have_foe = true;
            seen_at = o.t;
        }
        const int ph = (o.t < cf.col_start) ? 0 : (1 + int((o.t - cf.col_start) / std::max<dart::i64>(1, cf.col_every)));
        if (ph != cached_phase) {
            cached_lm = dart::live_map(cf, m, o.t);
            cached_phase = ph;
        }
        const bool dropped = ((o.t - last_blocked_t) <= cf.delay || (o.t - last_clash_t) <= cf.delay);
        const auto proj = apex_rl_v6::project_foe_to_now(*gi, cached_lm, o, last_foe, have_foe, dropped);
        const auto& foe = proj.foe;
        const auto& fd = proj.fd;

        const bool self_armed = (md.st == dart::D_HAND);
        const bool free_st = (self.st == dart::S_FREE || self.st == dart::S_RECALL);
        const bool can_dc = (cf.dash_slash && self.st == dart::S_DASH &&
                             self.timer > cf.dash_post && self.timer <= cf.dash_t + cf.dash_post);
        const bool los = !dart::wall_between(cached_lm, self.x, self.y, foe.x, foe.y);
        const double dx = double(foe.x - self.x), dy = double(foe.y - self.y);
        const double dist = std::hypot(dx, dy);
        const double ux = dist > 1.0 ? dx / dist : 1.0;
        const double uy = dist > 1.0 ? dy / dist : 0.0;

        dart::Action act{};
        const double danger_r = double(cf.body_r + cf.dart_r + 120);
        const auto& s0 = proj.fd_future[0];
        const auto& s1 = proj.fd_future[1];
        const auto& s2 = proj.fd_future[2];
        const bool dart_threat = (s0.flying || s1.flying || s2.flying) &&
                                 dart_clearance(self.x + self.vx * 2, self.y + self.vy * 2, proj.fd_future) < danger_r + 350.0;

        // 1. Dash-cancel melee punish (slash if armed, kick if unarmed & enemy not stun-immune)
        if (can_dc && have_foe && foe.inv == 0) {
            const dart::i64 fx = foe.x + foe.vx, fy = foe.y + foe.vy;
            const double dc_d = std::hypot(double(fx - self.x), double(fy - self.y));
            if (self_armed && dc_d <= double(cf.slash_reach - 35) && !dart::wall_between(cached_lm, self.x, self.y, fx, fy)) {
                act.act = dart::A_MELEE;
                act.ax = std::clamp<dart::i64>(fx - self.x, -1000000, 1000000);
                act.ay = std::clamp<dart::i64>(fy - self.y, -1000000, 1000000);
                return act;
            }
            if (!self_armed && dc_d <= double(cf.kick_reach - 35) &&
                !(foe.st == dart::S_STUN || (foe.st == dart::S_FREE && foe.timer > 0)) &&
                !dart::wall_between(cached_lm, self.x, self.y, fx, fy)) {
                dart::i64 kax = fx - self.x, kay = fy - self.y;
                find_best_kick_aim(self, foe, o.t, kax, kay);
                act.act = dart::A_MELEE;
                act.ax = kax;
                act.ay = kay;
                return act;
            }
        }

        // 2. Exact t+1 block of incoming enemy dart
        if (self_armed && free_st && cf.block && s0.flying && dart::dart_flying(s0.st)) {
            dart::i64 px = self.x, py = self.y, vx = self.vx, vy = self.vy;
            for (int k = 0; k < 2; ++k) {
                dart::i64 dvx = -vx, dvy = -vy;
                dart::cap_len(dvx, dvy, cf.acc);
                vx += dvx; vy += dvy;
                dart::move_body(cached_lm, cf.body_r, px, py, vx, vy);
            }
            const double bd = std::hypot(double(s0.x1 - px), double(s0.y1 - py));
            const bool hits_now = dart::seg_near_origin(s0.x0 - self.x, s0.y0 - self.y, s0.x1 - px, s0.y1 - py, cf.body_r + cf.dart_r + 10);
            const bool threatens = (s1.flying && dart::seg_near_origin(s1.x0 - px, s1.y0 - py, s1.x1 - px, s1.y1 - py, cf.body_r + cf.dart_r + 220)) ||
                                   bd <= double(cf.body_r + cf.dart_r + 240);
            if (!hits_now && threatens && bd <= double(cf.slash_reach - 30) &&
                !dart::wall_between(cached_lm, px, py, s0.x1, s0.y1) &&
                dart::standable(*gi, px, py, o.t + cf.slash_pre + cf.slash_post)) {
                act.act = dart::A_MELEE;
                act.ax = std::clamp<dart::i64>(s0.x1 - px, -1000000, 1000000);
                act.ay = std::clamp<dart::i64>(s0.y1 - py, -1000000, 1000000);
                return act;
            }
        }

        // 3. Free melee (lethal slash or pit/punish kick)
        if (free_st && have_foe && foe.inv == 0) {
            const dart::i64 fx = foe.x + foe.vx, fy = foe.y + foe.vy;
            const double fd_now = std::hypot(double(fx - self.x), double(fy - self.y));
            if (self_armed && fd_now <= double(cf.slash_reach - 55) &&
                !dart::wall_between(cached_lm, self.x, self.y, fx, fy) &&
                dart::standable(*gi, self.x, self.y, o.t + cf.slash_pre + cf.slash_post)) {
                act.act = dart::A_MELEE;
                act.ax = std::clamp<dart::i64>(fx - self.x, -1000000, 1000000);
                act.ay = std::clamp<dart::i64>(fy - self.y, -1000000, 1000000);
                return act;
            }
            if (!self_armed && fd_now <= double(cf.kick_reach - 55) &&
                !(foe.st == dart::S_STUN || (foe.st == dart::S_FREE && foe.timer > 0)) &&
                !dart::wall_between(cached_lm, self.x, self.y, fx, fy) &&
                dart::standable(*gi, self.x, self.y, o.t + cf.kick_pre + cf.kick_post)) {
                dart::i64 kax = fx - self.x, kay = fy - self.y;
                find_best_kick_aim(self, foe, o.t, kax, kay);
                act.act = dart::A_MELEE;
                act.ax = kax;
                act.ay = kay;
                return act;
            }
        }

        // 4. Aggressive DASH patterns:
        //    (a) Evade imminent dart if walking can't clear it
        //    (b) Pick dropped dart -> dash-cancel slash if enemy nearby / slashed
        //    (c) Mid-range dash-kick punish into throw / stun / recall
        if (free_st && self.cd == 0 && have_foe) {
            if (dart_threat) {
                const double p1x = -uy, p1y = ux;
                for (int sgn : {strafe_sign, -strafe_sign}) {
                    const dart::i64 dax = std::llround((sgn * p1x - 0.15 * ux) * 1000.0);
                    const dart::i64 day = std::llround((sgn * p1y - 0.15 * uy) * 1000.0);
                    if (exact_dash_safe(self, dax, day, o.t)) {
                        act.act = dart::A_DASH;
                        act.ax = dax;
                        act.ay = day;
                        return act;
                    }
                }
            }
            if (!self_armed && md.st == dart::D_GROUND) {
                const double dm = std::hypot(double(md.x - self.x), double(md.y - self.y));
                if (dm >= 900.0 && dm <= double(cf.dash_t * cf.dash_v + cf.pick_r - 100)) {
                    const dart::i64 dax = std::clamp<dart::i64>(md.x - self.x, -1000000, 1000000);
                    const dart::i64 day = std::clamp<dart::i64>(md.y - self.y, -1000000, 1000000);
                    if (exact_dash_safe(self, dax, day, o.t)) {
                        act.act = dart::A_DASH;
                        act.ax = dax;
                        act.ay = day;
                        return act;
                    }
                }
            }
            const bool foe_vuln_rush = (foe.st == dart::S_RECALL || foe.st == dart::S_SLASHED ||
                                        foe.st == dart::S_KICKED || foe.st == dart::S_THROWN || foe.st == dart::S_THROW);
            const bool want_rush = (!self_armed && dist >= 1650.0 && dist <= 3950.0 && los &&
                                    (foe_vuln_rush || (dist <= 3200.0 && rand01() < 0.28 * aggro))) ||
                                   (self_armed && dist >= 1800.0 && dist <= 3700.0 && los &&
                                    (foe.st == dart::S_SLASHED || foe.st == dart::S_KICKED || foe.st == dart::S_STUN));
            if (want_rush) {
                const dart::i64 dax = std::clamp<dart::i64>(foe.x + foe.vx * 4 - self.x, -1000000, 1000000);
                const dart::i64 day = std::clamp<dart::i64>(foe.y + foe.vy * 4 - self.y, -1000000, 1000000);
                if (exact_dash_safe(self, dax, day, o.t)) {
                    act.act = dart::A_DASH;
                    act.ax = dax;
                    act.ay = day;
                    return act;
                }
            }
        }

        // 5. Armed lethal/pressure THROW (punishes RECALL, STUN, SLASHED, linear walk < 4600mm)
        if (self_armed && free_st && have_foe && los && !dart_threat && dart::standable(*gi, self.x, self.y, o.t + cf.throw_pre + cf.throw_post)) {
            const bool must_punish = (foe.st == dart::S_STUN || foe.st == dart::S_RECALL ||
                                      foe.st == dart::S_SLASHED || foe.st == dart::S_KICKED || foe.st == dart::S_THROWN);
            const bool open_snipe = (dist < 4300.0 && (must_punish || rand01() < (dist < 2800.0 ? 0.52 : 0.24) * aggro));
            if (open_snipe && dist <= double(cf.range - 300)) {
                const double trv = dist / std::max(100.0, 0.82 * double(cf.dart_v));
                const double lead_t = must_punish ? (double(cf.throw_pre) + 0.35 * trv) : (double(cf.throw_pre) + lead_bias * trv);
                const double tx = double(foe.x) + double(foe.vx) * lead_t - double(self.x);
                const double ty = double(foe.y) + double(foe.vy) * lead_t - double(self.y);
                const double ang = std::atan2(ty, tx) + (must_punish ? 0.0 : (rand01() - 0.5) * 0.16);
                act.act = dart::A_THROW;
                act.ax = std::llround(std::cos(ang) * 1000.0);
                act.ay = std::llround(std::sin(ang) * 1000.0);
                act.mx = std::llround((strafe_sign * (-uy) - 0.2 * ux) * 1000.0);
                act.my = std::llround((strafe_sign * ux - 0.2 * uy) * 1000.0);
                return act;
            }
        }

        // 6. RECALL when dart far/inaccessible & safe from LOS snipe
        if (!self_armed && free_st && cf.recall && (md.st == dart::D_GROUND || md.st == dart::D_RISE)) {
            const double dm = std::hypot(double(md.x - self.x), double(md.y - self.y));
            const bool safe_recall_spot = dart::standable(*gi, self.x, self.y, o.t + cf.recall_pre + 2) &&
                                          (!los || fd.st != dart::D_HAND || dist > 3800.0 || foe.st == dart::S_STUN);
            if (md.st == dart::D_RISE || (safe_recall_spot && dm > 1700.0 && !dart_threat)) {
                act.act = dart::A_RECALL;
                return act;
            }
        }

        // 7. Tactical movement: avoid pits/collapses/darts, close or kite/pick/cross-slice D_CALL
        double goal_x = double(m.width()) * 0.5, goal_y = double(m.height()) * 0.5;
        if (md.st == dart::D_GROUND) {
            goal_x = double(md.x);
            goal_y = double(md.y);
        } else if (md.st == dart::D_CALL || md.st == dart::D_BACK) {
            // Pull enemy between dart and self
            const double cx = double(self.x - md.x), cy = double(self.y - md.y);
            const double cl = std::max(1.0, std::hypot(cx, cy));
            goal_x = double(self.x) + strafe_sign * (-cy / cl) * 900.0;
            goal_y = double(self.y) + strafe_sign * (cx / cl) * 900.0;
        } else if (have_foe) {
            const double ideal_d = self_armed ? 2550.0 : 3400.0;
            const double radial = (dist > ideal_d + 350.0) ? 1.0 : ((dist < ideal_d - 350.0) ? -1.0 : 0.0);
            goal_x = double(self.x) + (radial * ux + 0.85 * strafe_sign * (-uy)) * 1200.0;
            goal_y = double(self.y) + (radial * uy + 0.85 * strafe_sign * ux) * 1200.0;
        }

        double best_sc = -1e18;
        int best_mx = 0, best_my = 0;
        for (int k = 0; k < 17; ++k) {
            dart::i64 cmx = 0, cmy = 0;
            if (k > 0) {
                const double a = double(k - 1) * apex_rl_v6::TWO_PI / 16.0;
                cmx = std::llround(std::cos(a) * 1000.0);
                cmy = std::llround(std::sin(a) * 1000.0);
            }
            dart::i64 px = self.x, py = self.y, vx = self.vx, vy = self.vy;
            dart::i64 tvx = 0, tvy = 0;
            if (cmx || cmy) dart::scale_to(cmx, cmy, cf.run_v, tvx, tvy);
            bool safe = true;
            double sc = 0.0;
            for (int s = 1; s <= 4; ++s) {
                dart::i64 dvx = tvx - vx, dvy = tvy - vy;
                dart::cap_len(dvx, dvy, cf.acc);
                vx += dvx; vy += dvy;
                dart::move_body(cached_lm, cf.body_r, px, py, vx, vy);
                if (dart::cell_of_point(cf, m, px, py, o.t + s + 1) == dart::C_PIT) {
                    safe = false;
                    break;
                }
                if (s == 2 && dart_threat) {
                    const double dc = dart_clearance(px, py, proj.fd_future);
                    if (dc < danger_r) sc -= (danger_r - dc) * 5.0;
                }
            }
            if (!safe) continue;
            if (!dart::standable(*gi, px, py, o.t + 14)) sc -= 1200.0;
            const double gd = std::hypot(double(px) - goal_x, double(py) - goal_y);
            sc -= gd * 0.25;
            const double cd_map = std::hypot(double(px) - double(m.width()) * 0.5, double(py) - double(m.height()) * 0.5);
            if (o.t > cf.col_start - 50) sc -= cd_map * 0.15;
            if (sc > best_sc) {
                best_sc = sc;
                best_mx = int(cmx);
                best_my = int(cmy);
            }
        }
        act.mx = best_mx;
        act.my = best_my;
        return act;
    }
};

struct Wrapper final : public ::OppBotBase {
    TacticalRusher bot;
    const dart::GameInfo* gip = nullptr;
    void init(const dart::GameInfo& gi) override {
        gip = &gi;
        bot.init(gi);
    }
    dart::Action decide(const dart::Obs& o) override {
        return bot.decide(o);
    }
};

inline std::unique_ptr<::OppBotBase> create() {
    return std::make_unique<Wrapper>();
}

} // namespace opp_tactical_rusher
