#pragma once
// Shared C++17 observation encoder & factored action decoder for Boomerang 1v1 RL + Hybrid Shield.
// Used identically by rl/dart_vec_env.cpp and dist/player.cpp for zero train/inference skew.

#include "dart.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace apex_rl_v6 {

constexpr int OBS_DIM = 288;
constexpr int NUM_MOVE = 17; // 0: stop, 1..16: 22.5 deg ego dirs
constexpr int NUM_ACT = 6;   // 0: NONE, 1: THROW, 2: MELEE, 3: DASH, 4: RECALL, 5: A_BLOCK
constexpr int NUM_AIM = 25;  // 0: smart auto-aim, 1..16: -22.5..+22.5 (3 deg), 17..24: wide +/-37.5..82.5 deg
constexpr int NUM_DASH = 17; // 0: follow move dir, 1..16: 22.5 deg ego dash dirs
constexpr double TWO_PI = 6.28318530717958647692528676656;
constexpr double WIDE_AIM_DEG[8] = {-82.5, -67.5, -52.5, -37.5, 37.5, 52.5, 67.5, 82.5};

struct DartSeg {
    dart::i64 x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    dart::i64 st = dart::D_GONE;
    bool flying = false;
};

struct ProjectedFoe {
    dart::Player foe{};
    dart::Dart fd{};
    std::array<DartSeg, 8> fd_future{};
    std::array<std::pair<dart::i64, dart::i64>, 13> my_dart_pos{};
};

inline void advance_foe_and_dart_one_tick(
    const dart::GameInfo& gi,
    const dart::Map& lm,
    dart::Player& F,
    dart::Dart& D,
    dart::i64 sim_t,
    bool passive_damp
) {
    const auto& cf = gi.cfg;
    F.px = F.x;
    F.py = F.y;

    // Movement
    const bool dash_mv = (F.st == dart::S_DASH && F.timer > cf.dash_post && F.timer <= cf.dash_t + cf.dash_post);
    if (dash_mv) {
        dart::i64 vx = dart::rdiv(F.ax * cf.dash_v, dart::UNIT);
        dart::i64 vy = dart::rdiv(F.ay * cf.dash_v, dart::UNIT);
        dart::move_body(lm, cf.body_r, F.x, F.y, vx, vy);
        if (F.timer == cf.dash_post + 1) {
            F.vx = dart::rdiv(vx * cf.run_v, std::max<dart::i64>(1, cf.dash_v));
            F.vy = dart::rdiv(vy * cf.run_v, std::max<dart::i64>(1, cf.dash_v));
        } else {
            F.vx = vx;
            F.vy = vy;
        }
    } else if (F.st == dart::S_STUN) {
        dart::i64 vx = F.vx, vy = F.vy;
        dart::move_body(lm, cf.body_r, F.x, F.y, vx, vy);
        F.vx = dart::rdiv(vx * cf.kick_keep, 1000);
        F.vy = dart::rdiv(vy * cf.kick_keep, 1000);
    } else {
        dart::i64 vx = F.vx, vy = F.vy;
        if (F.st == dart::S_FREE) {
            if (passive_damp) {
                vx = dart::rdiv(vx * 85, 100);
                vy = dart::rdiv(vy * 85, 100);
            }
        } else {
            dart::i64 dvx = -vx, dvy = -vy;
            dart::cap_len(dvx, dvy, cf.acc);
            vx += dvx;
            vy += dvy;
        }
        const dart::i64 ox = F.x, oy = F.y;
        dart::move_body(lm, cf.body_r, F.x, F.y, vx, vy);
        if (F.st == dart::S_FREE && dart::cell_of_point(cf, lm, F.x, F.y, sim_t) == dart::C_PIT) {
            F.x = ox;
            F.y = oy;
            vx = vy = 0;
        }
        F.vx = vx;
        F.vy = vy;
    }

    if (D.st == dart::D_HAND) {
        D.x = F.x;
        D.y = F.y;
        D.vx = F.x - F.px;
        D.vy = F.y - F.py;
    }

    // Timer & action release
    bool fresh = false;
    if (F.st != dart::S_FREE && F.timer > 0) {
        if (F.st == dart::S_RECALL && D.st == dart::D_RISE) D.left = F.timer - 1;
        if (--F.timer <= 0) {
            switch (F.st) {
                case dart::S_RECALL:
                    D.st = dart::D_CALL;
                    D.left = 0;
                    D.age = 0;
                    F.st = dart::S_FREE;
                    F.timer = 0;
                    break;
                case dart::S_THROW:
                    if (!dart::circle_hits_wall(lm, cf.body_r, F.x, F.y)) {
                        D.st = dart::D_OUT;
                        D.x = F.x;
                        D.y = F.y;
                        D.vx = F.ax;
                        D.vy = F.ay;
                        D.left = cf.range;
                        D.age = 0;
                        fresh = true;
                        F.st = dart::S_THROWN;
                        F.timer = cf.throw_post;
                    } else {
                        F.st = dart::S_FREE;
                        F.timer = 0;
                    }
                    break;
                case dart::S_SLASH:
                    F.st = dart::S_SLASHED;
                    F.timer = cf.slash_post;
                    break;
                case dart::S_KICK:
                    F.st = dart::S_KICKED;
                    F.timer = cf.kick_post;
                    break;
                case dart::S_STUN:
                    F.st = dart::S_FREE;
                    F.timer = 2;
                    break;
                default:
                    F.st = dart::S_FREE;
                    F.timer = 0;
                    break;
            }
        }
    }

    // Dart step
    if (dart::dart_flying(D.st) && !fresh) {
        const bool call = (D.st == dart::D_CALL);
        const dart::i64 spd = dart::dart_step_len(cf, D);
        const dart::i64 x0 = D.x, y0 = D.y;
        dart::i64 x1 = x0, y1 = y0;
        bool reach = false;
        ++D.age;
        if (D.st == dart::D_OUT) {
            const dart::i64 m1 = dart::imin(spd, D.left);
            x1 = x0 + dart::rdiv(D.vx * m1, dart::UNIT);
            y1 = y0 + dart::rdiv(D.vy * m1, dart::UNIT);
            D.left -= m1;
        } else if (spd > 0) {
            const dart::i64 gx = F.x - x0, gy = F.y - y0;
            const dart::i64 gl = dart::ilen(gx, gy);
            if (gl <= spd) {
                x1 = F.x;
                y1 = F.y;
                reach = true;
            } else {
                x1 = x0 + dart::rdiv(gx * spd, gl);
                y1 = y0 + dart::rdiv(gy * spd, gl);
            }
        }
        dart::i64 hx = 0, hy = 0;
        const bool wall = (call && cf.recall_wall) ? false : dart::seg_wall(lm, x0, y0, x1, y1, hx, hy);
        if (wall) {
            x1 = hx;
            y1 = hy;
            reach = false;
        }
        if (D.st != dart::D_OUT) {
            D.vx = x1 - x0;
            D.vy = y1 - y0;
        }
        D.x = x1;
        D.y = y1;
        if (wall) {
            D.st = dart::D_GROUND;
            D.left = 0;
            D.age = 0;
            D.vx = D.vy = 0;
        } else if (D.st == dart::D_OUT && D.left <= 0) {
            D.st = dart::D_BACK;
            D.left = 0;
            D.age = 0;
            D.vx = D.vy = 0;
        } else if (D.st != dart::D_OUT) {
            if (reach || dart::seg_near_origin(x0 - F.px, y0 - F.py, x1 - F.x, y1 - F.y, cf.catch_r)) {
                D.st = dart::D_HAND;
                D.x = F.x;
                D.y = F.y;
                D.left = 0;
                D.age = 0;
            }
        }
    }

    if (F.st == dart::S_FREE && F.timer > 0) --F.timer;
    if (F.cd > 0) --F.cd;
}

inline ProjectedFoe project_foe_to_now(
    const dart::GameInfo& gi,
    const dart::Map& lm,
    const dart::Obs& o,
    const dart::Player& last_foe,
    bool have_foe,
    bool dart_recently_dropped
) {
    ProjectedFoe out{};
    const auto& cf = gi.cfg;
    const int foe_seat = 1 - o.seat;
    dart::Player F = o.p[foe_seat].vis ? o.p[foe_seat] : last_foe;
    if (!o.p[foe_seat].vis && !have_foe) {
        F.x = gi.spx[foe_seat];
        F.y = gi.spy[foe_seat];
        F.alive = o.p[foe_seat].alive;
    }
    dart::Dart D = o.d[foe_seat];
    if (D.st == dart::D_HAND) {
        D.x = F.x;
        D.y = F.y;
    }
    if (dart_recently_dropped && dart::dart_flying(D.st)) {
        D.st = dart::D_GROUND;
        D.left = 0;
        D.age = 0;
        D.vx = D.vy = 0;
    }
    const dart::i64 lag = dart::imin(o.t, std::max<dart::i64>(0, cf.delay));
    dart::i64 sim_t = o.t - lag;
    for (dart::i64 s = 0; s < lag; ++s) {
        advance_foe_and_dart_one_tick(gi, lm, F, D, sim_t++, true);
    }
    out.foe = F;
    out.fd = D;

    dart::Player Ff = F;
    dart::Dart Df = D;
    for (int k = 0; k < 8; ++k) {
        DartSeg seg{};
        seg.x0 = Df.x;
        seg.y0 = Df.y;
        const bool was_fly = dart::dart_flying(Df.st);
        const bool might_fire = (Ff.st == dart::S_THROW && Ff.timer <= 1) || (Ff.st == dart::S_RECALL && Ff.timer <= 1);
        advance_foe_and_dart_one_tick(gi, lm, Ff, Df, sim_t++, true);
        seg.x1 = Df.x;
        seg.y1 = Df.y;
        seg.st = Df.st;
        seg.flying = (was_fly && (seg.x0 != seg.x1 || seg.y0 != seg.y1 || dart::dart_flying(Df.st))) ||
                     (!was_fly && might_fire && dart::dart_flying(Df.st));
        out.fd_future[size_t(k)] = seg;
    }
    return out;
}

inline void project_my_dart(
    const dart::GameInfo& gi,
    const dart::Map& lm,
    const dart::Obs& o,
    std::array<std::pair<dart::i64, dart::i64>, 13>& pos
) {
    dart::Player S = o.me();
    dart::Dart D = o.my_dart();
    pos[0] = {D.x, D.y};
    for (int k = 1; k <= 12; ++k) {
        advance_foe_and_dart_one_tick(gi, lm, S, D, o.t + k - 1, true);
        pos[size_t(k)] = {D.x, D.y};
    }
}

struct Encoder {
    struct FoeHist {
        double fx = 0.0, fy = 0.0, fvx = 0.0, fvy = 0.0;
        double dx = 0.0, dy = 0.0, dvx = 0.0, dvy = 0.0;
        bool valid = false;
    };
    const dart::GameInfo* gi = nullptr;
    int map_idx = 0;
    dart::Player last_foe{};
    dart::Player prev_self{};
    bool have_foe = false;
    bool have_self = false;
    dart::i64 seen_at = 0;
    dart::i64 prev_t = -1;
    dart::i64 last_push_t = -10000;
    dart::i64 last_blocked_t = -10000;
    dart::i64 last_clash_t = -10000;
    dart::Dart prev_my_dart{};
    double bx = 1.0, by = 0.0;
    int cached_phase = -1;
    dart::Map cached_lm{};
    std::array<FoeHist, 4> foe_hist{};
    int foe_hist_head = 0;
    ProjectedFoe last_proj{};
    std::array<double, 16> dir16_x{}, dir16_y{};
    std::array<double, 24> dir24_x{}, dir24_y{};
    std::array<double, 12> ray12_x{}, ray12_y{};
    double safe_cx = 0.0, safe_cy = 0.0;

    void init(const dart::GameInfo& game) {
        gi = &game;
        have_foe = false;
        have_self = false;
        seen_at = 0;
        prev_t = -1;
        last_push_t = -10000;
        last_blocked_t = -10000;
        last_clash_t = -10000;
        cached_phase = -1;
        foe_hist.fill(FoeHist{});
        foe_hist_head = 0;
        last_proj = ProjectedFoe{};
        prev_my_dart = dart::Dart{};
        last_foe = dart::Player{};
        prev_self = dart::Player{};
        const int foe_seat = 1 - game.seat;
        last_foe.x = game.spx[foe_seat];
        last_foe.y = game.spy[foe_seat];
        last_foe.alive = 1;
        bx = game.seat ? -1.0 : 1.0;
        by = 0.0;
        for (int i = 0; i < 16; ++i) {
            const double a = i * TWO_PI / 16.0;
            dir16_x[i] = std::cos(a);
            dir16_y[i] = std::sin(a);
        }
        for (int i = 0; i < 24; ++i) {
            const double a = i * TWO_PI / 24.0;
            dir24_x[i] = std::cos(a);
            dir24_y[i] = std::sin(a);
        }
        for (int i = 0; i < 12; ++i) {
            const double a = i * TWO_PI / 12.0;
            ray12_x[i] = std::cos(a);
            ray12_y[i] = std::sin(a);
        }
        map_idx = 0;
        const std::string& nm = game.M().name;
        if (nm.find("yinyang") != std::string::npos) map_idx = 1;
        else if (nm.find("stonecircle") != std::string::npos) map_idx = 2;
        else if (nm.find("skybridge") != std::string::npos) map_idx = 3;
        else if (nm.find("ruins") != std::string::npos) map_idx = 4;
        else if (nm.find("icefloes") != std::string::npos) map_idx = 5;

        const auto& m = game.M();
        double sx_sum = 0.0, sy_sum = 0.0;
        int scnt = 0;
        for (int y = 0; y < m.ny; ++y) {
            for (int x = 0; x < m.nx; ++x) {
                const int c = m.at(x, y);
                if (m.wave(x, y) == -1 && (c == dart::C_FLOOR || c == dart::C_GRASS)) {
                    sx_sum += (double(x) + 0.5) * double(dart::CELL);
                    sy_sum += (double(y) + 0.5) * double(dart::CELL);
                    ++scnt;
                }
            }
        }
        safe_cx = scnt > 0 ? (sx_sum / double(scnt)) : (double(m.width()) * 0.5);
        safe_cy = scnt > 0 ? (sy_sum / double(scnt)) : (double(m.height()) * 0.5);
    }

    static bool check_block_t1_geom(
        const dart::GameInfo& game,
        const dart::Map& lm,
        const dart::Player& self0,
        const dart::Dart& my_d,
        const ProjectedFoe& proj,
        dart::i64 t,
        dart::i64& out_ax,
        dart::i64& out_ay,
        dart::i64& out_px,
        dart::i64& out_py
    ) {
        const auto& cf = game.cfg;
        if (my_d.st != dart::D_HAND || !cf.block) return false;
        if (self0.st != dart::S_FREE && self0.st != dart::S_RECALL) return false;
        const auto& s0 = proj.fd_future[0];
        if (!s0.flying || !dart::dart_flying(s0.st)) return false;
        dart::i64 px0 = self0.x, py0 = self0.y, vx = self0.vx, vy = self0.vy;
        dart::i64 px1 = self0.x, py1 = self0.y;
        for (int k = 0; k < 2; ++k) {
            dart::i64 dvx = -vx, dvy = -vy;
            dart::cap_len(dvx, dvy, cf.acc);
            vx += dvx; vy += dvy;
            if (k == 0) { dart::move_body(lm, cf.body_r, px0, py0, vx, vy); px1 = px0; py1 = py0; }
            else { dart::move_body(lm, cf.body_r, px1, py1, vx, vy); }
        }
        const dart::i64 dx = s0.x1 - px1, dy = s0.y1 - py1;
        const dart::i64 dd = dx * dx + dy * dy;
        const dart::i64 r_lim = cf.slash_reach - 25;
        if (dd <= 0 || dd > r_lim * r_lim) return false;
        if (dart::wall_between(lm, px1, py1, s0.x1, s0.y1)) return false;
        if (!dart::standable(game, px1, py1, t + cf.slash_pre + cf.slash_post)) return false;
        if (dart::seg_near_origin(s0.x0 - self0.x, s0.y0 - self0.y, s0.x1 - px0, s0.y1 - py0, cf.body_r + cf.dart_r + 10)) {
            return false;
        }
        out_ax = std::clamp<dart::i64>(dx, -1000000, 1000000);
        out_ay = std::clamp<dart::i64>(dy, -1000000, 1000000);
        out_px = px1;
        out_py = py1;
        return true;
    }

    static float bounded(double x) {
        if (!std::isfinite(x)) return 0.0f;
        return float(std::clamp(x, -2.0, 2.0));
    }

    void update_side_channels(const dart::Obs& o, const dart::Action* prev_action) {
        const auto& cf = gi->cfg;
        const auto& self = o.me();
        const auto& md = o.my_dart();
        if (have_self && o.t == prev_t + 1) {
            // 0-delay own-dart drop detection (blocked vs clashed)
            if (dart::dart_flying(prev_my_dart.st) && md.st == dart::D_GROUND) {
                const double speed_est = std::hypot(double(md.x - prev_my_dart.x), double(md.y - prev_my_dart.y));
                if (speed_est < double(cf.dart_v) + 50.0) {
                    const double df = std::hypot(double(md.x - last_foe.x), double(md.y - last_foe.y));
                    if (df < double(cf.slash_reach + 1100)) last_blocked_t = o.t;
                    else last_clash_t = o.t;
                }
            }
            // 0-delay body push heuristic (unexplained displacement when free/moving)
            if (prev_action && (prev_self.st == dart::S_FREE || prev_self.st == dart::S_THROW)) {
                const double dv = std::hypot(double(self.x - prev_self.x - self.vx), double(self.y - prev_self.y - self.vy));
                if (dv > 14.0 && dv < double(cf.body_r + 45)) {
                    last_push_t = o.t;
                }
            }
        }
        prev_my_dart = md;
    }

    void encode_core(
        const dart::Obs& o,
        const dart::Map& lm,
        const ProjectedFoe& proj,
        bool see,
        bool have_foe_in,
        dart::i64 seen_at_in,
        double edvx,
        double edvy,
        bool consecutive,
        const dart::Player& prev_s,
        dart::i64 lp_t,
        dart::i64 lb_t,
        dart::i64 lc_t,
        const std::array<FoeHist, 4>& fh_arr,
        int fh_head,
        double cur_bx,
        double cur_by,
        std::array<float, OBS_DIM>& f,
        double& out_bx,
        double& out_by,
        double& out_fd_vx_real,
        double& out_fd_vy_real,
        bool& out_loc1
    ) const {
        const auto& m = gi->M();
        const auto& cf = gi->cfg;
        const int foe_seat = 1 - o.seat;
        const auto& self = o.me();
        const auto& foe = proj.foe;
        const double dx = double(foe.x - self.x);
        const double dy = double(foe.y - self.y);
        const double range = std::hypot(dx, dy);
        double lbx = cur_bx, lby = cur_by;
        if (range > 1.0) {
            lbx = dx / range;
            lby = dy / range;
        }
        out_bx = lbx;
        out_by = lby;

        int n = 0;
        auto add = [&](double z) { f[size_t(n++)] = bounded(z); };
        auto vec_ego = [&](double x, double y, double scale) {
            add((x * lbx + y * lby) / scale);
            add((-x * lby + y * lbx) / scale);
        };

        // 1. Self body (28 dims)
        const bool can_dash_cancel = (cf.dash_slash && self.st == dart::S_DASH &&
                                      self.timer > cf.dash_post && self.timer <= cf.dash_t + cf.dash_post);
        const bool free_st = (self.st == dart::S_FREE || self.st == dart::S_RECALL);
        const bool dash_ready = (free_st && self.cd == 0);
        const bool self_armed = (o.my_dart().st == dart::D_HAND);
        const bool los_clear = !dart::wall_between(lm, self.x, self.y, foe.x, foe.y);
        const bool foe_snipe_zone = (have_foe_in && range < 3800.0 && los_clear && proj.fd.st == dart::D_HAND);
        const bool foe_melee_zone = (have_foe_in && range < 1850.0);

        add(foe_snipe_zone ? 1.0 : 0.0);
        for (int st = 0; st < 11; ++st) add(self.st == st ? 1.0 : 0.0);
        vec_ego(double(self.vx), double(self.vy), 700.0);
        vec_ego(consecutive ? double(self.vx - prev_s.vx) : 0.0,
                consecutive ? double(self.vy - prev_s.vy) : 0.0, 500.0);
        const double sface = double(self.face) * TWO_PI / 36000.0;
        vec_ego(std::cos(sface), std::sin(sface), 1.0);
        vec_ego(double(self.ax), double(self.ay), 1000.0);
        add(double(self.timer) / 24.0);
        add(double(self.cd) / 45.0);
        add(double(self.expose) / 20.0);
        add(std::hypot(double(self.vx), double(self.vy)) / 1000.0);
        add(can_dash_cancel ? 1.0 : 0.0);
        add(dash_ready ? 1.0 : 0.0);
        add(self_armed ? 1.0 : 0.0);
        add(los_clear ? 1.0 : 0.0);

        // 2. Foe body + zero-delay side channels (32 dims)
        add(foe_melee_zone ? 1.0 : 0.0);
        add(see ? 1.0 : 0.0);
        add(have_foe_in ? std::min(1.0, double(o.t - seen_at_in) / 40.0) : 1.0);
        for (int st = 0; st < 11; ++st) add((have_foe_in && foe.st == st) ? 1.0 : 0.0);
        add(range / 12000.0);
        add(std::exp(-range / 3000.0));
        vec_ego(double(foe.vx), double(foe.vy), 700.0);
        vec_ego(edvx, edvy, 500.0);
        const double fface = double(foe.face) * TWO_PI / 36000.0;
        vec_ego(have_foe_in ? std::cos(fface) : 0.0, have_foe_in ? std::sin(fface) : 0.0, 1.0);
        vec_ego(double(foe.ax), double(foe.ay), 1000.0);
        add(double(foe.timer) / 24.0);
        add(double(foe.cd) / 45.0);
        add(double(foe.expose) / 20.0);
        add(std::hypot(double(foe.vx), double(foe.vy)) / 1000.0);
        add((o.t - lp_t <= 4) ? (1.0 - double(o.t - lp_t) / 4.0) : 0.0);
        add((o.t - lb_t <= 10) ? (1.0 - double(o.t - lb_t) / 10.0) : 0.0);
        add((o.t - lc_t <= 10) ? (1.0 - double(o.t - lc_t) / 10.0) : 0.0);
        add(((double(self.vx - foe.vx) * lbx) + (double(self.vy - foe.vy) * lby)) / 700.0);

        // 3. Both darts at t_now (18 * 2 = 36 dims)
        const dart::Dart ds[2] = {o.d[o.seat], proj.fd};
        const bool located[2] = {
            ds[0].st != dart::D_GONE,
            ds[1].st != dart::D_GONE && (see || ds[1].st != dart::D_HAND || o.d[foe_seat].st != dart::D_HAND)
        };
        out_loc1 = located[1];
        double fd_vx_real = 0.0, fd_vy_real = 0.0;
        for (int i = 0; i < 2; ++i) {
            const auto& d = ds[i];
            const bool pos_ok = located[i];
            for (int st = 0; st < 7; ++st) add(d.st == st ? 1.0 : 0.0);
            add(pos_ok ? 1.0 : 0.0);
            const double rdx = pos_ok ? double(d.x - self.x) : 0.0;
            const double rdy = pos_ok ? double(d.y - self.y) : 0.0;
            vec_ego(rdx, rdy, 8000.0);
            double dvx = double(d.vx), dvy = double(d.vy);
            if (d.st == dart::D_OUT) {
                const double spd = double(dart::dart_step_len(cf, d));
                dvx = double(d.vx) * spd / 1000.0;
                dvy = double(d.vy) * spd / 1000.0;
            }
            if (i == 1) { fd_vx_real = dvx; fd_vy_real = dvy; }
            vec_ego(dvx, dvy, 1000.0);
            add(double(d.left) / (d.st == dart::D_RISE ? 24.0 : 7200.0));
            add(double(d.age) / 24.0);
            const double dspd = std::hypot(dvx, dvy);
            add(dspd / 1000.0);
            add(pos_ok ? std::hypot(rdx, rdy) / 8000.0 : 0.0);
            add(pos_ok ? std::hypot(double(d.x - foe.x), double(d.y - foe.y)) / 8000.0 : 0.0);
            double min_app = 2000.0;
            if (pos_ok && dspd > 10.0) {
                const double ux = dvx / dspd, uy = dvy / dspd;
                const double pv = -(rdx * ux + rdy * uy);
                if (pv > 0.0 && pv < 4000.0) {
                    min_app = std::hypot(rdx + ux * pv, rdy + uy * pv);
                } else {
                    min_app = std::hypot(rdx, rdy);
                }
            }
            add(pos_ok ? std::min(2000.0, min_app) / 2000.0 : 1.0);
        }
        out_fd_vx_real = fd_vx_real;
        out_fd_vy_real = fd_vy_real;

        // 4. Multi-horizon exact simulated forecasts & center vectors (24 dims)
        const double width = double(m.width());
        const double height = double(m.height());
        const double side = o.seat ? -1.0 : 1.0;
        for (int h : {2, 6, 12}) {
            vec_ego(double(foe.x) + h * double(foe.vx) - double(self.x + h * self.vx),
                    double(foe.y) + h * double(foe.vy) - double(self.y + h * self.vy), 8000.0);
        }
        for (int h : {2, 6, 12}) {
            const auto mp = proj.my_dart_pos[size_t(h)];
            vec_ego(located[0] ? (double(mp.first) - double(self.x + h * self.vx)) : 0.0,
                    located[0] ? (double(mp.second) - double(self.y + h * self.vy)) : 0.0, 8000.0);
        }
        for (int h : {2, 6, 12}) {
            double fx = double(ds[1].x), fy = double(ds[1].y);
            if (h <= 6) {
                fx = double(proj.fd_future[size_t(h - 1)].x1);
                fy = double(proj.fd_future[size_t(h - 1)].y1);
            } else {
                const auto& s7 = proj.fd_future[7];
                fx = double(s7.x1) + (s7.flying ? 4.0 * double(s7.x1 - s7.x0) : 0.0);
                fy = double(s7.y1) + (s7.flying ? 4.0 * double(s7.y1 - s7.y0) : 0.0);
            }
            vec_ego(located[1] ? (fx - double(self.x + h * self.vx)) : 0.0,
                    located[1] ? (fy - double(self.y + h * self.vy)) : 0.0, 8000.0);
        }
        vec_ego(width * 0.5 - double(self.x), height * 0.5 - double(self.y), 8000.0);
        bool can_blk_now = false;
        if (self_armed && free_st && cf.block && proj.fd_future[0].flying && dart::dart_flying(proj.fd_future[0].st)) {
            const auto& s0 = proj.fd_future[0];
            dart::i64 px = self.x, py = self.y, vx = self.vx, vy = self.vy;
            for (int k = 0; k < 2; ++k) {
                dart::i64 dvx = -vx, dvy = -vy;
                dart::cap_len(dvx, dvy, cf.acc);
                vx += dvx; vy += dvy;
                dart::move_body(lm, cf.body_r, px, py, vx, vy);
            }
            const dart::i64 bdx = s0.x1 - px, bdy = s0.y1 - py;
            if (bdx * bdx + bdy * bdy <= (cf.slash_reach - 35) * (cf.slash_reach - 35) &&
                !dart::wall_between(lm, px, py, s0.x1, s0.y1)) {
                can_blk_now = true;
            }
        }
        const bool foe_dash_kick_threat = (have_foe_in && foe.cd <= 2 && range < 4500.0);
        add(can_blk_now ? 1.0 : 0.0);
        add(foe_dash_kick_threat ? 1.0 : 0.0);
        add((2.0 * double(self_armed ? self.x : ds[0].x) / width - 1.0) * side);
        add((2.0 * double(self_armed ? self.y : ds[0].y) / height - 1.0) * side);

        // 5. Continuous terrain/collapse rays + dash-landing + 5x5 local ego grid (12*4 + 24 = 72 dims)
        auto sample_cell = [&](double x, double y) {
            const int ix = dart::cell_index(std::llround(x));
            const int iy = dart::cell_index(std::llround(y));
            const int cell = dart::cell_at_step(cf, m, ix, iy, o.t);
            add(cell == dart::C_WALL ? 1.0 : (cell == dart::C_PIT ? -1.0 : (cell == dart::C_GRASS ? 0.45 : 0.0)));
            const dart::i64 fall = dart::wave_fall_step(cf, m.wave(ix, iy));
            add(fall < 0 ? 0.0 : (1.0 - std::clamp(double(fall - o.t) / 96.0, 0.0, 1.0)));
        };
        const dart::i64 dash_land_t = o.t + cf.dash_pre + cf.dash_t + cf.dash_post;
        const dart::i64 soon_t = o.t + 35;
        for (int k = 0; k < 12; ++k) {
            const double wx = lbx * ray12_x[k] - lby * ray12_y[k];
            const double wy = lby * ray12_x[k] + lbx * ray12_y[k];
            double d_wall = 5000.0;
            double d_pit_now = 4000.0;
            double d_pit_soon = 4000.0;
            for (int step = 1; step <= 20; ++step) {
                const double r = step * 250.0;
                const dart::i64 px = self.x + std::llround(wx * r);
                const dart::i64 py = self.y + std::llround(wy * r);
                const int ix = dart::cell_index(px);
                const int iy = dart::cell_index(py);
                const int c_now = dart::cell_at_step(cf, m, ix, iy, o.t);
                if (c_now == dart::C_WALL) {
                    d_wall = r;
                    break;
                }
                if (r <= 4000.0) {
                    if (d_pit_now >= 4000.0 && c_now == dart::C_PIT) d_pit_now = r;
                    if (d_pit_soon >= 4000.0 && dart::cell_at_step(cf, m, ix, iy, soon_t) == dart::C_PIT) d_pit_soon = r;
                }
            }
            const double dash_dist = std::min(double(cf.dash_t * cf.dash_v), std::max(0.0, d_wall - double(cf.body_r)));
            const dart::i64 lx = self.x + std::llround(wx * dash_dist);
            const dart::i64 ly = self.y + std::llround(wy * dash_dist);
            const bool dash_ok = dart::standable(*gi, lx, ly, dash_land_t);
            add(d_wall / 5000.0);
            add(d_pit_now / 4000.0);
            add(d_pit_soon / 4000.0);
            add(dash_ok ? 1.0 : -1.0);
        }
        for (int gy = -2; gy <= 2; ++gy) {
            for (int gx = -2; gx <= 2; ++gx) {
                if (gx == 0 && gy == 0) continue;
                const double ex = gx * 500.0;
                const double ey = gy * 500.0;
                const dart::i64 px = self.x + std::llround(ex * lbx - ey * lby);
                const dart::i64 py = self.y + std::llround(ex * lby + ey * lbx);
                const int ix = dart::cell_index(px);
                const int iy = dart::cell_index(py);
                const int c_now = dart::cell_at_step(cf, m, ix, iy, o.t);
                double v = 0.0;
                if (c_now == dart::C_WALL) v = 1.0;
                else if (c_now == dart::C_PIT) v = -1.0;
                else if (dart::cell_at_step(cf, m, ix, iy, soon_t) == dart::C_PIT) v = -0.55;
                else if (c_now == dart::C_GRASS) v = 0.45;
                add(v);
            }
        }

        // 6. Foe-centered pit/wall rays (4 * 2 = 8 dims)
        for (int k = 0; k < 12; k += 3) {
            const double wx = lbx * ray12_x[k] - lby * ray12_y[k];
            const double wy = lby * ray12_x[k] + lbx * ray12_y[k];
            sample_cell(double(foe.x) + 1250.0 * wx, double(foe.y) + 1250.0 * wy);
        }

        // 7. Global / collapse / local standability / map one-hot (24 dims)
        add(double(o.t) / std::max<dart::i64>(1, cf.steps));
        double until_wave = 160.0;
        for (int wave = 0; wave < m.nwave; ++wave) {
            const auto due = dart::wave_fall_step(cf, wave);
            if (due >= o.t) {
                until_wave = std::min(160.0, double(due - o.t));
                break;
            }
        }
        add(until_wave / 160.0);
        add((2.0 * double(self.x) / width - 1.0) * side);
        add((2.0 * double(self.y) / height - 1.0) * side);
        add((2.0 * double(foe.x) / width - 1.0) * side);
        add((2.0 * double(foe.y) / height - 1.0) * side);
        const bool los_my_dart = located[0] && !dart::wall_between(lm, self.x, self.y, ds[0].x, ds[0].y);
        const dart::i64 self_fall = dart::wave_fall_step(cf, m.wave(dart::cell_index(self.x), dart::cell_index(self.y)));
        const double self_tile_urg = (self_fall < 0) ? 0.0 : (1.0 - std::clamp(double(self_fall - o.t) / 60.0, 0.0, 1.0));
        add(los_my_dart ? 1.0 : 0.0);
        add(self_tile_urg);

        const double card_x[4] = {lbx, -lbx, -lby, lby};
        const double card_y[4] = {lby, -lby, lbx, -lbx};
        for (int c = 0; c < 4; ++c) {
            const dart::i64 tx = self.x + std::llround(card_x[c] * 500.0);
            const dart::i64 ty = self.y + std::llround(card_y[c] * 500.0);
            add(dart::standable(*gi, tx, ty, o.t + 2) ? 1.0 : -1.0);
        }
        for (int c = 0; c < 4; ++c) {
            const dart::i64 tx = self.x + std::llround(card_x[c] * 1500.0);
            const dart::i64 ty = self.y + std::llround(card_y[c] * 1500.0);
            add(dart::standable(*gi, tx, ty, o.t + 6) ? 1.0 : -1.0);
        }
        const dart::i64 kdist = 2400;
        const dart::i64 fkx = foe.x + std::llround(lbx * kdist);
        const dart::i64 fky = foe.y + std::llround(lby * kdist);
        add((dart::cell_of_point(cf, m, fkx, fky, o.t + cf.kick_pre + cf.kick_stun - 1) == dart::C_PIT) ? 1.0 : 0.0);
        const dart::i64 skx = self.x - std::llround(lbx * kdist);
        const dart::i64 sky = self.y - std::llround(lby * kdist);
        add((dart::cell_of_point(cf, m, skx, sky, o.t + cf.kick_pre + cf.kick_stun - 1) == dart::C_PIT) ? 1.0 : 0.0);

        for (int mi = 0; mi < 6; ++mi) add(map_idx == mi ? 1.0 : 0.0);

        // 8. Last 4 enemy & enemy-dart states in current ego frame (4 * 8 = 32 dims -> exact 256 dims)
        for (int lag_i = 0; lag_i < 4; ++lag_i) {
            const FoeHist& fh = fh_arr[size_t((fh_head - lag_i) & 3)];
            if (!fh.valid) {
                for (int z = 0; z < 8; ++z) add(0.0);
            } else {
                vec_ego(fh.fx - double(self.x), fh.fy - double(self.y), 8000.0);
                vec_ego(fh.fvx, fh.fvy, 700.0);
                vec_ego(fh.dx - double(self.x), fh.dy - double(self.y), 8000.0);
                vec_ego(fh.dvx, fh.dvy, 1000.0);
            }
        }
        // 9. v6 32 high-signal combat/block/safety/terrain dims (256..287 -> exact 288 dims)
        const dart::i64 R_dart = cf.body_r + cf.dart_r + 25;
        auto sim_walk_dir_safe = [&](double ux_w, double uy_w, bool check_dart, int h_steps) -> int {
            dart::i64 px = self.x, py = self.y, vx = self.vx, vy = self.vy;
            dart::i64 tvx = 0, tvy = 0;
            if (std::abs(ux_w) > 1e-4 || std::abs(uy_w) > 1e-4) {
                dart::scale_to(std::llround(ux_w * 1000.0), std::llround(uy_w * 1000.0), cf.run_v, tvx, tvy);
            }
            for (int k = 0; k < h_steps; ++k) {
                const dart::i64 sx0 = px, sy0 = py;
                dart::i64 dvx = tvx - vx, dvy = tvy - vy;
                dart::cap_len(dvx, dvy, cf.acc);
                vx += dvx; vy += dvy;
                dart::move_body(lm, cf.body_r, px, py, vx, vy);
                if (k < 2 && dart::cell_of_point(cf, m, px, py, o.t + k) == dart::C_PIT) return k;
                if (check_dart && k < 8 && proj.fd_future[size_t(k)].flying &&
                    dart::seg_near_origin(proj.fd_future[size_t(k)].x0 - sx0, proj.fd_future[size_t(k)].y0 - sy0,
                                          proj.fd_future[size_t(k)].x1 - px, proj.fd_future[size_t(k)].y1 - py, R_dart)) {
                    return k;
                }
            }
            return -1;
        };
        const int hit_stop_k = sim_walk_dir_safe(0.0, 0.0, true, 6);
        const double sp_s = std::hypot(double(self.vx), double(self.vy));
        const int hit_keep_k = (sp_s > 10.0) ? sim_walk_dir_safe(double(self.vx) / sp_s, double(self.vy) / sp_s, true, 6) : hit_stop_k;
        int min_hit_k = 99;
        if (hit_stop_k >= 0) min_hit_k = std::min(min_hit_k, hit_stop_k);
        if (hit_keep_k >= 0) min_hit_k = std::min(min_hit_k, hit_keep_k);
        const int safe_left_k = sim_walk_dir_safe(-lby, lbx, true, 5);
        const int safe_right_k = sim_walk_dir_safe(lby, -lbx, true, 5);

        dart::i64 blk1_ax = 0, blk1_ay = 0, blk1_px = 0, blk1_py = 0;
        const bool can_blk_t1 = check_block_t1_geom(*gi, lm, self, o.my_dart(), proj, o.t, blk1_ax, blk1_ay, blk1_px, blk1_py);
        bool can_blk_t2 = false;
        if (self_armed && free_st && cf.block && proj.fd_future[1].flying && dart::dart_flying(proj.fd_future[1].st)) {
            const double d2 = std::hypot(double(proj.fd_future[1].x1 - self.x), double(proj.fd_future[1].y1 - self.y));
            if (d2 <= double(cf.slash_reach + 100) && !dart::wall_between(lm, self.x, self.y, proj.fd_future[1].x1, proj.fd_future[1].y1)) {
                can_blk_t2 = true;
            }
        }
        const bool blk_safe_punish = can_blk_t1 && (
            !have_foe || std::hypot(double(foe.x - blk1_px), double(foe.y - blk1_py)) > 4400.0 ||
            foe.cd > 5 || foe.st == dart::S_STUN || dart::wall_between(lm, blk1_px, blk1_py, foe.x, foe.y)
        );
        const dart::i64 fx_n = foe.x + foe.vx, fy_n = foe.y + foe.vy;
        const double df_next = std::hypot(double(fx_n - self.x), double(fy_n - self.y));
        const bool can_slash_kill = (self_armed && (free_st || can_dash_cancel) && have_foe_in && foe.inv == 0 &&
                                     df_next <= double(cf.slash_reach - 45) && !dart::wall_between(lm, self.x, self.y, fx_n, fy_n) &&
                                     dart::standable(*gi, self.x, self.y, o.t + cf.slash_pre + cf.slash_post));
        bool can_pit_kick = false;
        if (!self_armed && (free_st || can_dash_cancel) && have_foe_in &&
            !(foe.st == dart::S_STUN || (foe.st == dart::S_FREE && foe.timer > 0)) &&
            df_next <= double(cf.kick_reach - 45) && !dart::wall_between(lm, self.x, self.y, fx_n, fy_n) &&
            dart::standable(*gi, self.x, self.y, o.t + cf.kick_pre + cf.kick_post)) {
            dart::i64 kx = 0, ky = 0;
            if (dart::scale_to(fx_n - self.x, fy_n - self.y, cf.kick_v, kx, ky)) {
                dart::i64 sx = fx_n, sy = fy_n, svx = kx, svy = ky;
                for (int stk = 0; stk < cf.kick_stun; ++stk) {
                    dart::i64 pvx = svx, pvy = svy;
                    dart::move_body(lm, cf.body_r, sx, sy, pvx, pvy);
                    svx = dart::rdiv(pvx * cf.kick_keep, 1000);
                    svy = dart::rdiv(pvy * cf.kick_keep, 1000);
                    if (dart::cell_of_point(cf, m, sx, sy, o.t + cf.kick_pre + stk + 1) == dart::C_PIT) {
                        can_pit_kick = true; break;
                    }
                }
            }
        }
        const double foe_blind_risk = (have_foe_in && proj.fd.st == dart::D_HAND && foe.st == dart::S_FREE &&
                                       los_clear && range < 4200.0 && foe.timer == 0) ? (1.0 - range / 4200.0) : 0.0;
        const bool foe_dash_pick_risk = (have_foe_in && foe.cd <= 3 && !dart::wall_between(lm, self.x, self.y, foe.x, foe.y) &&
                                         range < 4200.0 && proj.fd.st == dart::D_GROUND &&
                                         std::hypot(double(proj.fd.x - foe.x), double(proj.fd.y - foe.y)) < 3000.0);

        add(hit_stop_k >= 0 ? 1.0 : 0.0);
        add(hit_keep_k >= 0 ? 1.0 : 0.0);
        add(min_hit_k < 10 ? double(min_hit_k + 1) / 6.0 : 1.0);
        add(safe_left_k < 0 ? 1.0 : 0.0);
        add(safe_right_k < 0 ? 1.0 : 0.0);
        add(can_blk_t1 ? 1.0 : 0.0);
        add(can_blk_t2 ? 1.0 : 0.0);
        add(blk_safe_punish ? 1.0 : 0.0);
        add(can_slash_kill ? 1.0 : 0.0);
        add(can_pit_kick ? 1.0 : 0.0);
        add(foe_blind_risk);
        add(foe_dash_pick_risk ? 1.0 : 0.0);

        // 8 ego directions exact 2-tick walk safety (dims 268..275)
        for (int ei = 0; ei < 16; ei += 2) {
            const double wx = dir16_x[size_t(ei)] * lbx - dir16_y[size_t(ei)] * lby;
            const double wy = dir16_x[size_t(ei)] * lby + dir16_y[size_t(ei)] * lbx;
            add(sim_walk_dir_safe(wx, wy, false, 2) < 0 ? 1.0 : -1.0);
        }
        // Collapse & safe-center timing (dims 276..279)
        add(dart::standable(*gi, self.x, self.y, o.t + 15) ? 0.0 : 1.0);
        add(dart::standable(*gi, self.x, self.y, o.t + 35) ? 0.0 : 1.0);
        add((have_foe_in && !dart::standable(*gi, foe.x, foe.y, o.t + 35)) ? 1.0 : 0.0);
        add(std::hypot(double(self.x) - safe_cx, double(self.y) - safe_cy) / 6000.0);

        // Dart control, grass & recall safety (dims 280..287)
        const bool can_dash_pick = (!self_armed && free_st && self.cd == 0 && ds[0].st == dart::D_GROUND &&
                                    std::hypot(double(ds[0].x - self.x), double(ds[0].y - self.y)) <= double(cf.dash_t * cf.dash_v + cf.pick_r) &&
                                    dart::standable(*gi, ds[0].x, ds[0].y, dash_land_t));
        const double md_gdist = (ds[0].st == dart::D_GROUND || ds[0].st == dart::D_RISE)
                                ? std::hypot(double(ds[0].x - self.x), double(ds[0].y - self.y)) : 0.0;
        const double fd_md = std::hypot(double(ds[0].x - foe.x), double(ds[0].y - foe.y));
        const bool my_dart_guarded = (have_foe_in && ds[0].st == dart::D_GROUND && fd_md < md_gdist && fd_md < 3500.0);
        const double fd_gdist = (located[1] && ds[1].st == dart::D_GROUND)
                                ? std::hypot(double(ds[1].x - self.x), double(ds[1].y - self.y)) : 6000.0;
        const bool foe_dart_near = (located[1] && ds[1].st == dart::D_GROUND && fd_gdist < 1800.0);
        const bool self_grass = (dart::cell_of_point(cf, m, self.x, self.y, o.t) == dart::C_GRASS);
        const bool foe_grass = (have_foe_in && dart::cell_of_point(cf, m, foe.x, foe.y, o.t) == dart::C_GRASS);
        const bool can_recall_safely = (!self_armed && free_st && cf.recall &&
                                        (ds[0].st == dart::D_GROUND || ds[0].st == dart::D_RISE) &&
                                        dart::standable(*gi, self.x, self.y, o.t + cf.recall_pre + 1) &&
                                        (!los_clear || proj.fd.st != dart::D_HAND || range > 3800.0));

        add(can_dash_pick ? 1.0 : 0.0);
        add(std::min(1.0, md_gdist / 6000.0));
        add(my_dart_guarded ? 1.0 : 0.0);
        add(std::min(1.0, fd_gdist / 6000.0));
        add(foe_dart_near ? 1.0 : 0.0);
        add(self_grass ? 1.0 : 0.0);
        add(foe_grass ? 1.0 : 0.0);
        add(can_recall_safely ? 1.0 : 0.0);
        while (n < OBS_DIM) f[size_t(n++)] = 0.0f;
    }

    void encode_leaf(
        const dart::Game& sim,
        int me,
        const dart::Map& lm_leaf,
        const std::array<FoeHist, 4>& leaf_hist,
        int leaf_hist_head,
        const dart::Player& prev_s,
        double edvx,
        double edvy,
        std::array<float, OBS_DIM>& f
    ) const {
        const dart::Obs leaf_o = sim.observe(me);
        const int foe_seat = 1 - me;
        ProjectedFoe proj_leaf{};
        proj_leaf.foe = sim.p[foe_seat];
        proj_leaf.fd = sim.d[foe_seat];
        dart::Player Ff = proj_leaf.foe;
        dart::Dart Df = proj_leaf.fd;
        dart::i64 sim_t = sim.t;
        for (int k = 0; k < 8; ++k) {
            DartSeg seg{};
            seg.x0 = Df.x;
            seg.y0 = Df.y;
            const bool was_fly = dart::dart_flying(Df.st);
            const bool might_fire = (Ff.st == dart::S_THROW && Ff.timer <= 1) || (Ff.st == dart::S_RECALL && Ff.timer <= 1);
            advance_foe_and_dart_one_tick(*gi, lm_leaf, Ff, Df, sim_t++, true);
            seg.x1 = Df.x;
            seg.y1 = Df.y;
            seg.st = Df.st;
            seg.flying = (was_fly && (seg.x0 != seg.x1 || seg.y0 != seg.y1 || dart::dart_flying(Df.st))) ||
                         (!was_fly && might_fire && dart::dart_flying(Df.st));
            proj_leaf.fd_future[size_t(k)] = seg;
        }
        project_my_dart(*gi, lm_leaf, leaf_o, proj_leaf.my_dart_pos);
        const bool see_leaf = (sim.p[foe_seat].unknown == 0);
        double dbx = bx, dby = by, ddvx = 0.0, ddvy = 0.0;
        bool dloc1 = false;
        encode_core(
            leaf_o, lm_leaf, proj_leaf, see_leaf, have_foe, see_leaf ? sim.t : seen_at,
            edvx, edvy, true, prev_s,
            last_push_t, last_blocked_t, last_clash_t,
            leaf_hist, leaf_hist_head, bx, by,
            f, dbx, dby, ddvx, ddvy, dloc1
        );
    }

    void encode(const dart::Obs& o, std::array<float, OBS_DIM>& f, std::array<uint8_t, NUM_ACT>& mask,
                const dart::Action* prev_action = nullptr) {
        const auto& m = gi->M();
        const auto& cf = gi->cfg;
        const int foe_seat = 1 - o.seat;
        const auto& self = o.me();
        const auto& visible = o.p[foe_seat];
        const bool see = (visible.vis != 0);

        update_side_channels(o, prev_action);

        const bool consecutive = have_self && (o.t == prev_t + 1);
        const double edvx = (see && have_foe && o.t == seen_at + 1) ? double(visible.vx - last_foe.vx) : 0.0;
        const double edvy = (see && have_foe && o.t == seen_at + 1) ? double(visible.vy - last_foe.vy) : 0.0;
        if (see) {
            last_foe = visible;
            have_foe = true;
            seen_at = o.t;
        }
        const int ph = (o.t < cf.col_start) ? 0 : (1 + int((o.t - cf.col_start) / std::max<dart::i64>(1, cf.col_every)));
        if (ph != cached_phase) {
            cached_lm = dart::live_map(cf, m, o.t);
            cached_phase = ph;
        }
        const bool foe_dart_dropped = ((o.t - last_blocked_t) <= cf.delay || (o.t - last_clash_t) <= cf.delay);
        last_proj = project_foe_to_now(*gi, cached_lm, o, last_foe, have_foe, foe_dart_dropped);
        project_my_dart(*gi, cached_lm, o, last_proj.my_dart_pos);
        const auto& foe = last_proj.foe;

        double fd_vx_real = 0.0, fd_vy_real = 0.0;
        bool loc1 = false;
        encode_core(
            o, cached_lm, last_proj, see, have_foe, seen_at,
            edvx, edvy, consecutive, prev_self,
            last_push_t, last_blocked_t, last_clash_t,
            foe_hist, foe_hist_head, bx, by,
            f, bx, by, fd_vx_real, fd_vy_real, loc1
        );

        const bool can_dash_cancel = (cf.dash_slash && self.st == dart::S_DASH &&
                                      self.timer > cf.dash_post && self.timer <= cf.dash_t + cf.dash_post);
        const bool free_st = (self.st == dart::S_FREE || self.st == dart::S_RECALL);
        const bool self_armed = (o.my_dart().st == dart::D_HAND);

        // Legal action mask (ac=5 is A_BLOCK, available when exact t+1 EV_BLOCK is geometrically valid)
        dart::i64 tmp_ax = 0, tmp_ay = 0, tmp_px = 0, tmp_py = 0;
        const bool blk_ok = check_block_t1_geom(*gi, cached_lm, self, o.my_dart(), last_proj, o.t, tmp_ax, tmp_ay, tmp_px, tmp_py);
        mask[0] = 1;
        mask[1] = (self_armed && free_st) ? 1 : 0;
        mask[2] = (free_st || can_dash_cancel) ? 1 : 0;
        mask[3] = (free_st && self.cd == 0) ? 1 : 0;
        mask[4] = (free_st && cf.recall && (o.my_dart().st == dart::D_GROUND || o.my_dart().st == dart::D_RISE)) ? 1 : 0;
        mask[5] = blk_ok ? 1 : 0;

        foe_hist_head = (foe_hist_head + 1) & 3;
        FoeHist fh_cur{};
        fh_cur.valid = have_foe;
        if (have_foe) {
            fh_cur.fx = double(foe.x);
            fh_cur.fy = double(foe.y);
            fh_cur.fvx = double(foe.vx);
            fh_cur.fvy = double(foe.vy);
            if (loc1) {
                fh_cur.dx = double(last_proj.fd.x);
                fh_cur.dy = double(last_proj.fd.y);
                fh_cur.dvx = fd_vx_real;
                fh_cur.dvy = fd_vy_real;
            } else {
                fh_cur.dx = double(foe.x);
                fh_cur.dy = double(foe.y);
            }
        }
        foe_hist[size_t(foe_hist_head)] = fh_cur;

        prev_self = self;
        have_self = true;
        prev_t = o.t;
    }

    dart::Action decode_action(int move_id, int act_id, int aim_id, int dash_id, const dart::Obs& o) const {
        dart::Action a{};
        const auto& cf = gi->cfg;
        const auto& self = o.me();
        const auto& foe = last_proj.foe;

        if (act_id == 5) {
            dart::i64 bax = 0, bay = 0, bpx = 0, bpy = 0;
            if (check_block_t1_geom(*gi, cached_lm, self, o.my_dart(), last_proj, o.t, bax, bay, bpx, bpy)) {
                a.act = dart::A_MELEE;
                a.ax = bax;
                a.ay = bay;
                return a;
            }
            const auto& s0 = last_proj.fd_future[0];
            a.act = dart::A_MELEE;
            a.ax = std::clamp<dart::i64>(s0.x1 - self.x, -1000000, 1000000);
            a.ay = std::clamp<dart::i64>(s0.y1 - self.y, -1000000, 1000000);
            return a;
        }

        double wmx = 0.0, wmy = 0.0;
        if (move_id >= 1 && move_id < NUM_MOVE) {
            const int idx = move_id - 1;
            const double ex = dir16_x[idx], ey = dir16_y[idx];
            wmx = ex * bx - ey * by;
            wmy = ex * by + ey * bx;
        }
        a.mx = std::clamp<dart::i64>(std::llround(wmx * 1000.0), -1000000, 1000000);
        a.my = std::clamp<dart::i64>(std::llround(wmy * 1000.0), -1000000, 1000000);

        const int raw_act = std::clamp(act_id, 0, 4);
        a.act = raw_act;
        if (raw_act == dart::A_RECALL) {
            a.mx = 0;
            a.my = 0;
        }

        if (raw_act == dart::A_DASH) {
            double wax = bx, way = by;
            if (dash_id >= 1 && dash_id < NUM_DASH) {
                const int idx = dash_id - 1;
                const double ex = dir16_x[idx], ey = dir16_y[idx];
                wax = ex * bx - ey * by;
                way = ex * by + ey * bx;
            } else if (move_id >= 1) {
                wax = wmx; way = wmy;
            }
            a.ax = std::clamp<dart::i64>(std::llround(wax * 1000.0), -1000000, 1000000);
            a.ay = std::clamp<dart::i64>(std::llround(way * 1000.0), -1000000, 1000000);
        } else if (raw_act == dart::A_THROW || raw_act == dart::A_MELEE) {
            double wax = bx, way = by;
            if (aim_id == 0) {
                if (raw_act == dart::A_THROW) {
                    const double dist = std::hypot(double(foe.x - self.x), double(foe.y - self.y));
                    const double trv = dist / std::max(100.0, 0.80 * double(cf.dart_v));
                    const double tx = double(foe.x) + double(foe.vx) * (double(cf.throw_pre) + 0.65 * trv) - double(self.x);
                    const double ty = double(foe.y) + double(foe.vy) * (double(cf.throw_pre) + 0.65 * trv) - double(self.y);
                    const double l = std::hypot(tx, ty);
                    if (l > 1.0) { wax = tx / l; way = ty / l; }
                } else {
                    const double mpre = (o.my_dart().st == dart::D_HAND) ? double(cf.slash_pre) : double(cf.kick_pre);
                    const double tx = double(foe.x) + double(foe.vx) * mpre - double(self.x);
                    const double ty = double(foe.y) + double(foe.vy) * mpre - double(self.y);
                    const double l = std::hypot(tx, ty);
                    if (l > 1.0) { wax = tx / l; way = ty / l; }
                }
            } else {
                const int k = std::clamp(aim_id - 1, 0, 23);
                const double deg = (k < 16) ? (-22.5 + double(k) * 3.0) : WIDE_AIM_DEG[k - 16];
                const double rad = deg * TWO_PI / 360.0;
                const double ex = std::cos(rad), ey = std::sin(rad);
                wax = ex * bx - ey * by;
                way = ex * by + ey * bx;
            }
            a.ax = std::clamp<dart::i64>(std::llround(wax * 1000.0), -1000000, 1000000);
            a.ay = std::clamp<dart::i64>(std::llround(way * 1000.0), -1000000, 1000000);
        }
        return a;
    }

    dart::Action decode_action(int move_id, int act_id, int aim_id, const dart::Obs& o) const {
        return decode_action(move_id, act_id, aim_id, 0, o);
    }

    void encode_teacher_action(const dart::Action& a, const std::array<uint8_t, NUM_ACT>& mask,
                               const dart::Obs& o, int& out_move, int& out_act, int& out_aim, int& out_dash) const {
        const double mlen = std::hypot(double(a.mx), double(a.my));
        if (mlen < 40.0) {
            out_move = 0;
        } else {
            const double ux = double(a.mx) / mlen, uy = double(a.my) / mlen;
            const double ex = ux * bx + uy * by;
            const double ey = -ux * by + uy * bx;
            double ang = std::atan2(ey, ex);
            if (ang < 0.0) ang += TWO_PI;
            int bin = int(std::llround(ang * 16.0 / TWO_PI)) % 16;
            out_move = 1 + bin;
        }

        out_aim = 0;
        out_dash = 0;
        const double alen = std::hypot(double(a.ax), double(a.ay));
        if (a.act == dart::A_MELEE && mask[5] && alen > 1.0) {
            dart::i64 bax = 0, bay = 0, bpx = 0, bpy = 0;
            if (check_block_t1_geom(*gi, cached_lm, o.me(), o.my_dart(), last_proj, o.t, bax, bay, bpx, bpy)) {
                const double blen = std::hypot(double(bax), double(bay));
                if (blen > 1.0) {
                    const double dot = (double(a.ax) * double(bax) + double(a.ay) * double(bay)) / (alen * blen);
                    if (dot > 0.90) {
                        out_act = 5;
                        out_move = 0;
                        return;
                    }
                }
            }
        }

        int act = int(a.act);
        if (act < 0 || act >= 5 || !mask[act]) act = 0;
        out_act = act;

        if (act == dart::A_DASH && alen > 1.0) {
            const double uax = double(a.ax) / alen, uay = double(a.ay) / alen;
            if (mlen >= 40.0) {
                const double cos_m = (uax * double(a.mx) + uay * double(a.my)) / mlen;
                if (cos_m > 0.9985) {
                    out_dash = 0;
                    return;
                }
            }
            const double ex = uax * bx + uay * by;
            const double ey = -uax * by + uay * bx;
            double ang = std::atan2(ey, ex);
            if (ang < 0.0) ang += TWO_PI;
            out_dash = 1 + (int(std::llround(ang * 16.0 / TWO_PI)) % 16);
        } else if ((act == dart::A_THROW || act == dart::A_MELEE) && alen > 1.0) {
            const double uax = double(a.ax) / alen, uay = double(a.ay) / alen;
            const dart::Action auto_a = decode_action(0, act, 0, 0, o);
            const double aulen = std::hypot(double(auto_a.ax), double(auto_a.ay));
            if (aulen > 1.0) {
                const double cos_diff = (uax * double(auto_a.ax) + uay * double(auto_a.ay)) / aulen;
                if (cos_diff > 0.9988) {
                    out_aim = 0;
                    return;
                }
            }
            const double ex = uax * bx + uay * by;
            const double ey = -uax * by + uay * bx;
            const double deg = std::atan2(ey, ex) * 360.0 / TWO_PI;
            if (std::abs(deg) <= 24.0) {
                out_aim = 1 + std::clamp(int(std::llround((deg + 22.5) / 3.0)), 0, 15);
            } else if (std::abs(deg) <= 95.0) {
                int best_w = 0;
                double best_d = 1e9;
                for (int wi = 0; wi < 8; ++wi) {
                    const double d = std::abs(deg - WIDE_AIM_DEG[wi]);
                    if (d < best_d) { best_d = d; best_w = wi; }
                }
                out_aim = 17 + best_w;
            }
        }
    }
};

} // namespace apex_rl_v6
