// Multi-threaded vectorized C++17 1v1 Boomerang environment DLL for GPU PPO + BC recording.
#define DART_NO_MAIN
#include "dart.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

struct OppBotBase {
    virtual ~OppBotBase() = default;
    virtual void init(const dart::GameInfo& gi) = 0;
    virtual dart::Action decide(const dart::Obs& o) = 0;
};

#include "obs_encoder_v6.hpp"
#include "opp_tactical_rusher.hpp"
#ifdef APEX_WITH_MIT_OPPS
#include "opp_undertow.hpp"
#include "opp_astra_ep12.hpp"
#include "opp_astra_ep11.hpp"
#include "opp_neon_vortex.hpp"
#include "opp_sword.hpp"
#include "opp_neon_ml.hpp"
#include "opp_astra_solo.hpp"
#include "opp_riptide.hpp"
#include "opp_return_arc.hpp"
#include "opp_fable_ep11.hpp"
#include "opp_opus_ep12.hpp"
#include "opp_glm_ep12.hpp"
#endif

namespace fs = std::filesystem;

namespace {

std::string read_file_str(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::unique_ptr<OppBotBase> make_bot(int opp_id) {
#ifdef APEX_WITH_MIT_OPPS
    switch (opp_id) {
        case 0: return opp_tactical_rusher::create();
        case 1: return opp_undertow::create();
        case 2: return opp_astra_ep12::create();
        case 3: return opp_astra_ep11::create();
        case 4: return opp_neon_vortex::create();
        case 5: return opp_sword::create();
        case 6: return opp_neon_ml::create();
        case 7: return opp_astra_solo::create();
        case 8: return opp_riptide::create();
        case 9: return opp_return_arc::create();
        case 10: return opp_fable_ep11::create();
        case 11: return opp_opus_ep12::create();
        case 12: return opp_glm_ep12::create();
        default: return opp_tactical_rusher::create();
    }
#else
    (void)opp_id;
    return opp_tactical_rusher::create();
#endif
}

struct EnvSlot {
    std::unique_ptr<dart::Game> game;
    dart::Config cf;
    dart::GameInfo gi[2];
    apex_rl_v6::Encoder enc[2];
    dart::Action prev_act[2]{};
    dart::i64 prev_blk[2]{};
    dart::i64 prev_st[2]{};
    std::unique_ptr<OppBotBase> script_bot;

    int mode = 0;       // 0: dual RL self-play, 1: RL vs script_bot
    int opp_id = 0;     // scripted bot id when mode==1
    int map_idx = 0;
    int rl_seat = 0;    // when mode==1, alternates 0/1 across episodes
    uint64_t rng_s = 1;
    uint64_t ep_count = 0;

    uint64_t next_seed() {
        uint64_t z = (rng_s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    void reset(const std::vector<std::shared_ptr<dart::Map>>& maps) {
        ++ep_count;
        const uint64_t sd = next_seed();
        if (map_idx < 0 || map_idx >= int(maps.size())) map_idx = int(sd % maps.size());
        cf = dart::Config{};
        cf.mode = dart::M_DUEL;
        game = std::make_unique<dart::Game>(cf, maps[size_t(map_idx)], false, dart::u64(sd));
        gi[0] = game->info_for(0, 10, 1000);
        gi[1] = game->info_for(1, 10, 1000);
        enc[0].init(gi[0]);
        enc[1].init(gi[1]);
        prev_act[0] = dart::Action{};
        prev_act[1] = dart::Action{};
        prev_blk[0] = prev_blk[1] = 0;
        prev_st[0] = prev_st[1] = dart::S_FREE;

        if (mode == 1) {
            rl_seat = int(ep_count & 1ULL);
            const int bot_seat = 1 - rl_seat;
            script_bot = make_bot(opp_id);
            script_bot->init(gi[bot_seat]);
        } else {
            rl_seat = 0;
            script_bot.reset();
        }
    }

    void observe_to(float* obs0, uint8_t* m0, float* obs1, uint8_t* m1) {
        std::array<float, apex_rl_v6::OBS_DIM> f0{}, f1{};
        std::array<uint8_t, apex_rl_v6::NUM_ACT> mk0{}, mk1{};
        if (mode == 0) {
            enc[0].encode(game->observe(0), f0, mk0, &prev_act[0]);
            enc[1].encode(game->observe(1), f1, mk1, &prev_act[1]);
        } else {
            enc[rl_seat].encode(game->observe(rl_seat), f0, mk0, &prev_act[rl_seat]);
            // Fill dummy zero for unused seat 1
        }
        std::memcpy(obs0, f0.data(), sizeof(float) * apex_rl_v6::OBS_DIM);
        std::memcpy(m0, mk0.data(), sizeof(uint8_t) * apex_rl_v6::NUM_ACT);
        if (obs1) std::memcpy(obs1, f1.data(), sizeof(float) * apex_rl_v6::OBS_DIM);
        if (m1) std::memcpy(m1, mk1.data(), sizeof(uint8_t) * apex_rl_v6::NUM_ACT);
    }
};

struct VecEnv {
    std::vector<std::shared_ptr<dart::Map>> maps;
    std::vector<EnvSlot> envs;
    int num_envs = 0;
    int num_threads = 1;

    // Step payload pointers
    enum JobType { JOB_NONE = 0, JOB_RESET = 1, JOB_STEP = 2, JOB_STOP = 3 };
    JobType job = JOB_NONE;
    const int* in_act0 = nullptr;
    const int* in_act1 = nullptr;
    float* out_obs0 = nullptr;
    uint8_t* out_m0 = nullptr;
    float* out_obs1 = nullptr;
    uint8_t* out_m1 = nullptr;
    float* out_rew0 = nullptr;
    float* out_rew1 = nullptr;
    uint8_t* out_done = nullptr;
    int* out_info = nullptr;
    float shaping_scale = 1.0f;

    std::atomic<int> next_idx{0};
    std::atomic<int> active_workers{0};
    uint64_t gen = 0;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> pool;

    VecEnv(int n_envs, int n_threads, uint64_t seed) : num_envs(n_envs), num_threads(std::max(1, n_threads)) {
        for (const auto& name : {"twinlakes.txt", "yinyang.txt", "stonecircle.txt", "skybridge.txt", "ruins.txt", "icefloes.txt"}) {
            auto m = std::make_shared<dart::Map>();
            std::string err = dart::parse_map(read_file_str(fs::path("rank-kit/maps") / name), *m);
            if (!err.empty()) {
                std::fprintf(stderr, "VecEnv map error %s: %s\n", name, err.c_str());
            }
            maps.push_back(m);
        }
        envs.resize(size_t(num_envs));
        for (int i = 0; i < num_envs; ++i) {
            envs[size_t(i)].rng_s = seed + uint64_t(i + 1) * 1000003ULL;
            envs[size_t(i)].map_idx = i % int(maps.size());
            envs[size_t(i)].mode = 0;
        }
        for (int t = 0; t < num_threads; ++t) {
            pool.emplace_back([this]() { worker_loop(); });
        }
    }

    ~VecEnv() {
        {
            std::lock_guard<std::mutex> lk(mu);
            job = JOB_STOP;
            ++gen;
        }
        cv_work.notify_all();
        for (auto& th : pool) th.join();
    }

    void run_job(JobType jt) {
        {
            std::lock_guard<std::mutex> lk(mu);
            job = jt;
            next_idx.store(0, std::memory_order_relaxed);
            active_workers.store(num_threads, std::memory_order_relaxed);
            ++gen;
        }
        cv_work.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [this]() { return active_workers.load(std::memory_order_acquire) == 0; });
    }

    void worker_loop() {
        uint64_t local_gen = 0;
        for (;;) {
            JobType jt = JOB_NONE;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [this, &local_gen]() { return gen != local_gen; });
                local_gen = gen;
                jt = job;
            }
            if (jt == JOB_STOP) break;
            for (;;) {
                const int i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= num_envs) break;
                if (jt == JOB_RESET) {
                    envs[size_t(i)].reset(maps);
                    envs[size_t(i)].observe_to(
                        out_obs0 + size_t(i) * apex_rl_v6::OBS_DIM,
                        out_m0 + size_t(i) * apex_rl_v6::NUM_ACT,
                        out_obs1 ? out_obs1 + size_t(i) * apex_rl_v6::OBS_DIM : nullptr,
                        out_m1 ? out_m1 + size_t(i) * apex_rl_v6::NUM_ACT : nullptr
                    );
                } else if (jt == JOB_STEP) {
                    step_one(i);
                }
            }
            if (active_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(mu);
                cv_done.notify_one();
            }
        }
    }

    void step_one(int i) {
        EnvSlot& e = envs[size_t(i)];
        dart::Game& g = *e.game;
        dart::Action acts[2]{};

        if (e.mode == 0) {
            const int* a0 = in_act0 + size_t(i) * 4;
            const int* a1 = in_act1 + size_t(i) * 4;
            acts[0] = e.enc[0].decode_action(a0[0], a0[1], a0[2], a0[3], g.observe(0));
            acts[1] = e.enc[1].decode_action(a1[0], a1[1], a1[2], a1[3], g.observe(1));
        } else {
            const int* a0 = in_act0 + size_t(i) * 4;
            const int bot_seat = 1 - e.rl_seat;
            acts[e.rl_seat] = e.enc[e.rl_seat].decode_action(a0[0], a0[1], a0[2], a0[3], g.observe(e.rl_seat));
            acts[bot_seat] = e.script_bot->decide(g.observe(bot_seat));
        }
        e.prev_act[0] = acts[0];
        e.prev_act[1] = acts[1];
        g.step(acts);

        const dart::i64 blk0 = g.p[0].n_block - e.prev_blk[0];
        const dart::i64 blk1 = g.p[1].n_block - e.prev_blk[1];
        e.prev_blk[0] = g.p[0].n_block;
        e.prev_blk[1] = g.p[1].n_block;

        const bool stn0 = (g.p[0].st == dart::S_STUN && e.prev_st[0] != dart::S_STUN);
        const bool stn1 = (g.p[1].st == dart::S_STUN && e.prev_st[1] != dart::S_STUN);
        e.prev_st[0] = g.p[0].st;
        e.prev_st[1] = g.p[1].st;

        float r_seat0 = shaping_scale * (0.08f * float(blk0 - blk1) + (stn1 ? 0.10f : 0.0f) - (stn0 ? 0.06f : 0.0f));
        float r_seat1 = -shaping_scale * (0.08f * float(blk0 - blk1)) + shaping_scale * ((stn0 ? 0.10f : 0.0f) - (stn1 ? 0.06f : 0.0f));

        const bool done = (g.over || g.t >= e.cf.steps);
        int outcome_rl = -99;
        if (done) {
            if (g.winner == 0) { r_seat0 += 1.0f; r_seat1 -= 1.0f; }
            else if (g.winner == 1) { r_seat0 -= 1.0f; r_seat1 += 1.0f; }
            else { r_seat0 -= 0.18f; r_seat1 -= 0.18f; }
            const int rs = (e.mode == 0) ? 0 : e.rl_seat;
            outcome_rl = (g.winner == rs) ? 1 : (g.winner == -1 ? 0 : -1);
        }

        if (e.mode == 0) {
            out_rew0[i] = r_seat0;
            out_rew1[i] = r_seat1;
        } else {
            out_rew0[i] = (e.rl_seat == 0) ? r_seat0 : r_seat1;
            if (out_rew1) out_rew1[i] = 0.0f;
        }
        out_done[i] = done ? 1 : 0;
        out_info[size_t(i) * 4 + 0] = outcome_rl;
        out_info[size_t(i) * 4 + 1] = int(g.t);
        out_info[size_t(i) * 4 + 2] = e.map_idx;
        out_info[size_t(i) * 4 + 3] = e.opp_id;

        if (done) {
            // Auto-rotate map & reset
            e.map_idx = (e.map_idx + 1) % int(maps.size());
            e.reset(maps);
        }
        e.observe_to(
            out_obs0 + size_t(i) * apex_rl_v6::OBS_DIM,
            out_m0 + size_t(i) * apex_rl_v6::NUM_ACT,
            out_obs1 ? out_obs1 + size_t(i) * apex_rl_v6::OBS_DIM : nullptr,
            out_m1 ? out_m1 + size_t(i) * apex_rl_v6::NUM_ACT : nullptr
        );
    }
};

#pragma pack(push, 1)
struct BCRecord {
    float obs[apex_rl_v6::OBS_DIM];
    uint8_t mask[apex_rl_v6::NUM_ACT];
    uint8_t act[4];
    float outcome;
    uint8_t pad[2];
};
#pragma pack(pop)
static_assert(sizeof(BCRecord) == apex_rl_v6::OBS_DIM * 4 + apex_rl_v6::NUM_ACT + 4 + 4 + 2, "BCRecord packed size");

} // namespace

extern "C" {

#ifdef _WIN32
#define EXPORT_API __declspec(dllexport)
#else
#define EXPORT_API
#endif

EXPORT_API void* env_create(int num_envs, int num_threads, uint64_t seed) {
    return new VecEnv(num_envs, num_threads, seed);
}

EXPORT_API void env_destroy(void* handle) {
    delete static_cast<VecEnv*>(handle);
}

EXPORT_API int env_load_nv_params(void* handle, const char* kv_path) {
    (void)handle; (void)kv_path;
    return 1;
}

EXPORT_API void env_set_slot_modes(void* handle, const int* modes, const int* opp_ids, const int* map_ids) {
    auto* ve = static_cast<VecEnv*>(handle);
    for (int i = 0; i < ve->num_envs; ++i) {
        if (modes) ve->envs[size_t(i)].mode = modes[i];
        if (opp_ids) ve->envs[size_t(i)].opp_id = opp_ids[i];
        if (map_ids) ve->envs[size_t(i)].map_idx = map_ids[i];
    }
}

EXPORT_API void env_reset_all(void* handle, float* obs0, uint8_t* m0, float* obs1, uint8_t* m1) {
    auto* ve = static_cast<VecEnv*>(handle);
    ve->out_obs0 = obs0; ve->out_m0 = m0;
    ve->out_obs1 = obs1; ve->out_m1 = m1;
    ve->run_job(VecEnv::JOB_RESET);
}

EXPORT_API void env_step(
    void* handle, const int* act0, const int* act1, float shaping_scale,
    float* obs0, uint8_t* m0, float* obs1, uint8_t* m1,
    float* rew0, float* rew1, uint8_t* done, int* info
) {
    auto* ve = static_cast<VecEnv*>(handle);
    ve->in_act0 = act0; ve->in_act1 = act1;
    ve->shaping_scale = shaping_scale;
    ve->out_obs0 = obs0; ve->out_m0 = m0;
    ve->out_obs1 = obs1; ve->out_m1 = m1;
    ve->out_rew0 = rew0; ve->out_rew1 = rew1;
    ve->out_done = done; ve->out_info = info;
    ve->run_job(VecEnv::JOB_STEP);
}

EXPORT_API int env_record_bc(void* handle, const char* out_bin_path, int target_transitions, int seed_start) {
    auto* ve = static_cast<VecEnv*>(handle);
    std::ofstream fout(out_bin_path, std::ios::binary);
    if (!fout) return -1;

    std::mutex file_mu;
    std::atomic<int> total_written{0};
    std::atomic<int> ep_seq{0};

    auto worker = [&](int tid) {
        dart::Config cf;
        cf.mode = dart::M_DUEL;
        std::vector<BCRecord> ep_buf0, ep_buf1;
        ep_buf0.reserve(850);
        ep_buf1.reserve(850);

        for (;;) {
            if (total_written.load(std::memory_order_relaxed) >= target_transitions) break;
            const int eid = ep_seq.fetch_add(1, std::memory_order_relaxed);
            const int map_idx = eid % int(ve->maps.size());
            // 40% primary mirror (both seats recorded), 60% primary vs diverse grandmaster pool
            const int pool_opps[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
            const int primaries[4] = {0, 1, 6, 8};
            const int primary_id = primaries[(eid >> 1) % 4];
            const bool is_mirror = ((eid % 10) < 4);
            const int opp_id = is_mirror ? primary_id : pool_opps[(eid / 10) % 10];
            const int teacher_seat = is_mirror ? 0 : (eid & 1);
            const int opp_seat = 1 - teacher_seat;
            const dart::u64 sd = dart::u64(seed_start + eid * 17 + tid * 3);

            dart::Game g(cf, ve->maps[size_t(map_idx)], false, sd);
            dart::GameInfo gi0 = g.info_for(0, 15, 1000);
            dart::GameInfo gi1 = g.info_for(1, 15, 1000);
            auto b0 = make_bot(teacher_seat == 0 ? primary_id : opp_id);
            auto b1 = make_bot(teacher_seat == 1 ? primary_id : opp_id);
            b0->init(gi0);
            b1->init(gi1);

            apex_rl_v6::Encoder enc0, enc1;
            enc0.init(gi0);
            enc1.init(gi1);
            dart::Action pa0{}, pa1{};
            ep_buf0.clear();
            ep_buf1.clear();

            while (!g.over && g.t < cf.steps) {
                const dart::Obs o0 = g.observe(0);
                const dart::Obs o1 = g.observe(1);

                std::array<float, apex_rl_v6::OBS_DIM> f0{}, f1{};
                std::array<uint8_t, apex_rl_v6::NUM_ACT> m0{}, m1{};
                if (teacher_seat == 0 || is_mirror) enc0.encode(o0, f0, m0, &pa0);
                if (teacher_seat == 1 || is_mirror) enc1.encode(o1, f1, m1, &pa1);

                dart::Action acts[2];
                acts[0] = b0->decide(o0);
                acts[1] = b1->decide(o1);

                if (teacher_seat == 0 || is_mirror) {
                    int mv = 0, ac = 0, am = 0, ds = 0;
                    enc0.encode_teacher_action(acts[0], m0, o0, mv, ac, am, ds);
                    BCRecord rec{};
                    std::memcpy(rec.obs, f0.data(), sizeof(f0));
                    std::memcpy(rec.mask, m0.data(), sizeof(m0));
                    rec.act[0] = uint8_t(mv); rec.act[1] = uint8_t(ac); rec.act[2] = uint8_t(am); rec.act[3] = uint8_t(ds);
                    ep_buf0.push_back(rec);
                }
                if (teacher_seat == 1 || is_mirror) {
                    int mv = 0, ac = 0, am = 0, ds = 0;
                    enc1.encode_teacher_action(acts[1], m1, o1, mv, ac, am, ds);
                    BCRecord rec{};
                    std::memcpy(rec.obs, f1.data(), sizeof(f1));
                    std::memcpy(rec.mask, m1.data(), sizeof(m1));
                    rec.act[0] = uint8_t(mv); rec.act[1] = uint8_t(ac); rec.act[2] = uint8_t(am); rec.act[3] = uint8_t(ds);
                    ep_buf1.push_back(rec);
                }
                pa0 = acts[0];
                pa1 = acts[1];
                g.step(acts);
            }

            const float res0 = (g.winner == 0) ? 1.0f : (g.winner == 1 ? -1.0f : 0.0f);
            const float res1 = -res0;
            for (auto& r : ep_buf0) r.outcome = res0;
            for (auto& r : ep_buf1) r.outcome = res1;

            std::lock_guard<std::mutex> lk(file_mu);
            if (total_written.load(std::memory_order_relaxed) >= target_transitions) break;
            if (!ep_buf0.empty()) {
                fout.write(reinterpret_cast<const char*>(ep_buf0.data()), std::streamsize(ep_buf0.size() * sizeof(BCRecord)));
                total_written.fetch_add(int(ep_buf0.size()), std::memory_order_relaxed);
            }
            if (!ep_buf1.empty()) {
                fout.write(reinterpret_cast<const char*>(ep_buf1.data()), std::streamsize(ep_buf1.size() * sizeof(BCRecord)));
                total_written.fetch_add(int(ep_buf1.size()), std::memory_order_relaxed);
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < ve->num_threads; ++t) ths.emplace_back(worker, t);
    for (auto& th : ths) th.join();
    fout.flush();
    return total_written.load();
}

EXPORT_API int env_convert_replays_to_bc(void* handle, const char* manifest_tsv_path, const char* out_bin_path) {
    auto* ve = static_cast<VecEnv*>(handle);
    std::ifstream min(manifest_tsv_path);
    if (!min) return -1;
    struct Job { std::string path; int mask; };
    std::vector<Job> jobs;
    std::string line;
    while (std::getline(min, line)) {
        if (line.empty()) continue;
        auto tab = line.find('\t');
        if (tab == std::string::npos) continue;
        std::string p = line.substr(0, tab);
        int mk = std::atoi(line.substr(tab + 1).c_str());
        if (!p.empty() && mk > 0) jobs.push_back({p, mk});
    }
    std::ofstream fout(out_bin_path, std::ios::binary);
    if (!fout) return -2;

    std::atomic<size_t> next_job{0};
    std::atomic<int> total_written{0};
    std::atomic<int> matched_games{0};
    std::atomic<int> skipped_games{0};
    std::mutex file_mu;

    auto map_id_of_name = [&](const std::string& nm) -> int {
        if (nm.find("yinyang") != std::string::npos) return 1;
        if (nm.find("stonecircle") != std::string::npos) return 2;
        if (nm.find("skybridge") != std::string::npos) return 3;
        if (nm.find("ruins") != std::string::npos) return 4;
        if (nm.find("icefloes") != std::string::npos) return 5;
        return 0;
    };

    auto worker = [&]() {
        std::vector<BCRecord> ep0, ep1;
        ep0.reserve(850);
        ep1.reserve(850);
        for (;;) {
            const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
            if (ji >= jobs.size()) break;
            const auto& jb = jobs[ji];
            std::ifstream rf(jb.path);
            if (!rf) { ++skipped_games; continue; }

            dart::Config cf;
            cf.mode = dart::M_DUEL;
            dart::u64 seed = 0;
            int map_idx = 0;
            int rep_winner = -99;
            std::vector<std::array<dart::Action, 2>> step_acts;
            std::string rline;
            bool ok_hdr = true;
            while (std::getline(rf, rline)) {
                if (rline.rfind("CFG ", 0) == 0) {
                    std::istringstream iss(rline.substr(4));
                    std::string kv;
                    while (iss >> kv) {
                        auto eq = kv.find('=');
                        if (eq != std::string::npos) cf.set(kv.substr(0, eq), kv.substr(eq + 1));
                    }
                } else if (rline.rfind("SEED ", 0) == 0) {
                    seed = std::stoull(rline.substr(5));
                } else if (rline.rfind("MAPNAME ", 0) == 0) {
                    map_idx = map_id_of_name(rline.substr(8));
                } else if (rline.rfind("A ", 0) == 0) {
                    // Format: A <t> | mx0 my0 act0 ax0 ay0 msg0 | mx1 my1 act1 ax1 ay1 msg1
                    for (char& ch : rline) if (ch == '|') ch = ' ';
                    std::istringstream iss(rline.substr(2));
                    dart::i64 t_idx = -1;
                    std::array<dart::Action, 2> pair{};
                    if (!(iss >> t_idx
                              >> pair[0].mx >> pair[0].my >> pair[0].act >> pair[0].ax >> pair[0].ay >> pair[0].msg
                              >> pair[1].mx >> pair[1].my >> pair[1].act >> pair[1].ax >> pair[1].ay >> pair[1].msg)) {
                        ok_hdr = false;
                        break;
                    }
                    step_acts.push_back(pair);
                } else if (rline.rfind("END ", 0) == 0) {
                    std::istringstream iss(rline.substr(4));
                    dart::i64 stp = 0;
                    iss >> stp >> rep_winner;
                }
            }
            if (!ok_hdr || step_acts.empty() || rep_winner == -99) { ++skipped_games; continue; }

            dart::Game g(cf, ve->maps[size_t(map_idx)], false, seed);
            dart::GameInfo gi0 = g.info_for(0, 10, 1000);
            dart::GameInfo gi1 = g.info_for(1, 10, 1000);
            apex_rl_v6::Encoder enc0, enc1;
            enc0.init(gi0);
            enc1.init(gi1);
            dart::Action pa0{}, pa1{};
            ep0.clear();
            ep1.clear();

            for (size_t t = 0; t < step_acts.size() && !g.over && g.t < cf.steps; ++t) {
                const dart::Obs o0 = g.observe(0);
                const dart::Obs o1 = g.observe(1);
                if (jb.mask & 1) {
                    std::array<float, apex_rl_v6::OBS_DIM> f0{};
                    std::array<uint8_t, apex_rl_v6::NUM_ACT> m0{};
                    enc0.encode(o0, f0, m0, &pa0);
                    int mv = 0, ac = 0, am = 0, ds = 0;
                    enc0.encode_teacher_action(step_acts[t][0], m0, o0, mv, ac, am, ds);
                    BCRecord rec{};
                    std::memcpy(rec.obs, f0.data(), sizeof(f0));
                    std::memcpy(rec.mask, m0.data(), sizeof(m0));
                    rec.act[0] = uint8_t(mv); rec.act[1] = uint8_t(ac); rec.act[2] = uint8_t(am); rec.act[3] = uint8_t(ds);
                    ep0.push_back(rec);
                }
                if (jb.mask & 2) {
                    std::array<float, apex_rl_v6::OBS_DIM> f1{};
                    std::array<uint8_t, apex_rl_v6::NUM_ACT> m1{};
                    enc1.encode(o1, f1, m1, &pa1);
                    int mv = 0, ac = 0, am = 0, ds = 0;
                    enc1.encode_teacher_action(step_acts[t][1], m1, o1, mv, ac, am, ds);
                    BCRecord rec{};
                    std::memcpy(rec.obs, f1.data(), sizeof(f1));
                    std::memcpy(rec.mask, m1.data(), sizeof(m1));
                    rec.act[0] = uint8_t(mv); rec.act[1] = uint8_t(ac); rec.act[2] = uint8_t(am); rec.act[3] = uint8_t(ds);
                    ep1.push_back(rec);
                }
                pa0 = step_acts[t][0];
                pa1 = step_acts[t][1];
                g.step(step_acts[t].data());
            }

            if (g.winner != rep_winner) {
                ++skipped_games;
                continue;
            }
            ++matched_games;
            const float res0 = (g.winner == 0) ? 1.0f : (g.winner == 1 ? -1.0f : 0.0f);
            const float res1 = -res0;
            for (auto& r : ep0) r.outcome = res0;
            for (auto& r : ep1) r.outcome = res1;

            std::lock_guard<std::mutex> lk(file_mu);
            if (!ep0.empty()) {
                fout.write(reinterpret_cast<const char*>(ep0.data()), std::streamsize(ep0.size() * sizeof(BCRecord)));
                total_written.fetch_add(int(ep0.size()), std::memory_order_relaxed);
            }
            if (!ep1.empty()) {
                fout.write(reinterpret_cast<const char*>(ep1.data()), std::streamsize(ep1.size() * sizeof(BCRecord)));
                total_written.fetch_add(int(ep1.size()), std::memory_order_relaxed);
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < ve->num_threads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();
    fout.flush();
    std::printf("[Replay2BC] matched=%d skipped=%d transitions=%d\n",
                matched_games.load(), skipped_games.load(), total_written.load());
    std::fflush(stdout);
    return total_written.load();
}

} // extern "C"
