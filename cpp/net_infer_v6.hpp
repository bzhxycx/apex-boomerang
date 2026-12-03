#pragma once
// Fast C++17 SSE2 neural network evaluator for quantized int8 BoomerangNet (v5 2-ResBlock) weights.
// Unpacks 15-bit BMP Unicode (U+3400..U+B3FF) streams into aligned float matrices on init().

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __SSE2__
#include <emmintrin.h>
#endif

namespace apex_rl_v6 {

struct DenseLayer {
    int in_dim = 0;
    int out_dim = 0;
    std::vector<float> w; // row-major [out_dim * in_dim]
    std::vector<float> b; // [out_dim]

    void init(int in_d, int out_d, const char* u8_weights, const float* row_scales, const float* bias) {
        in_dim = in_d;
        out_dim = out_d;
        w.resize(size_t(in_d) * size_t(out_d));
        b.assign(bias, bias + out_d);

        const uint8_t* p = reinterpret_cast<const uint8_t*>(u8_weights);
        uint32_t buf = 0;
        int bits = 0;
        const size_t total = w.size();
        for (size_t idx = 0; idx < total; ++idx) {
            while (bits < 8 && *p) {
                uint32_t cp = 0;
                if ((p[0] & 0xF0) == 0xE0 && p[1] && p[2]) {
                    cp = ((uint32_t(p[0]) & 0x0Fu) << 12) | ((uint32_t(p[1]) & 0x3Fu) << 6) | (uint32_t(p[2]) & 0x3Fu);
                    p += 3;
                } else {
                    ++p;
                    continue;
                }
                const uint32_t sym = cp - 0x3400u;
                buf |= (sym << bits);
                bits += 15;
            }
            const int q = int(buf & 0xFFu) - 128;
            buf >>= 8;
            bits -= 8;
            const int row = int(idx / size_t(in_d));
            w[idx] = float(q) * row_scales[row];
        }
    }

    void forward(const float* x, float* y) const {
        for (int r = 0; r < out_dim; ++r) {
            const float* wr = w.data() + size_t(r) * size_t(in_dim);
            float sum = b[size_t(r)];
            int c = 0;
#ifdef __SSE2__
            __m128 acc = _mm_setzero_ps();
            for (; c + 3 < in_dim; c += 4) {
                __m128 vx = _mm_loadu_ps(x + c);
                __m128 vw = _mm_loadu_ps(wr + c);
                acc = _mm_add_ps(acc, _mm_mul_ps(vx, vw));
            }
            alignas(16) float tmp[4];
            _mm_store_ps(tmp, acc);
            sum += tmp[0] + tmp[1] + tmp[2] + tmp[3];
#endif
            for (; c < in_dim; ++c) sum += wr[c] * x[c];
            y[r] = sum;
        }
    }
};

inline void apply_layernorm(float* x, int dim, const float* gamma, const float* beta) {
    float mean = 0.0f;
    for (int i = 0; i < dim; ++i) mean += x[i];
    mean /= float(dim);
    float var = 0.0f;
    for (int i = 0; i < dim; ++i) {
        const float d = x[i] - mean;
        var += d * d;
    }
    const float inv_std = 1.0f / std::sqrt(var / float(dim) + 1e-5f);
    for (int i = 0; i < dim; ++i) {
        x[i] = (x[i] - mean) * inv_std * gamma[i] + beta[i];
    }
}

inline void apply_silu(float* x, int dim) {
    for (int i = 0; i < dim; ++i) {
        const float v = x[i];
        x[i] = v / (1.0f + std::exp(-std::clamp(v, -20.0f, 20.0f)));
    }
}

struct NetOut {
    std::array<float, 17> move_logits{};
    std::array<float, 6> act_logits{};
    std::array<float, 25> aim_logits{};
    std::array<float, 17> dash_logits{};
    float value = 0.0f;
};

struct BoomerangNetInfer {
    DenseLayer fc1, r1a, r1b, r2a, r2b, move_head, act_head, aim_head, dash_head, value_head;
    std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b, ln3_w, ln3_b;
    bool loaded = false;

    static std::vector<float> unpack_f32(const char* u8_str, int count) {
        std::vector<uint8_t> raw(size_t(count) * 4);
        const uint8_t* p = reinterpret_cast<const uint8_t*>(u8_str);
        uint32_t buf = 0;
        int bits = 0;
        for (size_t i = 0; i < raw.size(); ++i) {
            while (bits < 8 && *p) {
                if ((p[0] & 0xF0) == 0xE0 && p[1] && p[2]) {
                    const uint32_t cp = ((uint32_t(p[0]) & 0x0Fu) << 12) | ((uint32_t(p[1]) & 0x3Fu) << 6) | (uint32_t(p[2]) & 0x3Fu);
                    p += 3;
                    buf |= ((cp - 0x3400u) << bits);
                    bits += 15;
                } else {
                    ++p;
                }
            }
            raw[i] = uint8_t(buf & 0xFFu);
            buf >>= 8;
            bits -= 8;
        }
        std::vector<float> out(static_cast<size_t>(count), 0.0f);
        std::memcpy(out.data(), raw.data(), raw.size());
        return out;
    }

    void init_from_packed(const char* const ws[10], const char* f32_u8, int f32_cnt) {
        std::vector<float> fp = unpack_f32(f32_u8, f32_cnt);
        const float* cur = fp.data();
        auto take = [&](int n) -> const float* { const float* r = cur; cur += n; return r; };
        DenseLayer* ls[10] = {&fc1, &r1a, &r1b, &r2a, &r2b, &move_head, &act_head, &aim_head, &dash_head, &value_head};
        const int ins[10] = {288, 256, 256, 256, 256, 256, 256, 256, 256, 256};
        const int outs[10] = {256, 256, 256, 256, 256, 17, 6, 25, 17, 1};
        for (int i = 0; i < 10; ++i) {
            const float* sc = take(outs[i]);
            const float* bi = take(outs[i]);
            ls[i]->init(ins[i], outs[i], ws[i], sc, bi);
        }
        const float* g1 = take(256); const float* b1 = take(256);
        const float* g2 = take(256); const float* b2 = take(256);
        const float* g3 = take(256); const float* b3 = take(256);
        ln1_w.assign(g1, g1 + 256); ln1_b.assign(b1, b1 + 256);
        ln2_w.assign(g2, g2 + 256); ln2_b.assign(b2, b2 + 256);
        ln3_w.assign(g3, g3 + 256); ln3_b.assign(b3, b3 + 256);
        loaded = true;
    }

    void eval_trunk(const float* obs, float* h) const {
        alignas(16) float t1[256];
        alignas(16) float t2[256];

        fc1.forward(obs, h);
        apply_layernorm(h, 256, ln1_w.data(), ln1_b.data());
        apply_silu(h, 256);

        r1a.forward(h, t1);
        apply_silu(t1, 256);
        r1b.forward(t1, t2);
        for (int i = 0; i < 256; ++i) h[i] += t2[i];
        apply_layernorm(h, 256, ln2_w.data(), ln2_b.data());

        r2a.forward(h, t1);
        apply_silu(t1, 256);
        r2b.forward(t1, t2);
        for (int i = 0; i < 256; ++i) h[i] += t2[i];
        apply_layernorm(h, 256, ln3_w.data(), ln3_b.data());
    }

    NetOut eval(const float* obs) const {
        alignas(16) float h[256];
        eval_trunk(obs, h);
        NetOut out;
        move_head.forward(h, out.move_logits.data());
        act_head.forward(h, out.act_logits.data());
        aim_head.forward(h, out.aim_logits.data());
        dash_head.forward(h, out.dash_logits.data());
        value_head.forward(h, &out.value);
        return out;
    }

    float eval_value(const float* obs) const {
        alignas(16) float h[256];
        eval_trunk(obs, h);
        float v = 0.0f;
        value_head.forward(h, &v);
        return v;
    }
};

} // namespace apex_rl_v6
