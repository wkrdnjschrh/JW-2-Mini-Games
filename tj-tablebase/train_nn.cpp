// Distilled Neural Network (134 -> 48 -> 16 -> 1) Trainer for Twelve Janggi
// Trains directly on tj_tb.bin (487M exact states) using Adam + horizontal mirror augmentation.
// Exports quantized int8 weights (base64) to tj_nn.json (~10 KB) for offline JS inference.
//
// Compile on Oracle VM (zero extra dependencies):
//   g++ -O3 -std=c++17 -pthread train_nn.cpp -o train_nn
// Run (~1-2 minutes on 4 ARM cores):
//   ./train_nn tj_tb.bin tj_nn.json

#define TJ_SHARED_LIB
#include "tj_tb.cpp"

#include <cmath>
#include <iomanip>
#include <random>

static constexpr int IN_DIM = 134;  // 10*12 board + 6*2 hand + 2 camp
static constexpr int H1 = 48;
static constexpr int H2 = 16;

// Extract sparse binary feature indices (always from side-to-move perspective)
// Returns count of active features written to out_idx (max ~15).
static int extract_sparse_features(const tj::State& s, bool mirror, int* out_idx) {
    int n = 0;
    for (int sq = 0; sq < 12; sq++) {
        uint8_t pc = s.b[sq];
        if (pc != tj::EMPTY) {
            int msq = mirror ? tj::MIRROR_SQ[sq] : sq;
            out_idx[n++] = (pc - 1) * 12 + msq;  // 0..119
        }
    }
    // Hand counts encoded as unary (0, >=1, >=2) -> 120..131
    for (int t = 0; t < 3; t++) {
        if (s.h1[t] >= 1) out_idx[n++] = 120 + t * 2;
        if (s.h1[t] >= 2) out_idx[n++] = 120 + t * 2 + 1;
        if (s.h2[t] >= 1) out_idx[n++] = 126 + t * 2;
        if (s.h2[t] >= 2) out_idx[n++] = 126 + t * 2 + 1;
    }
    // Camp flags (P1_K on row 0, P2_K on row 3) -> 132..133
    for (int sq = 0; sq < 3; sq++) {
        if (s.b[sq] == tj::P1_K) out_idx[n++] = 132;
    }
    for (int sq = 9; sq < 12; sq++) {
        if (s.b[sq] == tj::P2_K) out_idx[n++] = 133;
    }
    return n;
}

static inline float sigmoid_f(float x) {
    if (x >= 20.0f) return 1.0f;
    if (x <= -20.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

struct Sample {
    uint64_t idx;
    float y;
    uint8_t mirror;
};

struct Net {
    std::vector<float> W1, b1, W2, b2, W3;
    float b3 = 0.0f;

    Net() : W1(IN_DIM * H1), b1(H1, 0.0f), W2(H1 * H2), b2(H2, 0.0f), W3(H2) {
        std::mt19937 rng(2026);
        std::normal_distribution<float> d1(0.0f, std::sqrt(2.0f / 12.0f));
        std::normal_distribution<float> d2(0.0f, std::sqrt(2.0f / H1));
        std::normal_distribution<float> d3(0.0f, std::sqrt(2.0f / H2));
        for (auto& x : W1) x = d1(rng) * 0.5f;
        for (auto& x : W2) x = d2(rng);
        for (auto& x : W3) x = d3(rng);
    }

    float forward(const int* feats, int nf, float* h1_out = nullptr, float* h2_out = nullptr) const {
        float h1[H1];
        for (int j = 0; j < H1; j++) h1[j] = b1[j];
        for (int k = 0; k < nf; k++) {
            const float* row = &W1[feats[k] * H1];
            for (int j = 0; j < H1; j++) h1[j] += row[j];
        }
        for (int j = 0; j < H1; j++) h1[j] = h1[j] > 0.0f ? h1[j] : 0.0f;

        float h2[H2];
        for (int j = 0; j < H2; j++) {
            float s = b2[j];
            for (int i = 0; i < H1; i++) s += h1[i] * W2[i * H2 + j];
            h2[j] = s > 0.0f ? s : 0.0f;
        }

        float z = b3;
        for (int j = 0; j < H2; j++) z += h2[j] * W3[j];

        if (h1_out) std::memcpy(h1_out, h1, sizeof(h1));
        if (h2_out) std::memcpy(h2_out, h2, sizeof(h2));
        return z;
    }
};

struct Adam {
    std::vector<float> m, v;
    explicit Adam(size_t n) : m(n, 0.0f), v(n, 0.0f) {}
    void step(std::vector<float>& w, const std::vector<float>& g, float lr, int t, float l2 = 1e-5f) {
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        float c1 = 1.0f - std::pow(b1, (float)t);
        float c2 = 1.0f - std::pow(b2, (float)t);
        for (size_t i = 0; i < w.size(); i++) {
            float gi = g[i] + l2 * w[i];
            m[i] = b1 * m[i] + (1.0f - b1) * gi;
            v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
            float mh = m[i] / c1;
            float vh = v[i] / c2;
            w[i] -= lr * mh / (std::sqrt(vh) + eps);
        }
    }
};

static std::string base64_encode(const std::vector<int8_t>& data) {
    static const char TBL[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);
    for (size_t i = 0; i < data.size(); i += 3) {
        uint32_t v = ((uint8_t)data[i]) << 16;
        if (i + 1 < data.size()) v |= ((uint8_t)data[i + 1]) << 8;
        if (i + 2 < data.size()) v |= ((uint8_t)data[i + 2]);
        out.push_back(TBL[(v >> 18) & 63]);
        out.push_back(TBL[(v >> 12) & 63]);
        out.push_back((i + 1 < data.size()) ? TBL[(v >> 6) & 63] : '=');
        out.push_back((i + 2 < data.size()) ? TBL[v & 63] : '=');
    }
    return out;
}

static float quantize_vec(const std::vector<float>& src, std::vector<int8_t>& dst, std::vector<float>& deq) {
    float mx = 0.0f;
    for (float x : src) mx = std::max(mx, std::abs(x));
    float scale = (mx > 1e-8f) ? (mx / 127.0f) : 1.0f;
    dst.resize(src.size());
    deq.resize(src.size());
    for (size_t i = 0; i < src.size(); i++) {
        int q = (int)std::lround(src[i] / scale);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[i] = (int8_t)q;
        deq[i] = (float)q * scale;
    }
    return scale;
}

static std::pair<double, double> eval_net(const Net& net, const std::vector<Sample>& data) {
    double brier = 0.0;
    uint64_t correct = 0, decisive = 0;
    int feats[24];
    for (const auto& smp : data) {
        tj::State s = tj::decode_state(smp.idx);
        int nf = extract_sparse_features(s, smp.mirror != 0, feats);
        float p = sigmoid_f(net.forward(feats, nf));
        double d = (double)p - (double)smp.y;
        brier += d * d;
        if (smp.y != 0.5f) {
            decisive++;
            if ((p >= 0.5f && smp.y == 1.0f) || (p < 0.5f && smp.y == 0.0f)) correct++;
        }
    }
    return { brier / data.size(), decisive ? (double)correct / decisive : 0.0 };
}

int main(int argc, char** argv) {
    std::string tb_path = (argc >= 2) ? argv[1] : "tj_tb.bin";
    std::string out_path = (argc >= 3) ? argv[2] : "tj_nn.json";
    int total_samples = (argc >= 4) ? std::atoi(argv[3]) : 600000;
    int epochs = (argc >= 5) ? std::atoi(argv[4]) : 8;

    tj::init_tables();
    if (!tj::g_tb.load(tb_path.c_str())) {
        std::fprintf(stderr, "Failed to load tablebase: %s\n", tb_path.c_str());
        return 1;
    }

    std::printf("Sampling %d non-trivial positions from %s...\n", total_samples, tb_path.c_str());
    std::fflush(stdout);

    std::mt19937_64 rng(1234567);
    std::uniform_int_distribution<uint64_t> dist_idx(0, tj::TOTAL_STATES - 1);

    std::vector<Sample> all;
    all.reserve(total_samples);
    while ((int)all.size() < total_samples) {
        uint64_t idx = dist_idx(rng);
        int8_t v = tj::g_tb.data[idx];
        // Skip trivial 1-ply mate-in-1 (immediate king capture) so the net learns real tactics & structure
        if (v == 1) continue;
        float y = (v > 0) ? 1.0f : (v < 0 ? 0.0f : 0.5f);
        uint8_t mir = (uint8_t)(rng() & 1);
        all.push_back({ idx, y, mir });
    }

    const size_t val_n = std::min<size_t>(20000, all.size() / 10);
    std::vector<Sample> val_set(all.end() - val_n, all.end());
    std::vector<Sample> train_set(all.begin(), all.end() - val_n);

    std::printf("Train: %zu, Val: %zu | Arch: %d -> %d -> %d -> 1\n",
                train_set.size(), val_set.size(), IN_DIM, H1, H2);
    std::fflush(stdout);

    Net net;
    Adam optW1(net.W1.size()), optb1(net.b1.size());
    Adam optW2(net.W2.size()), optb2(net.b2.size());
    Adam optW3(net.W3.size());
    float mb3 = 0.0f, vb3 = 0.0f;

    std::vector<float> gW1(net.W1.size()), gb1(net.b1.size());
    std::vector<float> gW2(net.W2.size()), gb2(net.b2.size());
    std::vector<float> gW3(net.W3.size());

    const size_t batch_size = 512;
    int step_num = 0;
    auto t0 = std::chrono::steady_clock::now();

    for (int ep = 1; ep <= epochs; ep++) {
        std::shuffle(train_set.begin(), train_set.end(), rng);
        float lr = 0.008f * (float)std::pow(0.75, ep - 1);

        for (size_t off = 0; off + batch_size <= train_set.size(); off += batch_size) {
            std::fill(gW1.begin(), gW1.end(), 0.0f);
            std::fill(gb1.begin(), gb1.end(), 0.0f);
            std::fill(gW2.begin(), gW2.end(), 0.0f);
            std::fill(gb2.begin(), gb2.end(), 0.0f);
            std::fill(gW3.begin(), gW3.end(), 0.0f);
            float gb3 = 0.0f;

            int feats[24];
            float h1[H1], h2[H2], dh2[H2], dh1[H1];

            for (size_t bi = 0; bi < batch_size; bi++) {
                const Sample& smp = train_set[off + bi];
                tj::State s = tj::decode_state(smp.idx);
                int nf = extract_sparse_features(s, smp.mirror != 0, feats);
                float z = net.forward(feats, nf, h1, h2);
                float err = sigmoid_f(z) - smp.y;

                gb3 += err;
                for (int j = 0; j < H2; j++) {
                    gW3[j] += err * h2[j];
                    dh2[j] = (h2[j] > 0.0f) ? (err * net.W3[j]) : 0.0f;
                    gb2[j] += dh2[j];
                }
                for (int i = 0; i < H1; i++) {
                    float acc = 0.0f;
                    float hi = h1[i];
                    const float* w2row = &net.W2[i * H2];
                    float* g2row = &gW2[i * H2];
                    for (int j = 0; j < H2; j++) {
                        g2row[j] += hi * dh2[j];
                        acc += w2row[j] * dh2[j];
                    }
                    dh1[i] = (hi > 0.0f) ? acc : 0.0f;
                    gb1[i] += dh1[i];
                }
                for (int k = 0; k < nf; k++) {
                    float* g1row = &gW1[feats[k] * H1];
                    for (int i = 0; i < H1; i++) g1row[i] += dh1[i];
                }
            }

            float inv_b = 1.0f / (float)batch_size;
            for (auto& x : gW1) x *= inv_b;
            for (auto& x : gb1) x *= inv_b;
            for (auto& x : gW2) x *= inv_b;
            for (auto& x : gb2) x *= inv_b;
            for (auto& x : gW3) x *= inv_b;
            gb3 *= inv_b;

            step_num++;
            optW1.step(net.W1, gW1, lr, step_num);
            optb1.step(net.b1, gb1, lr, step_num, 0.0f);
            optW2.step(net.W2, gW2, lr, step_num);
            optb2.step(net.b2, gb2, lr, step_num, 0.0f);
            optW3.step(net.W3, gW3, lr, step_num);
            {
                const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
                mb3 = b1 * mb3 + (1.0f - b1) * gb3;
                vb3 = b2 * vb3 + (1.0f - b2) * gb3 * gb3;
                net.b3 -= lr * (mb3 / (1.0f - std::pow(b1, (float)step_num))) /
                          (std::sqrt(vb3 / (1.0f - std::pow(b2, (float)step_num))) + eps);
            }
        }

        auto [vb, va] = eval_net(net, val_set);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("Epoch %2d/%d (lr=%.5f): Val Brier = %.5f | Decisive W/L Acc = %.2f%% (%.1fs)\n",
                    ep, epochs, lr, vb, va * 100.0, sec);
        std::fflush(stdout);
    }

    auto [fp_brier, fp_acc] = eval_net(net, val_set);

    // Quantize to int8 for compact JS embedding
    Net qnet;
    std::vector<int8_t> qW1, qB1, qW2, qB2, qW3;
    float sW1 = quantize_vec(net.W1, qW1, qnet.W1);
    float sB1 = quantize_vec(net.b1, qB1, qnet.b1);
    float sW2 = quantize_vec(net.W2, qW2, qnet.W2);
    float sB2 = quantize_vec(net.b2, qB2, qnet.b2);
    float sW3 = quantize_vec(net.W3, qW3, qnet.W3);
    qnet.b3 = net.b3;

    auto [q_brier, q_acc] = eval_net(qnet, val_set);
    std::printf("\nFloat32 Val: Brier=%.5f, Acc=%.2f%%\n", fp_brier, fp_acc * 100.0);
    std::printf("Int8-Q  Val: Brier=%.5f, Acc=%.2f%%\n", q_brier, q_acc * 100.0);

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(7);
    ofs << "{\n";
    ofs << "  \"arch\": [" << IN_DIM << ", " << H1 << ", " << H2 << ", 1],\n";
    ofs << "  \"scale_cp\": 200,\n";
    ofs << "  \"samples\": " << total_samples << ",\n";
    ofs << "  \"val_brier\": " << fp_brier << ",\n";
    ofs << "  \"val_acc\": " << fp_acc << ",\n";
    ofs << "  \"q_brier\": " << q_brier << ",\n";
    ofs << "  \"q_acc\": " << q_acc << ",\n";
    ofs << "  \"sW1\": " << sW1 << ", \"W1\": \"" << base64_encode(qW1) << "\",\n";
    ofs << "  \"sB1\": " << sB1 << ", \"B1\": \"" << base64_encode(qB1) << "\",\n";
    ofs << "  \"sW2\": " << sW2 << ", \"W2\": \"" << base64_encode(qW2) << "\",\n";
    ofs << "  \"sB2\": " << sB2 << ", \"B2\": \"" << base64_encode(qB2) << "\",\n";
    ofs << "  \"sW3\": " << sW3 << ", \"W3\": \"" << base64_encode(qW3) << "\",\n";
    ofs << "  \"b3\": " << net.b3 << "\n";
    ofs << "}\n";
    ofs.close();

    struct stat st{};
    if (::stat(out_path.c_str(), &st) == 0) {
        std::printf("Saved %s (%.2f KB)\n", out_path.c_str(), st.st_size / 1024.0);
    }
    return 0;
}
