// Exact Retrograde Tablebase Generator & Lookup Library for Twelve Janggi (Animal Janggi)
// Matches JW^2 Mini Games (index.html) rules 100%:
//   - 3x4 board, 12 squares (r=0..3, c=0..2), sq = r*3 + c
//   - Drops forbidden on opponent's back row (r=0 for P1, r=3 for P2)
//   - Try rule: Lion reaching opponent's back row wins if it survives opponent's next turn
//   - Chick promotes to Hen on opponent's back row; captured Hen demotes to Chick
//
// Build generator:
//   g++ -O3 -std=c++17 -pthread tj_tb.cpp -o gen_tb
// Build shared lookup library for server.py:
//   g++ -O3 -std=c++17 -shared -fPIC -DTJ_SHARED_LIB tj_tb.cpp -o libtj_tb.so
// Run self-test (fast, ~1s, no 487MB generation):
//   ./gen_tb --selftest
// Run full exact tablebase generation (~487 MB RAM/disk, 15-45 min on 4 ARM cores):
//   ./gen_tb tj_tb.bin [num_threads]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace tj {

// Piece codes on board (from side-to-move = P1 perspective):
// 0 = empty
// 1 = P1_K, 2 = P1_R, 3 = P1_B, 4 = P1_P, 5 = P1_Q
// 6 = P2_K, 7 = P2_R, 8 = P2_B, 9 = P2_P, 10 = P2_Q
enum Piece : uint8_t {
    EMPTY = 0,
    P1_K = 1, P1_R = 2, P1_B = 3, P1_P = 4, P1_Q = 5,
    P2_K = 6, P2_R = 7, P2_B = 8, P2_P = 9, P2_Q = 10
};

static inline bool is_p1(uint8_t p) { return p >= 1 && p <= 5; }
static inline bool is_p2(uint8_t p) { return p >= 6 && p <= 10; }
static inline uint8_t swap_owner(uint8_t p) {
    if (p == EMPTY) return EMPTY;
    return p <= 5 ? (p + 5) : (p - 5);
}

// Mirror square horizontally (c -> 2 - c)
static constexpr uint8_t MIRROR_SQ[12] = {
    2, 1, 0,
    5, 4, 3,
    8, 7, 6,
    11, 10, 9
};

struct State {
    uint8_t b[12];
    uint8_t h1[3]; // counts of R, B, P in P1 hand
    uint8_t h2[3]; // counts of R, B, P in P2 hand
};

struct Move {
    uint8_t kind; // 0 = board, 1 = drop
    uint8_t from; // sq if board, piece type (0=R,1=B,2=P) if drop
    uint8_t to;   // target sq
    uint8_t ptype; // board piece base type char ('K','R','B','P','Q')
};

// Movement directions for P1 (moving upward: dr = -1 is forward)
struct DirList { int n; int8_t dr[8]; int8_t dc[8]; };
static constexpr DirList DIRS[5] = {
    // K (0)
    {8, {-1,-1,-1, 0, 0, 1, 1, 1}, {-1, 0, 1,-1, 1,-1, 0, 1}},
    // R (1)
    {4, {-1, 1, 0, 0}, { 0, 0,-1, 1}},
    // B (2)
    {4, {-1,-1, 1, 1}, {-1, 1,-1, 1}},
    // P (3)
    {1, {-1}, {0}},
    // Q (4)
    {6, {-1,-1,-1, 0, 0, 1}, {-1, 0, 1,-1, 1, 0}}
};

// Precomputed attack bitmasks for P1 and P2 pieces from each square
static uint16_t ATK_P1[5][12]; // [type 0..4][sq 0..11]
static uint16_t ATK_P2[5][12];

// ==================== COMBINATORIAL INDEXING ====================
// 41 canonical (K1, K2) pairs: K1 in {3..11}, K2 in {0..8}, K1 != K2,
// with horizontal symmetry:
//   K1 col == 0 -> all K2 in 0..8 (K2 != K1)
//   K1 col == 1 -> K2 col in {0, 1} (K2 != K1)
static constexpr int NUM_KK = 41;
static uint8_t KK_K1[NUM_KK];
static uint8_t KK_K2[NUM_KK];
static int8_t KK_LOOKUP[12][12]; // [k1][k2] -> 0..40 or -1
static uint8_t KK_REM[NUM_KK][10]; // remaining 10 squares sorted ascending

// Unordered 2-piece pair configs
// For R: states {0:P1_R, 1:P2_R, 2:H1, 3:H2} -> 10 configs
// For B: states {0:P1_B, 1:P2_B, 2:H1, 3:H2} -> 10 configs
// For P: states {0:P1_P, 1:P1_Q, 2:P2_P, 3:P2_Q, 4:H1, 5:H2} -> 21 configs
struct PairCfg {
    uint8_t n_board;     // 0, 1, or 2
    bool same_type;      // true if n_board==2 and btype[0]==btype[1]
    uint8_t btype[2];    // Piece enum for board pieces
    uint8_t h1_cnt;      // count in P1 hand
    uint8_t h2_cnt;      // count in P2 hand
};

static PairCfg R_CFGS[10];
static PairCfg B_CFGS[10];
static PairCfg P_CFGS[21];

static int8_t R_CFG_MAP[4][4];
static int8_t B_CFG_MAP[4][4];
static int8_t P_CFG_MAP[6][6];

static constexpr int NUM_COMBOS = 10 * 10 * 21; // 2100
static uint32_t COMBO_OFFSET[NUM_COMBOS + 1];
static uint32_t STATES_PER_KK = 0;
static uint64_t TOTAL_STATES = 0;

// Precomputed pair-placement tables for m in 0..10
static inline uint32_t pair_ways(int m, int nb, bool same) {
    if (nb == 0) return 1;
    if (nb == 1) return (uint32_t)m;
    return same ? (uint32_t)(m * (m - 1) / 2) : (uint32_t)(m * (m - 1));
}

// Encode/decode 2 positions (a, b) in [0..m-1]
// If same: a < b, idx in [0, m*(m-1)/2)
// If !same: a != b, idx in [0, m*(m-1))
static uint8_t UNORD_A[12][50], UNORD_B[12][50];
static uint8_t UNORD_IDX[12][12][12];
static uint8_t ORD_A[12][100], ORD_B[12][100];
static uint8_t ORD_IDX[12][12][12];

static bool g_inited = false;

static void init_tables() {
    if (g_inited) return;
    g_inited = true;

    // 1. Attack tables
    for (int t = 0; t < 5; t++) {
        for (int sq = 0; sq < 12; sq++) {
            int r = sq / 3, c = sq % 3;
            uint16_t m1 = 0, m2 = 0;
            for (int i = 0; i < DIRS[t].n; i++) {
                int r1 = r + DIRS[t].dr[i], c1 = c + DIRS[t].dc[i];
                if (r1 >= 0 && r1 < 4 && c1 >= 0 && c1 < 3) m1 |= (1u << (r1 * 3 + c1));
                int r2 = r - DIRS[t].dr[i], c2 = c - DIRS[t].dc[i];
                if (r2 >= 0 && r2 < 4 && c2 >= 0 && c2 < 3) m2 |= (1u << (r2 * 3 + c2));
            }
            ATK_P1[t][sq] = m1;
            ATK_P2[t][sq] = m2;
        }
    }

    // 2. Canonical (K1, K2) pairs
    std::memset(KK_LOOKUP, -1, sizeof(KK_LOOKUP));
    int kk = 0;
    for (int k1 = 3; k1 < 12; k1++) {
        int c1 = k1 % 3;
        if (c1 == 2) continue;
        for (int k2 = 0; k2 < 9; k2++) {
            if (k2 == k1) continue;
            int c2 = k2 % 3;
            if (c1 == 1 && c2 == 2) continue;
            KK_K1[kk] = (uint8_t)k1;
            KK_K2[kk] = (uint8_t)k2;
            KK_LOOKUP[k1][k2] = (int8_t)kk;
            int ri = 0;
            for (int sq = 0; sq < 12; sq++) {
                if (sq != k1 && sq != k2) KK_REM[kk][ri++] = (uint8_t)sq;
            }
            kk++;
        }
    }
    if (kk != NUM_KK) { std::fprintf(stderr, "KK mismatch: %d\n", kk); std::abort(); }

    // 3. Pair configs for R, B, P
    auto build_rb = [](PairCfg* out, int8_t map[4][4], uint8_t p1t, uint8_t p2t) {
        uint8_t bt[4] = { p1t, p2t, 0, 0 };
        int idx = 0;
        for (int i = 0; i < 4; i++) {
            for (int j = i; j < 4; j++) {
                PairCfg c{};
                if (i < 2) c.btype[c.n_board++] = bt[i];
                else if (i == 2) c.h1_cnt++; else c.h2_cnt++;
                if (j < 2) c.btype[c.n_board++] = bt[j];
                else if (j == 2) c.h1_cnt++; else c.h2_cnt++;
                c.same_type = (c.n_board == 2 && c.btype[0] == c.btype[1]);
                out[idx] = c;
                map[i][j] = map[j][i] = (int8_t)idx;
                idx++;
            }
        }
    };
    build_rb(R_CFGS, R_CFG_MAP, P1_R, P2_R);
    build_rb(B_CFGS, B_CFG_MAP, P1_B, P2_B);

    {
        uint8_t bt[6] = { P1_P, P1_Q, P2_P, P2_Q, 0, 0 };
        int idx = 0;
        for (int i = 0; i < 6; i++) {
            for (int j = i; j < 6; j++) {
                PairCfg c{};
                if (i < 4) c.btype[c.n_board++] = bt[i];
                else if (i == 4) c.h1_cnt++; else c.h2_cnt++;
                if (j < 4) c.btype[c.n_board++] = bt[j];
                else if (j == 4) c.h1_cnt++; else c.h2_cnt++;
                c.same_type = (c.n_board == 2 && c.btype[0] == c.btype[1]);
                P_CFGS[idx] = c;
                P_CFG_MAP[i][j] = P_CFG_MAP[j][i] = (int8_t)idx;
                idx++;
            }
        }
    }

    // 4. Pair placement lookup tables
    for (int m = 0; m <= 10; m++) {
        int u = 0, o = 0;
        for (int a = 0; a < m; a++) {
            for (int b = 0; b < m; b++) {
                if (a == b) continue;
                ORD_A[m][o] = (uint8_t)a;
                ORD_B[m][o] = (uint8_t)b;
                ORD_IDX[m][a][b] = (uint8_t)o;
                o++;
                if (a < b) {
                    UNORD_A[m][u] = (uint8_t)a;
                    UNORD_B[m][u] = (uint8_t)b;
                    UNORD_IDX[m][a][b] = (uint8_t)u;
                    UNORD_IDX[m][b][a] = (uint8_t)u;
                    u++;
                }
            }
        }
    }

    // 5. Combo offsets
    uint32_t off = 0;
    int ci = 0;
    for (int rc = 0; rc < 10; rc++) {
        uint32_t wr = pair_ways(10, R_CFGS[rc].n_board, R_CFGS[rc].same_type);
        int m1 = 10 - R_CFGS[rc].n_board;
        for (int bc = 0; bc < 10; bc++) {
            uint32_t wb = pair_ways(m1, B_CFGS[bc].n_board, B_CFGS[bc].same_type);
            int m2 = m1 - B_CFGS[bc].n_board;
            for (int pc = 0; pc < 21; pc++) {
                uint32_t wp = pair_ways(m2, P_CFGS[pc].n_board, P_CFGS[pc].same_type);
                COMBO_OFFSET[ci++] = off;
                off += wr * wb * wp;
            }
        }
    }
    COMBO_OFFSET[NUM_COMBOS] = off;
    STATES_PER_KK = off;
    TOTAL_STATES = (uint64_t)NUM_KK * (uint64_t)STATES_PER_KK;
}

// Mirror a P1-to-move state horizontally if needed to canonicalize (K1, K2)
static inline void canonicalize_lr(State& s) {
    int k1 = -1, k2 = -1;
    for (int i = 0; i < 12; i++) {
        if (s.b[i] == P1_K) k1 = i;
        else if (s.b[i] == P2_K) k2 = i;
    }
    int c1 = k1 % 3, c2 = k2 % 3;
    if (c1 == 2 || (c1 == 1 && c2 == 2)) {
        uint8_t nb[12];
        for (int i = 0; i < 12; i++) nb[MIRROR_SQ[i]] = s.b[i];
        std::memcpy(s.b, nb, 12);
    }
}

// Encode a P1-to-move state (with K1 in 3..11 and K2 in 0..8) into [0, TOTAL_STATES)
static inline uint64_t encode_state(State s) {
    canonicalize_lr(s);
    int k1 = -1, k2 = -1;
    for (int i = 0; i < 12; i++) {
        if (s.b[i] == P1_K) k1 = i;
        else if (s.b[i] == P2_K) k2 = i;
    }
    int kk = KK_LOOKUP[k1][k2];

    // Map each remaining square (0..9)
    int r_st[2], r_sq[2], nr = 0;
    int b_st[2], b_sq[2], nb = 0;
    int p_st[2], p_sq[2], np = 0;

    // Track 10 remaining squares -> index 0..9
    uint8_t rem0[10];
    std::memcpy(rem0, KK_REM[kk], 10);

    for (int i = 0; i < 10; i++) {
        uint8_t pc = s.b[rem0[i]];
        if (pc == P1_R)      { r_st[nr] = 0; r_sq[nr++] = i; }
        else if (pc == P2_R) { r_st[nr] = 1; r_sq[nr++] = i; }
        else if (pc == P1_B) { b_st[nb] = 0; b_sq[nb++] = i; }
        else if (pc == P2_B) { b_st[nb] = 1; b_sq[nb++] = i; }
        else if (pc == P1_P) { p_st[np] = 0; p_sq[np++] = i; }
        else if (pc == P1_Q) { p_st[np] = 1; p_sq[np++] = i; }
        else if (pc == P2_P) { p_st[np] = 2; p_sq[np++] = i; }
        else if (pc == P2_Q) { p_st[np] = 3; p_sq[np++] = i; }
    }
    // Fill hand pieces
    int r_hi = nr;
    for (int k = 0; k < s.h1[0]; k++) r_st[r_hi++] = 2;
    for (int k = 0; k < s.h2[0]; k++) r_st[r_hi++] = 3;
    int b_hi = nb;
    for (int k = 0; k < s.h1[1]; k++) b_st[b_hi++] = 2;
    for (int k = 0; k < s.h2[1]; k++) b_st[b_hi++] = 3;
    int p_hi = np;
    for (int k = 0; k < s.h1[2]; k++) p_st[p_hi++] = 4;
    for (int k = 0; k < s.h2[2]; k++) p_st[p_hi++] = 5;

    int rc = R_CFG_MAP[r_st[0]][r_st[1]];
    int bc = B_CFG_MAP[b_st[0]][b_st[1]];
    int pc_idx = P_CFG_MAP[p_st[0]][p_st[1]];
    int combo = (rc * 10 + bc) * 21 + pc_idx;

    // Encode R positions in [0..9]
    uint32_t r_pos = 0;
    if (nr == 1) {
        r_pos = (uint32_t)r_sq[0];
    } else if (nr == 2) {
        if (R_CFGS[rc].same_type) {
            r_pos = UNORD_IDX[10][r_sq[0]][r_sq[1]];
        } else {
            // btype[0] < btype[1] corresponds to r_st == 0 (P1_R) first, r_st == 1 (P2_R) second
            int a = (r_st[0] < r_st[1]) ? r_sq[0] : r_sq[1];
            int b = (r_st[0] < r_st[1]) ? r_sq[1] : r_sq[0];
            r_pos = ORD_IDX[10][a][b];
        }
    }

    // Compress remaining squares after removing R squares
    int m1 = 10 - nr;
    auto compress = [](int sq, int n_rem, const int* rem_sq) {
        int out = sq;
        for (int i = 0; i < n_rem; i++) if (rem_sq[i] < sq) out--;
        return out;
    };
    int b_sq1[2];
    for (int i = 0; i < nb; i++) b_sq1[i] = compress(b_sq[i], nr, r_sq);

    uint32_t b_pos = 0;
    if (nb == 1) {
        b_pos = (uint32_t)b_sq1[0];
    } else if (nb == 2) {
        if (B_CFGS[bc].same_type) {
            b_pos = UNORD_IDX[m1][b_sq1[0]][b_sq1[1]];
        } else {
            int a = (b_st[0] < b_st[1]) ? b_sq1[0] : b_sq1[1];
            int b = (b_st[0] < b_st[1]) ? b_sq1[1] : b_sq1[0];
            b_pos = ORD_IDX[m1][a][b];
        }
    }

    int m2 = m1 - nb;
    int p_sq2[2];
    for (int i = 0; i < np; i++) {
        int t = compress(p_sq[i], nr, r_sq);
        p_sq2[i] = compress(t, nb, b_sq1);
    }

    uint32_t p_pos = 0;
    if (np == 1) {
        p_pos = (uint32_t)p_sq2[0];
    } else if (np == 2) {
        if (P_CFGS[pc_idx].same_type) {
            p_pos = UNORD_IDX[m2][p_sq2[0]][p_sq2[1]];
        } else {
            int a = (p_st[0] < p_st[1]) ? p_sq2[0] : p_sq2[1];
            int b = (p_st[0] < p_st[1]) ? p_sq2[1] : p_sq2[0];
            p_pos = ORD_IDX[m2][a][b];
        }
    }

    uint32_t wb = pair_ways(m1, nb, B_CFGS[bc].same_type);
    uint32_t wp = pair_ways(m2, np, P_CFGS[pc_idx].same_type);
    uint32_t local = COMBO_OFFSET[combo] + (r_pos * wb + b_pos) * wp + p_pos;
    return (uint64_t)kk * (uint64_t)STATES_PER_KK + (uint64_t)local;
}

static State decode_state(uint64_t idx) {
    State s{};
    int kk = (int)(idx / STATES_PER_KK);
    uint32_t local = (uint32_t)(idx % STATES_PER_KK);

    // Binary search combo
    int lo = 0, hi = NUM_COMBOS - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (COMBO_OFFSET[mid] <= local) lo = mid; else hi = mid - 1;
    }
    int combo = lo;
    uint32_t rem = local - COMBO_OFFSET[combo];
    int pc_idx = combo % 21;
    int bc = (combo / 21) % 10;
    int rc = combo / 210;

    const PairCfg& R = R_CFGS[rc];
    const PairCfg& B = B_CFGS[bc];
    const PairCfg& P = P_CFGS[pc_idx];

    int m1 = 10 - R.n_board;
    int m2 = m1 - B.n_board;
    uint32_t wb = pair_ways(m1, B.n_board, B.same_type);
    uint32_t wp = pair_ways(m2, P.n_board, P.same_type);

    uint32_t p_pos = rem % wp; rem /= wp;
    uint32_t b_pos = rem % wb;
    uint32_t r_pos = rem / wb;

    s.b[KK_K1[kk]] = P1_K;
    s.b[KK_K2[kk]] = P2_K;
    s.h1[0] = R.h1_cnt; s.h2[0] = R.h2_cnt;
    s.h1[1] = B.h1_cnt; s.h2[1] = B.h2_cnt;
    s.h1[2] = P.h1_cnt; s.h2[2] = P.h2_cnt;

    uint8_t sq0[10];
    std::memcpy(sq0, KK_REM[kk], 10);

    auto place_and_compact = [&](const PairCfg& C, uint32_t pos, int m, const uint8_t* in_sq, uint8_t* out_sq) {
        int used0 = -1, used1 = -1;
        if (C.n_board == 1) {
            used0 = (int)pos;
            s.b[in_sq[used0]] = C.btype[0];
        } else if (C.n_board == 2) {
            if (C.same_type) {
                used0 = UNORD_A[m][pos];
                used1 = UNORD_B[m][pos];
            } else {
                used0 = ORD_A[m][pos];
                used1 = ORD_B[m][pos];
            }
            s.b[in_sq[used0]] = C.btype[0];
            s.b[in_sq[used1]] = C.btype[1];
        }
        if (out_sq) {
            int k = 0;
            for (int i = 0; i < m; i++) {
                if (i != used0 && i != used1) out_sq[k++] = in_sq[i];
            }
        }
    };

    uint8_t sq1[10], sq2[10];
    place_and_compact(R, r_pos, 10, sq0, sq1);
    place_and_compact(B, b_pos, m1, sq1, sq2);
    place_and_compact(P, p_pos, m2, sq2, nullptr);
    return s;
}

// Check if P2 attacks square target_sq on board b
static inline bool p2_attacks(const uint8_t b[12], int target_sq) {
    uint16_t bit = (uint16_t)(1u << target_sq);
    for (int sq = 0; sq < 12; sq++) {
        uint8_t pc = b[sq];
        if (pc >= 6) {
            if (ATK_P2[pc - 6][sq] & bit) return true;
        }
    }
    return false;
}

// Check if P1 attacks square target_sq on board b
static inline bool p1_attacks(const uint8_t b[12], int target_sq) {
    uint16_t bit = (uint16_t)(1u << target_sq);
    for (int sq = 0; sq < 12; sq++) {
        uint8_t pc = b[sq];
        if (pc >= 1 && pc <= 5) {
            if (ATK_P1[pc - 1][sq] & bit) return true;
        }
    }
    return false;
}

// Flip a state 180 degrees and swap owners so opponent becomes P1 (to move)
static inline State flip_turn(const State& s) {
    State nxt{};
    for (int i = 0; i < 12; i++) {
        nxt.b[11 - i] = swap_owner(s.b[i]);
    }
    for (int i = 0; i < 3; i++) {
        nxt.h1[i] = s.h2[i];
        nxt.h2[i] = s.h1[i];
    }
    return nxt;
}

// Apply a legal move by P1 on state s.
// Returns immediate terminal score from P1's perspective if game resolves immediately:
//   +1 = P1 captured P2_K (WIN in 1)
//   +2 = P1 moved K to row 0 and P2 cannot capture it (Try WIN in 2)
//   -2 = P1 moved K to row 0 and P2 CAN capture it (LOSS in 2)
//    0 = non-terminal; out_next is populated (flipped to P2-as-P1) and is in the tablebase!
static inline int apply_move_p1(const State& s, const Move& mv, State& out_next) {
    State tmp = s;
    if (mv.kind == 0) {
        uint8_t pc = tmp.b[mv.from];
        uint8_t cap = tmp.b[mv.to];
        if (cap == P2_K) return +1;
        tmp.b[mv.from] = EMPTY;
        uint8_t placed = pc;
        if (pc == P1_P && mv.to < 3) placed = P1_Q;
        tmp.b[mv.to] = placed;
        if (cap != EMPTY) {
            if (cap == P2_R) tmp.h1[0]++;
            else if (cap == P2_B) tmp.h1[1]++;
            else tmp.h1[2]++; // P2_P or P2_Q -> P
        }
        if (placed == P1_K && mv.to < 3) {
            // P1 Lion entered P2's back row -> Try rule!
            return p2_attacks(tmp.b, mv.to) ? -2 : +2;
        }
    } else {
        tmp.h1[mv.from]--;
        tmp.b[mv.to] = (mv.from == 0) ? P1_R : (mv.from == 1 ? P1_B : P1_P);
    }
    out_next = flip_turn(tmp);
    return 0;
}

static inline int gen_moves_p1(const State& s, Move* out) {
    int n = 0;
    for (int sq = 0; sq < 12; sq++) {
        uint8_t pc = s.b[sq];
        if (pc >= 1 && pc <= 5) {
            uint16_t mask = ATK_P1[pc - 1][sq];
            static constexpr char CHARS[5] = {'K','R','B','P','Q'};
            while (mask) {
                int to = __builtin_ctz(mask);
                mask &= mask - 1;
                if (!is_p1(s.b[to])) {
                    out[n++] = Move{0, (uint8_t)sq, (uint8_t)to, (uint8_t)CHARS[pc - 1]};
                }
            }
        }
    }
    // Drops forbidden on row 0 (sq 0, 1, 2)
    static constexpr char DCHARS[3] = {'R','B','P'};
    for (int t = 0; t < 3; t++) {
        if (s.h1[t] > 0) {
            for (int sq = 3; sq < 12; sq++) {
                if (s.b[sq] == EMPTY) {
                    out[n++] = Move{1, (uint8_t)t, (uint8_t)sq, (uint8_t)DCHARS[t]};
                }
            }
        }
    }
    return n;
}

// ==================== RETROGRADE GENERATOR ====================
[[maybe_unused]] static void generate_tablebase(const std::string& out_path, int num_threads) {
    init_tables();
    std::printf("Twelve Janggi Exact Tablebase Generator\n");
    std::printf("Canonical states: %llu (%.2f MB), threads: %d\n",
                (unsigned long long)TOTAL_STATES, TOTAL_STATES / 1e6, num_threads);
    std::fflush(stdout);

    auto t_start = std::chrono::steady_clock::now();
    std::vector<int8_t> val(TOTAL_STATES, 0);

    // Pass 1: mark immediate WIN(1) (P1 attacks P2_K)
    // Wait: we can also resolve WIN(2) (safe Try) during d=2!
    auto run_parallel_kk = [&](auto fn) {
        std::atomic<int> next_kk{0};
        std::vector<std::thread> workers;
        for (int t = 0; t < num_threads; t++) {
            workers.emplace_back([&]() {
                while (true) {
                    int kk = next_kk.fetch_add(1);
                    if (kk >= NUM_KK) break;
                    fn(kk);
                }
            });
        }
        for (auto& w : workers) w.join();
    };

    // Pass d = 1: WIN(1) if P1 attacks P2_K
    std::atomic<uint64_t> solved_total{0};
    {
        std::atomic<uint64_t> w1{0};
        run_parallel_kk([&](int kk) {
            uint64_t base = (uint64_t)kk * STATES_PER_KK;
            int k2 = KK_K2[kk];
            uint64_t local_w1 = 0;
            for (uint32_t loc = 0; loc < STATES_PER_KK; loc++) {
                State s = decode_state(base + loc);
                if (p1_attacks(s.b, k2)) {
                    val[base + loc] = 1;
                    local_w1++;
                }
            }
            w1.fetch_add(local_w1);
        });
        solved_total += w1.load();
        std::printf("Ply   1: +W=%11llu  -L=%11llu  (total solved: %6.2f%%)\n",
                    (unsigned long long)w1.load(), 0ULL, 100.0 * solved_total.load() / TOTAL_STATES);
        std::fflush(stdout);
    }

    // Iterative passes d = 2 .. 126
    // In pass d:
    //   WIN(d):  val[i] == 0 and ANY legal move gives immediate +d OR child val == -(d-1)
    //   LOSS(d): val[i] == 0 and ALL legal moves give immediate -2 (when d>=2) OR child val > 0
    //            (which guarantees max child val <= d-1, and at least one == d-1 since it wasn't LOSS(d-1)!)
    for (int d = 2; d <= 126; d++) {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<std::vector<std::pair<uint64_t, int8_t>>> updates(NUM_KK);
        std::atomic<uint64_t> cnt_w{0}, cnt_l{0};

        run_parallel_kk([&](int kk) {
            uint64_t base = (uint64_t)kk * STATES_PER_KK;
            auto& upd = updates[kk];
            Move moves[64];
            uint64_t lw = 0, ll = 0;

            for (uint32_t loc = 0; loc < STATES_PER_KK; loc++) {
                uint64_t idx = base + loc;
                if (val[idx] != 0) continue;

                State s = decode_state(idx);
                int nm = gen_moves_p1(s, moves);
                bool has_win = false;
                bool all_lose = (nm > 0);
                int max_loss_ply = 0;

                for (int i = 0; i < nm; i++) {
                    State child;
                    int imm = apply_move_p1(s, moves[i], child);
                    if (imm > 0) {
                        // imm == +2 (safe Try win in 2)
                        if (imm == d) { has_win = true; break; }
                        all_lose = false;
                    } else if (imm < 0) {
                        // imm == -2 (unsafe Try -> P2 wins in 1 -> P1 loses in 2)
                        if (2 > max_loss_ply) max_loss_ply = 2;
                    } else {
                        uint64_t cidx = encode_state(child);
                        int8_t cv = val[cidx];
                        if (cv < 0 && (-cv + 1) == d) {
                            has_win = true;
                            break;
                        }
                        if (cv > 0) {
                            int lp = cv + 1;
                            if (lp > max_loss_ply) max_loss_ply = lp;
                        } else {
                            all_lose = false;
                        }
                    }
                }

                if (has_win) {
                    upd.emplace_back(idx, (int8_t)d);
                    lw++;
                } else if (all_lose && max_loss_ply == d) {
                    upd.emplace_back(idx, (int8_t)(-d));
                    ll++;
                }
            }
            cnt_w.fetch_add(lw);
            cnt_l.fetch_add(ll);
        });

        uint64_t nw = cnt_w.load(), nl = cnt_l.load();
        if (nw == 0 && nl == 0) {
            std::printf("Converged at ply %d! Remaining %llu states are exact DRAWS.\n",
                        d - 1, (unsigned long long)(TOTAL_STATES - solved_total.load()));
            break;
        }
        for (int kk = 0; kk < NUM_KK; kk++) {
            for (const auto& kv : updates[kk]) val[kv.first] = kv.second;
        }
        solved_total += nw + nl;
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("Ply %3d: +W=%11llu  -L=%11llu  (solved: %6.2f%%, %.1fs)\n",
                    d, (unsigned long long)nw, (unsigned long long)nl,
                    100.0 * solved_total.load() / TOTAL_STATES, sec);
        std::fflush(stdout);
    }

    // Write binary file: 16-byte header ("TJTB0001" + uint64 TOTAL_STATES) + raw int8_t array
    std::ofstream ofs(out_path, std::ios::binary);
    if (!ofs) {
        std::fprintf(stderr, "Failed to open %s for writing\n", out_path.c_str());
        std::exit(1);
    }
    const char magic[8] = {'T','J','T','B','0','0','0','1'};
    ofs.write(magic, 8);
    ofs.write(reinterpret_cast<const char*>(&TOTAL_STATES), 8);
    ofs.write(reinterpret_cast<const char*>(val.data()), (std::streamsize)TOTAL_STATES);
    ofs.close();

    double total_min = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() / 60.0;
    std::printf("Saved %s (%.2f MB) in %.2f minutes.\n", out_path.c_str(), (TOTAL_STATES + 16) / 1e6, total_min);
}

// ==================== QUERY & JSON API (Matches index.html tjPosKey) ====================
struct MmapTB {
    int fd = -1;
    size_t map_size = 0;
    const int8_t* data = nullptr;

    bool load(const char* path) {
        init_tables();
        fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || (uint64_t)st.st_size != TOTAL_STATES + 16) {
            ::close(fd); fd = -1; return false;
        }
        map_size = (size_t)st.st_size;
        void* p = ::mmap(nullptr, map_size, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) { ::close(fd); fd = -1; return false; }
        if (std::memcmp(p, "TJTB0001", 8) != 0) {
            ::munmap(p, map_size); ::close(fd); fd = -1; return false;
        }
        data = reinterpret_cast<const int8_t*>(p) + 16;
        return true;
    }

    ~MmapTB() {
        if (data) ::munmap(const_cast<int8_t*>(data - 16), map_size);
        if (fd >= 0) ::close(fd);
    }
};

static MmapTB g_tb;

static std::string coord_str(int sq) {
    int r = sq / 3, c = sq % 3;
    char buf[4];
    buf[0] = "ABC"[c];
    buf[1] = (char)('0' + (4 - r));
    buf[2] = '\0';
    return std::string(buf);
}

static std::string move_str_orig(const Move& mv, bool flipped_p2) {
    auto unflip = [&](int sq) { return flipped_p2 ? (11 - sq) : sq; };
    if (mv.kind == 0) {
        return std::string(1, (char)mv.ptype) + coord_str(unflip(mv.from)) + "-" + coord_str(unflip(mv.to));
    }
    return std::string(1, (char)mv.ptype) + "@" + coord_str(unflip(mv.to));
}

// Parse tjPosKey: "12chars|h1|h2|p1_or_p2|c1c2"
static bool parse_pos_key(const std::string& key, State& out_s, bool& out_is_p2, bool& out_opp_in_camp) {
    std::vector<std::string> parts;
    std::stringstream ss(key);
    std::string item;
    while (std::getline(ss, item, '|')) parts.push_back(item);
    if (parts.size() != 5 || parts[0].size() != 12) return false;

    State raw{};
    for (int i = 0; i < 12; i++) {
        char ch = parts[0][i];
        switch (ch) {
            case '.': raw.b[i] = EMPTY; break;
            case 'K': raw.b[i] = P1_K; break;
            case 'R': raw.b[i] = P1_R; break;
            case 'B': raw.b[i] = P1_B; break;
            case 'P': raw.b[i] = P1_P; break;
            case 'Q': raw.b[i] = P1_Q; break;
            case 'k': raw.b[i] = P2_K; break;
            case 'r': raw.b[i] = P2_R; break;
            case 'b': raw.b[i] = P2_B; break;
            case 'p': raw.b[i] = P2_P; break;
            case 'q': raw.b[i] = P2_Q; break;
            default: return false;
        }
    }
    for (char ch : parts[1]) {
        if (ch == 'R') raw.h1[0]++; else if (ch == 'B') raw.h1[1]++; else if (ch == 'P') raw.h1[2]++;
    }
    for (char ch : parts[2]) {
        if (ch == 'R') raw.h2[0]++; else if (ch == 'B') raw.h2[1]++; else if (ch == 'P') raw.h2[2]++;
    }
    out_is_p2 = (parts[3] == "p2");
    bool p1Camp = (parts[4].size() >= 1 && parts[4][0] == '1');
    bool p2Camp = (parts[4].size() >= 2 && parts[4][1] == '1');
    out_opp_in_camp = out_is_p2 ? p1Camp : p2Camp;
    out_s = out_is_p2 ? flip_turn(raw) : raw;
    return true;
}

[[maybe_unused]] static std::string query_pos_json(const std::string& key) {
    if (!g_tb.data) return "{\"error\":\"tablebase not loaded\"}";
    State s{};
    bool is_p2 = false, opp_in_camp = false;
    if (!parse_pos_key(key, s, is_p2, opp_in_camp)) {
        return "{\"error\":\"invalid pos key\"}";
    }

    // Score every legal move from side-to-move's perspective
    Move moves[64];
    int nm = gen_moves_p1(s, moves);
    struct Scored { std::string mstr; int val; }; // >0 win in val, <0 loss in -val, 0 draw
    std::vector<Scored> scored;
    scored.reserve(nm);

    int k2 = -1;
    for (int i = 0; i < 12; i++) if (s.b[i] == P2_K) k2 = i;
    if (k2 < 0) return "{\"error\":\"missing opponent king\"}";

    for (int i = 0; i < nm; i++) {
        int mv_val = 0;
        if (opp_in_camp || k2 >= 9) {
            // Must capture opponent Lion or lose immediately by Try!
            if (moves[i].kind == 0 && moves[i].to == k2) mv_val = +1;
            else mv_val = -1;
        } else {
            State child;
            int imm = apply_move_p1(s, moves[i], child);
            if (imm != 0) {
                mv_val = imm;
            } else {
                int8_t cv = g_tb.data[encode_state(child)];
                if (cv < 0) mv_val = -cv + 1;
                else if (cv > 0) mv_val = -(cv + 1);
                else mv_val = 0;
            }
        }
        scored.push_back({move_str_orig(moves[i], is_p2), mv_val});
    }

    // Sort: fastest win first (+1, +2, ...), then draw (0), then slowest loss (-90, ..., -2, -1)
    auto rank_val = [](int v) -> int {
        if (v > 0) return 10000 - v;
        if (v == 0) return 0;
        return -10000 - v; // e.g., -78 -> -9922 (better than -2 -> -9998)
    };
    std::sort(scored.begin(), scored.end(), [&](const Scored& a, const Scored& b) {
        return rank_val(a.val) > rank_val(b.val);
    });

    int best_v = scored.empty() ? -1 : scored[0].val;
    auto wld_str = [](int v) { return v > 0 ? "win" : (v < 0 ? "loss" : "draw"); };

    std::ostringstream oss;
    oss << "{\"wld\":\"" << wld_str(best_v) << "\",\"dtm\":";
    if (best_v == 0) oss << "null"; else oss << std::abs(best_v);
    oss << ",\"bestMove\":";
    if (scored.empty()) oss << "null"; else oss << "\"" << scored[0].mstr << "\"";
    oss << ",\"moves\":[";
    for (size_t i = 0; i < scored.size(); i++) {
        if (i > 0) oss << ",";
        oss << "{\"move\":\"" << scored[i].mstr << "\",\"wld\":\"" << wld_str(scored[i].val) << "\",\"dtm\":";
        if (scored[i].val == 0) oss << "null"; else oss << std::abs(scored[i].val);
        oss << "}";
    }
    oss << "]}";
    return oss.str();
}

[[maybe_unused]] static bool run_selftest() {
    init_tables();
    std::printf("Running self-test (TOTAL_STATES = %llu)...\n", (unsigned long long)TOTAL_STATES);
    // 1. Round-trip encode(decode(idx)) == idx on 200,000 strided samples
    uint64_t step = TOTAL_STATES / 200000;
    for (uint64_t idx = 0; idx < TOTAL_STATES; idx += step) {
        State s = decode_state(idx);
        uint64_t re = encode_state(s);
        if (re != idx) {
            std::fprintf(stderr, "FAIL roundtrip: idx=%llu got=%llu\n",
                         (unsigned long long)idx, (unsigned long long)re);
            return false;
        }
    }
    // 2. Parse initial position key from index.html and verify 4 legal opening moves
    State init_s{};
    bool is_p2 = false, camp = false;
    if (!parse_pos_key("rkb.p..P.BKR|||p1|00", init_s, is_p2, camp)) {
        std::fprintf(stderr, "FAIL parse initial pos\n");
        return false;
    }
    Move mvs[64];
    int nm = gen_moves_p1(init_s, mvs);
    if (nm != 4) {
        std::fprintf(stderr, "FAIL expected 4 opening moves, got %d\n", nm);
        return false;
    }
    // 3. Verify drop prohibition on row 0
    State drop_s{};
    drop_s.b[10] = P1_K;
    drop_s.b[1] = P2_K;
    drop_s.h1[0] = 1; // 1 Giraffe in hand
    int nd = gen_moves_p1(drop_s, mvs);
    for (int i = 0; i < nd; i++) {
        if (mvs[i].kind == 1 && mvs[i].to < 3) {
            std::fprintf(stderr, "FAIL drop allowed on forbidden row 0!\n");
            return false;
        }
    }
    // 4. Verify P2-to-move flip + move string unflip
    State p2_s{};
    if (!parse_pos_key("rkb.p..P.BKR|||p2|00", p2_s, is_p2, camp) || !is_p2) {
        std::fprintf(stderr, "FAIL parse p2 opening\n");
        return false;
    }
    int nm2 = gen_moves_p1(p2_s, mvs);
    if (nm2 != 4) {
        std::fprintf(stderr, "FAIL expected 4 p2 opening moves, got %d\n", nm2);
        return false;
    }
    bool found_p2_chick = false;
    for (int i = 0; i < nm2; i++) {
        if (move_str_orig(mvs[i], true) == "PB3-B2") found_p2_chick = true;
    }
    if (!found_p2_chick) {
        std::fprintf(stderr, "FAIL expected P2 opening move PB3-B2\n");
        return false;
    }
    std::printf("SELFTEST_OK (200k roundtrips, P1/P2 opening=4 moves, PB3-B2 ok, drop-row-0 forbidden)\n");
    return true;
}

} // namespace tj

#ifdef TJ_SHARED_LIB
extern "C" {
int tj_tb_init(const char* path) {
    return tj::g_tb.load(path) ? 1 : 0;
}
int tj_tb_query(const char* pos_key, char* out_buf, int out_cap) {
    std::string res = tj::query_pos_json(pos_key ? pos_key : "");
    if ((int)res.size() + 1 > out_cap) return -(int)res.size();
    std::memcpy(out_buf, res.c_str(), res.size() + 1);
    return (int)res.size();
}
}
#else
int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--selftest") {
        return tj::run_selftest() ? 0 : 1;
    }
    std::string out_path = (argc >= 2) ? argv[1] : "tj_tb.bin";
    int threads = (argc >= 3) ? std::max(1, std::atoi(argv[2])) : (int)std::max(1u, std::thread::hardware_concurrency());
    tj::generate_tablebase(out_path, threads);
    return 0;
}
#endif
