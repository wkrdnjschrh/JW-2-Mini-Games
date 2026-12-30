#!/usr/bin/env python3
"""
Distill the exact Twelve Janggi (Animal Janggi) tablebase (tj_tb.bin) into two compact
offline assets for JW^2 Mini Games (index.html):
  1. tj_book.json    - Exact opening book (WLD + DTM + bestMove) for early plies.
  2. tj_weights.json - Texel-tuned heuristic weights matching index.html's tjEval().

Zero external dependencies (Python 3 standard library + libtj_tb.so).

Usage on Oracle VM:
  python3 distill.py --tb ./tj_tb.bin --lib ./libtj_tb.so
"""

import argparse
import ctypes
import json
import math
import os
import random
from collections import deque

# Movement directions for P1 (row 0 = top/P2 home, row 3 = bottom/P1 home)
DIRS = {
    "K": [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)],
    "R": [(-1, 0), (1, 0), (0, -1), (0, 1)],
    "B": [(-1, -1), (-1, 1), (1, -1), (1, 1)],
    "P": [(-1, 0)],
    "Q": [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, 0)],
}

COLS = "ABC"


class Tablebase:
    def __init__(self, lib_path: str, tb_path: str):
        if not os.path.exists(lib_path):
            raise FileNotFoundError(f"Shared library not found: {lib_path}")
        if not os.path.exists(tb_path):
            raise FileNotFoundError(f"Tablebase binary not found: {tb_path}")
        self.lib = ctypes.CDLL(os.path.abspath(lib_path))
        self.lib.tj_tb_init.argtypes = [ctypes.c_char_p]
        self.lib.tj_tb_init.restype = ctypes.c_int
        self.lib.tj_tb_query.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self.lib.tj_tb_query.restype = ctypes.c_int
        if self.lib.tj_tb_init(os.path.abspath(tb_path).encode("utf-8")) != 1:
            raise RuntimeError(f"Failed to load tablebase: {tb_path}")
        self._buf = ctypes.create_string_buffer(32768)

    def query(self, pos_key: str) -> dict:
        n = self.lib.tj_tb_query(pos_key.encode("utf-8"), self._buf, len(self._buf))
        if n < 0:
            self._buf = ctypes.create_string_buffer(-n + 128)
            n = self.lib.tj_tb_query(pos_key.encode("utf-8"), self._buf, len(self._buf))
        return json.loads(self._buf.raw[: max(0, n)].decode("utf-8"))


def initial_pos(turn: str = "p1") -> dict:
    return {
        "board": [
            [("p2", "R"), ("p2", "K"), ("p2", "B")],
            [None, ("p2", "P"), None],
            [None, ("p1", "P"), None],
            [("p1", "B"), ("p1", "K"), ("p1", "R")],
        ],
        "hand": {"p1": [], "p2": []},
        "turn": turn,
        "camp": {"p1": False, "p2": False},
        "winner": None,
    }


def clone_pos(pos: dict) -> dict:
    return {
        "board": [row[:] for row in pos["board"]],
        "hand": {"p1": pos["hand"]["p1"][:], "p2": pos["hand"]["p2"][:]},
        "turn": pos["turn"],
        "camp": {"p1": pos["camp"]["p1"], "p2": pos["camp"]["p2"]},
        "winner": pos["winner"],
    }


def pos_key(pos: dict) -> str:
    chars = []
    for r in range(4):
        for c in range(3):
            cell = pos["board"][r][c]
            if not cell:
                chars.append(".")
            else:
                owner, tp = cell
                chars.append(tp if owner == "p1" else tp.lower())
    h1 = "".join(sorted(pos["hand"]["p1"]))
    h2 = "".join(sorted(pos["hand"]["p2"]))
    c1 = "1" if pos["camp"]["p1"] else "0"
    c2 = "1" if pos["camp"]["p2"] else "0"
    return f"{''.join(chars)}|{h1}|{h2}|{pos['turn']}|{c1}{c2}"


def coord(r: int, c: int) -> str:
    return f"{COLS[c]}{4 - r}"


def move_str(mv: tuple) -> str:
    kind = mv[0]
    if kind == "B":
        _, sr, sc, nr, nc, tp = mv
        return f"{tp}{coord(sr, sc)}-{coord(nr, nc)}"
    _, tp, nr, nc = mv
    return f"{tp}@{coord(nr, nc)}"


def gen_moves(pos: dict, allow_back_row_drops: bool = False) -> list:
    if pos["winner"]:
        return []
    cur = pos["turn"]
    sign = 1 if cur == "p1" else -1
    moves = []
    board = pos["board"]
    for r in range(4):
        for c in range(3):
            cell = board[r][c]
            if not cell or cell[0] != cur:
                continue
            tp = cell[1]
            for dr, dc in DIRS[tp]:
                nr, nc = r + dr * sign, c + dc * sign
                if 0 <= nr < 4 and 0 <= nc < 3:
                    dst = board[nr][nc]
                    if not dst or dst[0] != cur:
                        moves.append(("B", r, c, nr, nc, tp))
    forbid_row = -1 if allow_back_row_drops else (0 if cur == "p1" else 3)
    for tp in sorted(set(pos["hand"][cur])):
        for r in range(4):
            if r == forbid_row:
                continue
            for c in range(3):
                if board[r][c] is None:
                    moves.append(("D", tp, r, c))
    return moves


def apply_move(pos: dict, mv: tuple) -> dict:
    nxt = clone_pos(pos)
    cur = pos["turn"]
    opp = "p2" if cur == "p1" else "p1"
    promo_row = 0 if cur == "p1" else 3
    if mv[0] == "B":
        _, sr, sc, nr, nc, tp = mv
        cap = nxt["board"][nr][nc]
        nxt["board"][sr][sc] = None
        placed = "Q" if (tp == "P" and nr == promo_row) else tp
        nxt["board"][nr][nc] = (cur, placed)
        if cap:
            if cap[1] == "K":
                nxt["winner"] = cur
                nxt["turn"] = opp
                return nxt
            nxt["hand"][cur].append("P" if cap[1] == "Q" else cap[1])
        if nxt["camp"][opp]:
            nxt["winner"] = opp
            nxt["turn"] = opp
            return nxt
        if placed == "K":
            nxt["camp"][cur] = (nr == promo_row)
    else:
        _, tp, nr, nc = mv
        nxt["hand"][cur].remove(tp)
        nxt["board"][nr][nc] = (cur, tp)
        if nxt["camp"][opp]:
            nxt["winner"] = opp
            nxt["turn"] = opp
            return nxt
    nxt["turn"] = opp
    return nxt


# ==================== 1. EXACT OPENING BOOK ====================
def build_opening_book(tb: Tablebase, full_depth: int = 3, top_depth: int = 5, top_k: int = 3, max_entries: int = 900, allow_back_row_drops: bool = False) -> dict:
    book = {}
    q = deque()
    for starter in ("p1", "p2"):
        p0 = initial_pos(starter)
        k0 = pos_key(p0)
        q.append((p0, k0, 0))

    seen = set()
    while q and len(book) < max_entries:
        pos, key, depth = q.popleft()
        if key in seen or pos["winner"]:
            continue
        seen.add(key)
        res = tb.query(key)
        if "error" in res:
            continue
        wld = res["wld"]
        code = "W" if wld == "win" else ("L" if wld == "loss" else "D")
        book[key] = [code, res["dtm"], res["bestMove"]]

        if depth >= top_depth:
            continue
        legal = {move_str(m): m for m in gen_moves(pos, allow_back_row_drops=allow_back_row_drops)}
        ranked_moves = [item["move"] for item in res.get("moves", []) if item["move"] in legal]
        expand = ranked_moves if depth < full_depth else ranked_moves[:top_k]
        for mstr in expand:
            child = apply_move(pos, legal[mstr])
            if not child["winner"]:
                ckey = pos_key(child)
                if ckey not in seen:
                    q.append((child, ckey, depth + 1))
    return book


# ==================== 2. TEXEL TUNING ====================
FEATURE_NAMES = [
    "Q_board",
    "R_board",
    "B_board",
    "P_board",
    "R_hand",
    "B_hand",
    "P_hand",
    "K_adv1",
    "K_adv2",
    "K_adv3",
    "K_camp",
    "P_adv",
    "center",
    "tempo",
]

# Current hand-tuned baseline in index.html
BASELINE_WEIGHTS = [480.0, 320.0, 290.0, 110.0, 350.0, 315.0, 135.0, 35.0, 95.0, 220.0, 350.0, 18.0, 12.0, 0.0]


def extract_features(pos: dict) -> list:
    f = [0.0] * len(FEATURE_NAMES)
    sign_p1 = 1.0 if pos["turn"] == "p1" else -1.0
    board = pos["board"]
    for r in range(4):
        for c in range(3):
            cell = board[r][c]
            if not cell:
                continue
            owner, tp = cell
            s = sign_p1 if owner == "p1" else -sign_p1
            if tp == "Q":
                f[0] += s
                if c == 1:
                    f[12] += s
            elif tp == "R":
                f[1] += s
                if c == 1:
                    f[12] += s
            elif tp == "B":
                f[2] += s
                if c == 1:
                    f[12] += s
            elif tp == "P":
                f[3] += s
                adv = (3 - r) if owner == "p1" else r
                f[11] += s * adv
            elif tp == "K":
                adv = (3 - r) if owner == "p1" else r
                if adv == 1:
                    f[7] += s
                elif adv == 2:
                    f[8] += s
                elif adv == 3:
                    f[9] += s
                if pos["camp"][owner]:
                    f[10] += s
    for tp in pos["hand"]["p1"]:
        if tp == "R":
            f[4] += sign_p1
        elif tp == "B":
            f[5] += sign_p1
        elif tp == "P":
            f[6] += sign_p1
    for tp in pos["hand"]["p2"]:
        if tp == "R":
            f[4] -= sign_p1
        elif tp == "B":
            f[5] -= sign_p1
        elif tp == "P":
            f[6] -= sign_p1
    f[13] = 1.0  # tempo (side to move)
    return f


def sample_positions(tb: Tablebase, count: int = 25000, seed: int = 42, allow_back_row_drops: bool = False) -> list:
    rng = random.Random(seed)
    seen = set()
    dataset = []  # (features, target_wld)

    while len(dataset) < count:
        pos = initial_pos(rng.choice(["p1", "p2"]))
        max_plies = rng.randint(6, 40)
        for _ in range(max_plies):
            moves = gen_moves(pos, allow_back_row_drops=allow_back_row_drops)
            if not moves:
                break
            # Prefer non-king-capture moves so games last longer and reach diverse mid/endgames
            non_win = []
            for m in moves:
                if m[0] == "B":
                    dst = pos["board"][m[3]][m[4]]
                    if dst and dst[1] == "K":
                        continue
                non_win.append(m)
            mv = rng.choice(non_win if non_win else moves)
            pos = apply_move(pos, mv)
            if pos["winner"]:
                break
            key = pos_key(pos)
            if key in seen:
                continue
            seen.add(key)
            res = tb.query(key)
            if "error" in res:
                continue
            # Exclude trivial 1-ply mate-in-1 positions so heuristic learns quiet positional balance
            if res["wld"] == "win" and res["dtm"] == 1:
                continue
            y = 1.0 if res["wld"] == "win" else (0.5 if res["wld"] == "draw" else 0.0)
            dataset.append((extract_features(pos), y))
            if len(dataset) >= count:
                break
    return dataset


def sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def eval_metrics(data: list, weights: list, scale: float) -> tuple:
    brier = 0.0
    correct = 0
    decisive = 0
    for feats, y in data:
        score = sum(w * x for w, x in zip(weights, feats))
        p = sigmoid(score / scale)
        diff = p - y
        brier += diff * diff
        if y != 0.5:
            decisive += 1
            if (p >= 0.5 and y == 1.0) or (p < 0.5 and y == 0.0):
                correct += 1
    return brier / len(data), (correct / decisive if decisive else 0.0)


def fit_texel_weights(train: list, val: list, scale: float = 200.0, epochs: int = 180) -> list:
    n_feat = len(FEATURE_NAMES)
    w = [x / scale for x in BASELINE_WEIGHTS]
    m = [0.0] * n_feat
    v = [0.0] * n_feat
    lr = 0.05
    b1, b2, eps = 0.9, 0.999, 1e-8
    l2 = 1e-4
    n = float(len(train))

    for ep in range(1, epochs + 1):
        grad = [0.0] * n_feat
        for feats, y in train:
            z = sum(wi * xi for wi, xi in zip(w, feats))
            p = sigmoid(z)
            err = p - y
            for i in range(n_feat):
                if feats[i] != 0.0:
                    grad[i] += err * feats[i]
        for i in range(n_feat):
            g = grad[i] / n + l2 * w[i]
            m[i] = b1 * m[i] + (1.0 - b1) * g
            v[i] = b2 * v[i] + (1.0 - b2) * g * g
            mh = m[i] / (1.0 - b1 ** ep)
            vh = v[i] / (1.0 - b2 ** ep)
            w[i] -= lr * mh / (math.sqrt(vh) + eps)

    # Convert back to centipawns at the chosen logistic scale
    return [round(wi * scale) for wi in w]


def main():
    ap = argparse.ArgumentParser(description="Distill Twelve Janggi tablebase into opening book + tuned weights")
    ap.add_argument("--tb", default="./tj_tb.bin", help="Path to tj_tb.bin")
    ap.add_argument("--lib", default="./libtj_tb.so", help="Path to libtj_tb.so")
    ap.add_argument("--samples", type=int, default=25000, help="Number of positions for Texel tuning")
    ap.add_argument("--book-out", default="./tj_book.json", help="Output path for opening book JSON")
    ap.add_argument("--weights-out", default="./tj_weights.json", help="Output path for tuned weights JSON")
    ap.add_argument("--allow-back-row-drops", action="store_true", help="Allow drops on opponent back row (original Dobutsu Shogi)")
    args = ap.parse_args()

    tb = Tablebase(args.lib, args.tb)

    # Print exact game-theoretic result of starting position
    start_res = tb.query("rkb.p..P.BKR|||p1|00")
    print("\n=== EXACT STARTING POSITION RESULT ===")
    print(json.dumps(start_res, indent=2))

    # 1. Opening book
    print("\n[1/2] Building exact opening book...")
    book = build_opening_book(tb, allow_back_row_drops=args.allow_back_row_drops)
    with open(args.book_out, "w", encoding="utf-8") as f:
        json.dump(book, f, separators=(",", ":"))
    book_kb = os.path.getsize(args.book_out) / 1024.0
    print(f"Saved {args.book_out}: {len(book)} positions ({book_kb:.1f} KB)")

    # 2. Texel tuning
    print(f"\n[2/2] Sampling {args.samples} non-terminal positions for Texel tuning...")
    data = sample_positions(tb, count=args.samples, allow_back_row_drops=args.allow_back_row_drops)
    random.Random(123).shuffle(data)
    split = int(len(data) * 0.8)
    train, val = data[:split], data[split:]

    base_brier, base_acc = eval_metrics(val, BASELINE_WEIGHTS, scale=200.0)
    tuned = fit_texel_weights(train, val, scale=200.0, epochs=180)
    tuned_brier, tuned_acc = eval_metrics(val, tuned, scale=200.0)

    print(f"Baseline (index.html) -> Val Brier: {base_brier:.4f}, Decisive W/L Acc: {base_acc * 100:.2f}%")
    print(f"Texel-Tuned Weights   -> Val Brier: {tuned_brier:.4f}, Decisive W/L Acc: {tuned_acc * 100:.2f}%")

    weights_dict = dict(zip(FEATURE_NAMES, tuned))
    payload = {
        "scale_cp": 200,
        "samples": len(data),
        "baseline_val": {"brier": round(base_brier, 5), "acc": round(base_acc, 5)},
        "tuned_val": {"brier": round(tuned_brier, 5), "acc": round(tuned_acc, 5)},
        "weights": weights_dict,
    }
    with open(args.weights_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {args.weights_out}:")
    print(json.dumps(weights_dict, indent=2))


if __name__ == "__main__":
    main()
