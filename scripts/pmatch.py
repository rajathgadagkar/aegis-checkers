#!/usr/bin/env python3
"""Parallel match runner: expands 2-ply openings to distinct 4-ply lines via MultiPV, plays in N workers."""
import argparse, math, sys, os
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match import OPENINGS, EngineProc, play_game


def top_moves(eng, moves, k):
    eng.send(f"setoption name MultiPV value {k}")
    eng.send("position startpos moves " + " ".join(moves))
    eng.send("go depth 8")
    pvs = {}
    while True:
        line = eng.proc.stdout.readline().strip()
        if not line or line.startswith("bestmove"):
            break
        t = line.split()
        if "multipv" in t and "pv" in t:
            idx = int(t[t.index("multipv") + 1]); pv = t[t.index("pv") + 1:]
            if pv: pvs[idx] = pv[0]
    eng.send("setoption name MultiPV value 1")
    return [pvs[i] for i in sorted(pvs)][:k]


def build_openings(path):
    eng = EngineProc(path, ["OwnBook=false"])
    out = []
    for op in OPENINGS:
        for m3 in top_moves(eng, op, 2):
            for m4 in top_moves(eng, op + [m3], 2):
                out.append(op + [m3, m4])
    eng.close()
    return out


def run_pair(args):
    a, b, op, mt, oa, ob = args
    ea = EngineProc(a, ["OwnBook=false"] + oa); eb = EngineProc(b, ["OwnBook=false"] + ob)
    try:
        r1 = play_game(ea, eb, op, mt)
        r2 = -play_game(eb, ea, op, mt)
    finally:
        ea.close(); eb.close()
    return [r1, r2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine_a"); ap.add_argument("engine_b")
    ap.add_argument("--movetime", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pairs", type=int, default=0)
    ap.add_argument("--opt-a", action="append", default=[])
    ap.add_argument("--opt-b", action="append", default=[])
    a = ap.parse_args()
    ops = build_openings(a.engine_b)
    if a.pairs: ops = ops[:a.pairs]
    w = d = l = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(run_pair, [(a.engine_a, a.engine_b, o, a.movetime, a.opt_a, a.opt_b) for o in ops]):
            for r in res:
                if r > 0: w += 1
                elif r < 0: l += 1
                else: d += 1
    n = w + d + l
    s = max(0.001, min(0.999, (w + 0.5 * d) / n))
    elo = -400 * math.log10(1 / s - 1)
    var = (w * (1 - s) ** 2 + l * s ** 2 + d * (0.5 - s) ** 2) / n
    se = math.sqrt(var / n)
    err = 400 / math.log(10) * 1.96 * se / (s * (1 - s))
    los = 0.5 * (1 + math.erf((w - l) / math.sqrt(2 * max(1, w + l))))
    print(f"A vs B: +{w} ={d} -{l} n={n} | {s*100:.1f}% | Elo {elo:+.1f} ±{err:.1f} | LOS {los*100:.1f}%")


if __name__ == "__main__":
    main()
