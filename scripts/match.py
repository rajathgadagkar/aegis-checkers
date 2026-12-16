#!/usr/bin/env python3
"""Head-to-head match runner for AegisCheckers builds with Elo & LOS reporting."""

import argparse
import math
import subprocess
import sys

OPENINGS = [
    ["11-15", "23-19"],
    ["11-15", "22-18"],
    ["11-15", "23-18"],
    ["11-15", "21-17"],
    ["11-15", "24-19"],
    ["11-15", "24-20"],
    ["9-14", "22-18"],
    ["9-14", "22-17"],
    ["10-14", "22-18"],
    ["10-15", "22-18"],
    ["11-16", "24-20"],
    ["12-16", "24-20"],
    ["9-13", "22-18"],
    ["10-14", "24-19"],
]


class EngineProc:
    def __init__(self, path, options):
        self.proc = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.send("uci")
        self.wait_for("uciok")
        for opt in options:
            name, val = opt.split("=", 1)
            self.send(f"setoption name {name} value {val}")
        self.send("isready")
        self.wait_for("readyok")

    def send(self, cmd):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def wait_for(self, token):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                return ""
            if line.strip().startswith(token):
                return line.strip()

    def bestmove(self, moves, movetime_ms):
        if moves:
            self.send("position startpos moves " + " ".join(moves))
        else:
            self.send("position startpos")
        self.send(f"go movetime {movetime_ms}")
        line = self.wait_for("bestmove")
        parts = line.split()
        return parts[1] if len(parts) >= 2 else "none"

    def close(self):
        try:
            self.send("quit")
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


def play_game(eng_black, eng_white, opening, movetime_ms):
    moves = list(opening)
    eng_black.send("ucinewgame")
    eng_white.send("ucinewgame")
    for ply in range(200):
        eng = eng_black if (len(moves) % 2 == 0) else eng_white
        mv = eng.bestmove(moves, movetime_ms)
        if mv == "none":
            return -1 if (len(moves) % 2 == 0) else 1
        moves.append(mv)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine_a")
    ap.add_argument("engine_b")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--movetime", type=int, default=50)
    ap.add_argument("--opt-a", action="append", default=["OwnBook=false"])
    ap.add_argument("--opt-b", action="append", default=["OwnBook=false"])
    args = ap.parse_args()

    ea = EngineProc(args.engine_a, args.opt_a)
    eb = EngineProc(args.engine_b, args.opt_b)

    w, d, l = 0, 0, 0
    try:
        for g in range(args.games):
            op = OPENINGS[(g // 2) % len(OPENINGS)]
            if g % 2 == 0:
                res = play_game(ea, eb, op, args.movetime)
            else:
                res = -play_game(eb, ea, op, args.movetime)
            if res > 0:
                w += 1
            elif res < 0:
                l += 1
            else:
                d += 1
            score = (w + 0.5 * d) / (g + 1)
            print(f"Game {g+1}/{args.games}: +{w} ={d} -{l} ({score*100:.1f}%)", flush=True)
    finally:
        ea.close()
        eb.close()

    n = w + d + l
    if n > 0:
        s = max(0.001, min(0.999, (w + 0.5 * d) / n))
        elo = -400.0 * math.log10(1.0 / s - 1.0)
        print(f"\nFinal (A vs B): +{w} ={d} -{l} | Score: {s*100:.1f}% | Elo diff: {elo:+.1f}")


if __name__ == "__main__":
    main()
