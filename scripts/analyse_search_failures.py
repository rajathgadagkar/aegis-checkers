#!/usr/bin/env python3
"""Triage root-search traces emitted by strength_lab.py --trace-search.

Adjacent scores are normalized to engine A's perspective. Large swings are
screening clues only: they should be re-analyzed from the same FENs with both
configurations and an identical node budget before being attributed to a move.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence


def load_jsonl(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load metadata and completed game records from a strength-lab JSONL file."""
    metadata: dict[str, Any] = {}
    games: list[dict[str, Any]] = []
    try:
        stream = path.open("r", encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc

    with stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"JSONL line {line_number} is not an object")
            if record.get("type") == "metadata":
                metadata = record
            elif record.get("type") == "game":
                games.append(record)
    return metadata, games


def final_score_a_cp(position: dict[str, Any]) -> Optional[int]:
    """Return the deepest completed single-PV score in engine A's perspective."""
    iterations = position.get("iterations")
    if not isinstance(iterations, list):
        return None

    selected: Optional[dict[str, Any]] = None
    for info in iterations:
        if not isinstance(info, dict) or info.get("multipv", 1) != 1:
            continue
        if info.get("score_type") != "cp":
            continue
        if not isinstance(info.get("score_value"), int):
            continue
        if selected is None or info.get("depth", 0) >= selected.get("depth", 0):
            selected = info

    if selected is None:
        return None
    score = selected["score_value"]
    return score if position.get("a_to_move") is True else -score


def collect_eval_swings(
    games: Sequence[dict[str, Any]], losses_only: bool = False,
) -> list[dict[str, Any]]:
    """Rank one-ply root-score changes, normalized to candidate A's perspective."""
    swings: list[dict[str, Any]] = []
    for game in games:
        if losses_only and game.get("result") != 0.0:
            continue
        trace = game.get("search_trace")
        if not isinstance(trace, list):
            continue

        for before, after in zip(trace, trace[1:]):
            if not isinstance(before, dict) or not isinstance(after, dict):
                continue
            score_before = final_score_a_cp(before)
            score_after = final_score_a_cp(after)
            if score_before is None or score_after is None:
                continue

            delta = score_after - score_before
            swings.append({
                "pair": game.get("pair"),
                "game": game.get("game"),
                "result": game.get("result"),
                "outcome": game.get("outcome"),
                "a_color": game.get("a_color"),
                "ply": before.get("ply"),
                "mover": before.get("engine"),
                "move": before.get("bestmove"),
                "score_before_a_cp": score_before,
                "score_after_a_cp": score_after,
                "delta_a_cp": delta,
                "abs_delta_a_cp": abs(delta),
                "position_fen": before.get("position_fen"),
                "moves_before": before.get("moves_before", []),
                "next_position_fen": after.get("position_fen"),
            })

    swings.sort(key=lambda item: (
        item["abs_delta_a_cp"],
        item["pair"] if isinstance(item["pair"], int) else -1,
        item["game"] if isinstance(item["game"], int) else -1,
    ), reverse=True)
    return swings


def render_report(
    metadata: dict[str, Any],
    games: Sequence[dict[str, Any]],
    swings: Sequence[dict[str, Any]],
    top: int = 25,
    losses_only: bool = False,
) -> str:
    """Render a compact Markdown triage report."""
    traced = sum(isinstance(game.get("search_trace"), list) for game in games)
    losses = sum(game.get("result") == 0.0 for game in games)
    draws = sum(game.get("result") == 0.5 for game in games)
    wins = sum(game.get("result") == 1.0 for game in games)
    label_a = metadata.get("label_a") or metadata.get("engine_a_id_name") or "Engine A"
    label_b = metadata.get("label_b") or metadata.get("engine_b_id_name") or "Engine B"

    lines = [
        "# AegisCheckers search-failure triage",
        "",
        f"- Engine A: {label_a}",
        f"- Engine B: {label_b}",
        f"- Games: {len(games)} ({wins} wins, {draws} draws, {losses} losses from A's perspective)",
        f"- Games with trace records: {traced}/{len(games)}",
        f"- Adjacent root-score pairs: {len(swings)}",
        f"- Filter: {'A losses only' if losses_only else 'all game results'}",
        "",
        "Scores are the deepest completed single-PV centipawn scores, normalized to Engine A's perspective.",
        "Each change compares the score before a move with the score at the next searched position.",
        "The two positions may have been searched by different engine configurations. Treat large swings as triage clues, not proof of a blunder or a calibrated evaluation change.",
        "",
        "## Largest adjacent-position swings",
        "",
    ]

    if not swings:
        lines.append("No adjacent positions had usable centipawn scores in their traces.")
        return "\n".join(lines) + "\n"

    for index, swing in enumerate(swings[:max(0, top)], start=1):
        lines.extend([
            f"### {index}. Pair {swing['pair']}, game {swing['game']}, ply {swing['ply']}",
            "",
            f"- Outcome from A's perspective: **{swing['outcome']}**; A played {swing['a_color']}.",
            f"- Mover: {swing['mover']}; move: `{swing['move']}`.",
            f"- A-perspective score: {swing['score_before_a_cp']:+d} cp → {swing['score_after_a_cp']:+d} cp (Δ {swing['delta_a_cp']:+d} cp).",
            f"- Position FEN: `{swing['position_fen']}`.",
            f"- PDN before move: `{' '.join(swing['moves_before'])}`.",
            f"- Next FEN: `{swing['next_position_fen']}`.",
            "",
        ])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rank large root-score swings in a strength_lab --trace-search JSONL log."
    )
    parser.add_argument("input", type=Path, help="JSONL file produced with --trace-search")
    parser.add_argument("--top", type=int, default=25, help="number of swings to print")
    parser.add_argument(
        "--losses-only", action="store_true",
        help="only consider games that ended as losses for engine A",
    )
    parser.add_argument("--output", type=Path, help="write Markdown report to this path instead of stdout")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.top < 1:
        print("analyse-search-failures: --top must be positive", file=sys.stderr)
        return 2
    try:
        metadata, games = load_jsonl(args.input)
        swings = collect_eval_swings(games, losses_only=args.losses_only)
        report = render_report(metadata, games, swings, args.top, args.losses_only)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(report, encoding="utf-8")
        else:
            sys.stdout.write(report)
    except (OSError, ValueError) as exc:
        print(f"analyse-search-failures: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
