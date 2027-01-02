#!/usr/bin/env python3
"""Reproducible paired-colour gauntlet runner for AegisCheckers-compatible UCI engines."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import queue
import random
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence


# Short two-ply ballot positions provide broad first-move coverage while
# avoiding dependence on a particular engine's deeper opening-book assets.
BASELINE_OPENINGS: list[list[str]] = [
    ["11-15", "23-19"], ["11-15", "22-18"], ["11-15", "23-18"],
    ["11-15", "21-17"], ["11-15", "24-19"], ["11-15", "24-20"],
    ["9-14", "22-18"], ["9-14", "22-17"], ["10-14", "22-18"],
    ["10-15", "22-18"], ["11-16", "24-20"], ["12-16", "24-20"],
    ["9-13", "22-18"], ["10-14", "24-19"],
]

# Additional short lines sampled from the engine's checked-in opening book.
# Keep each entry at a fixed two-ply prefix so the two engines start from the
# same fair opening-position distribution, while reducing overlap with baseline.
EXTENDED_OPENINGS: list[list[str]] = [
    ["9-14", "23-19"], ["9-14", "24-19"], ["9-14", "21-17"],
    ["9-13", "23-19"], ["9-13", "24-20"], ["9-13", "21-17"],
    ["10-14", "23-19"], ["10-14", "21-17"],
    ["10-15", "23-19"], ["10-15", "24-19"], ["10-15", "21-17"],
    ["11-15", "22-17"],
    ["11-16", "23-18"], ["11-16", "22-18"], ["11-16", "21-17"],
    ["12-16", "23-19"], ["12-16", "22-18"], ["12-16", "21-17"],
]

OPENING_SUITES: dict[str, list[list[str]]] = {
    "baseline": BASELINE_OPENINGS,
    "extended": BASELINE_OPENINGS + EXTENDED_OPENINGS,
}
MOVE_RE = re.compile(r"^(?:\d{1,2}-\d{1,2}|\d{1,2}(?:x\d{1,2})+)$")
FEN_SIDE_RE = re.compile(r"^([BW]):")
QUIET_RE = re.compile(r"(?:^|:)H(\d+)(?:$|:)")


class StrengthLabError(RuntimeError):
    pass


class EngineTimeout(StrengthLabError):
    pass


class EngineExited(StrengthLabError):
    pass


class EngineProtocolError(StrengthLabError):
    pass


SEARCH_STATS_KEYS = (
    "negamax_nodes",
    "qsearch_nodes",
    "tt_probes",
    "tt_hits",
    "tt_cutoffs",
    "q_tt_probes",
    "q_tt_hits",
    "q_tt_cutoffs",
    "move_nodes",
    "generated_moves",
    "searched_moves",
    "beta_cutoffs",
    "first_move_cutoffs",
    "cutoff_index_sum",
    "cutoffs_2_3",
    "cutoffs_4_7",
    "cutoffs_8_plus",
    "quiet_beta_cutoffs",
    "tactical_beta_cutoffs",
    "tt_move_first",
    "tt_move_searched",
    "tt_move_cutoffs",
    "lmr_attempts",
    "lmr_researches",
    "lmr_deeper_researches",
    "lmr_shallower_researches",
    "lmp_prunes",
    "futility_prunes",
    "lmr_history_prunes",
    "lmr_futility_prunes",
    "qsearch_move_nodes",
    "qsearch_generated_moves",
    "qsearch_searched_moves",
    "qsearch_beta_cutoffs",
)



def _git_output(repository_root: Path, *arguments: str) -> Optional[str]:
    """Run a bounded, read-only Git query; return None outside a usable checkout."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(repository_root), *arguments],
            check=True, capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def _sha256_file(path: Path) -> Optional[str]:
    """Return a streaming SHA-256 digest, or None if the file is unavailable."""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def engine_provenance(command: Sequence[str], cwd: Optional[str]) -> dict[str, Any]:
    """Capture source revision, worktree cleanliness, and executable identity."""
    working_directory = Path(cwd or Path.cwd()).expanduser().resolve()
    executable_token = Path(command[0]).expanduser()
    if executable_token.is_absolute():
        executable = executable_token
    else:
        local_candidate = working_directory / executable_token
        executable = local_candidate if local_candidate.is_file() else None
        if executable is None:
            located = shutil.which(command[0])
            executable = Path(located) if located else None
    if executable is not None:
        try:
            executable = executable.resolve()
        except OSError:
            pass

    repository_root_text = _git_output(working_directory, "rev-parse", "--show-toplevel")
    repository_root = Path(repository_root_text) if repository_root_text else None
    git_status = (
        _git_output(repository_root, "status", "--porcelain", "--untracked-files=normal")
        if repository_root is not None else None
    )
    return {
        "working_directory": str(working_directory),
        "repository_root": str(repository_root) if repository_root is not None else None,
        "git_commit": (
            _git_output(repository_root, "rev-parse", "HEAD")
            if repository_root is not None else None
        ),
        "git_branch": (
            _git_output(repository_root, "branch", "--show-current") or None
            if repository_root is not None else None
        ),
        "git_describe": (
            _git_output(repository_root, "describe", "--tags", "--always", "--dirty")
            if repository_root is not None else None
        ),
        "git_dirty": None if git_status is None else bool(git_status),
        "executable_path": str(executable) if executable is not None else None,
        "executable_sha256": _sha256_file(executable) if executable is not None else None,
    }


@dataclass(frozen=True)
class FenState:
    raw: str
    side: str
    quiet_plies: int
    repetition_key: str


@dataclass
class GameResult:
    pair: int
    game: int
    opening: list[str]
    a_color: str
    result: float
    outcome: str
    plies: int
    final_fen: str
    termination: str
    moves: list[str]
    search_trace: Optional[list[dict[str, Any]]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Summary:
    wins: int
    draws: int
    losses: int
    games: int
    pairs: int
    opening_groups: int
    score: float
    elo: float
    score_ci95: Optional[list[float]]
    elo_ci95: Optional[list[float]]
    paired_los: Optional[float]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if not math.isfinite(self.elo):
            payload["elo"] = None
            payload["elo_note"] = "unbounded: all games were wins" if self.elo > 0 else "unbounded: all games were losses"
        return payload


def parse_fen(fen: str) -> FenState:
    value = fen.strip()
    match = FEN_SIDE_RE.match(value)
    if not match:
        raise EngineProtocolError(f"Malformed engine FEN: {fen!r}")
    quiet_match = QUIET_RE.search(value)
    quiet_plies = int(quiet_match.group(1)) if quiet_match else 0
    repetition_key = ":".join(part for part in value.split(":") if not part.startswith("H"))
    return FenState(value, match.group(1), quiet_plies, repetition_key)


def is_valid_pdn_move(move: str) -> bool:
    if not MOVE_RE.fullmatch(move):
        return False
    try:
        squares = [int(value) for value in re.split(r"[-x]", move)]
    except ValueError:
        return False
    return all(1 <= square <= 32 for square in squares)


def expected_side(move_count: int) -> str:
    return "B" if move_count % 2 == 0 else "W"


def extract_book_openings(book_path: Path) -> list[list[str]]:
    """Extract every distinct complete even-ply prefix from src/book.cpp."""
    try:
        source = book_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise StrengthLabError(f"cannot read opening book {book_path}: {exc}") from exc

    line_re = re.compile(
        r'add_line\(\s*"[^"]*"\s*,\s*"([^"]+)"\s*,\s*\d+\s*\);'
    )
    prefixes: dict[tuple[str, ...], list[str]] = {}
    for match in line_re.finditer(source):
        moves = match.group(1).split()
        for end in range(2, len(moves) + 1, 2):
            prefix = tuple(moves[:end])
            if all(is_valid_pdn_move(move) for move in prefix):
                prefixes.setdefault(prefix, list(prefix))
    return [prefixes[key] for key in sorted(prefixes)]


def scheduled_openings(
    pairs: int, seed: int, suite: str = "baseline",
    book_path: Optional[Path] = None,
) -> list[list[str]]:
    """Return a balanced, reproducible schedule from a named opening suite."""
    if pairs < 1:
        raise ValueError("pairs must be positive")
    if suite == "book":
        if book_path is None:
            raise ValueError("book_path is required for the book opening suite")
        source = extract_book_openings(book_path)
    else:
        try:
            source = OPENING_SUITES[suite]
        except KeyError as exc:
            raise ValueError(
                f"unknown opening suite {suite!r}; choose from {', '.join([*OPENING_SUITES, 'book'])}"
            ) from exc
    if not source:
        raise ValueError(f"opening suite {suite!r} contains no opening positions")
    rng = random.Random(seed)
    schedule: list[list[str]] = []
    while len(schedule) < pairs:
        pool = [opening[:] for opening in source]
        rng.shuffle(pool)
        schedule.extend(pool[:pairs - len(schedule)])
    return schedule

def score_to_elo(score: float) -> float:
    if score <= 0.0:
        return float("-inf")
    if score >= 1.0:
        return float("inf")
    return 400.0 * math.log10(score / (1.0 - score))


def _sample_sd(values: Sequence[float]) -> Optional[float]:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _t_critical_95(degrees_of_freedom: int) -> float:
    # Two-sided 95% Student-t critical values for small paired samples.
    values = [
        0.0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365,
        2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069,
        2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
    ]
    if degrees_of_freedom < 1:
        raise ValueError("degrees of freedom must be positive")
    return values[degrees_of_freedom] if degrees_of_freedom < len(values) else 1.96


def _wilson_interval(score: float, observations: int) -> tuple[float, float]:
    # Bounded-score fallback when every paired opening has the same score and
    # the empirical paired variance is zero (a Student-t interval would collapse).
    z = 1.96
    z2 = z * z
    denom = 1.0 + z2 / observations
    center = (score + z2 / (2.0 * observations)) / denom
    half = z * math.sqrt(
        score * (1.0 - score) / observations + z2 / (4.0 * observations * observations)
    ) / denom
    return max(0.0, center - half), min(1.0, center + half)


def summarize(results: Sequence[GameResult]) -> Summary:
    wins = sum(result.result == 1.0 for result in results)
    draws = sum(result.result == 0.5 for result in results)
    losses = sum(result.result == 0.0 for result in results)
    games = len(results)
    score = (wins + 0.5 * draws) / games if games else 0.5
    elo = score_to_elo(score) if games else 0.0

    # First form each paired-colour match score. Then aggregate repeated
    # matches sharing the same opening into one independent statistical unit.
    by_pair: dict[int, list[GameResult]] = {}
    for result in results:
        by_pair.setdefault(result.pair, []).append(result)

    by_opening: dict[tuple[str, ...], list[float]] = {}
    for pair_id, pair_results in sorted(by_pair.items()):
        opening_keys = {tuple(item.opening) for item in pair_results}
        if len(opening_keys) != 1:
            raise ValueError(f"paired match {pair_id} contains inconsistent opening lines")
        opening_key = next(iter(opening_keys))
        pair_score = sum(item.result for item in pair_results) / len(pair_results)
        by_opening.setdefault(opening_key, []).append(pair_score)

    opening_scores = [
        sum(values) / len(values)
        for _, values in sorted(by_opening.items())
        if values
    ]
    mean_opening_score = (
        sum(opening_scores) / len(opening_scores) if opening_scores else 0.5
    )
    sd = _sample_sd(opening_scores)

    score_ci: Optional[list[float]] = None
    elo_ci: Optional[list[float]] = None
    paired_los: Optional[float] = None
    if opening_scores and sd is not None:
        if sd == 0.0:
            low, high = _wilson_interval(mean_opening_score, len(opening_scores))
        else:
            critical = _t_critical_95(len(opening_scores) - 1)
            margin = critical * sd / math.sqrt(len(opening_scores))
            low = max(0.0, mean_opening_score - margin)
            high = min(1.0, mean_opening_score + margin)
        score_ci = [low, high]
        epsilon = 1e-9
        elo_ci = [
            score_to_elo(min(1.0 - epsilon, max(epsilon, low))),
            score_to_elo(min(1.0 - epsilon, max(epsilon, high))),
        ]
        if sd == 0.0:
            paired_los = (
                1.0 if mean_opening_score > 0.5
                else 0.0 if mean_opening_score < 0.5
                else 0.5
            )
        else:
            z_score = (
                (mean_opening_score - 0.5) * math.sqrt(len(opening_scores)) / sd
            )
            paired_los = _normal_cdf(z_score)

    return Summary(
        int(wins), int(draws), int(losses), games, len(by_pair),
        len(opening_scores), score, elo, score_ci, elo_ci, paired_los,
    )


def parse_search_stats_line(line: str) -> Optional[dict[str, int]]:
    """Parse one machine-readable search telemetry line emitted after a UCI search."""
    prefix = "info string searchstats "
    if not line.startswith(prefix):
        return None
    parsed: dict[str, int] = {}
    for token in line[len(prefix):].split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        if key in SEARCH_STATS_KEYS:
            try:
                parsed[key] = int(value)
            except ValueError as exc:
                raise EngineProtocolError(
                    f"Malformed search counter in line: {line!r}"
                ) from exc
    if any(key not in parsed for key in SEARCH_STATS_KEYS):
        raise EngineProtocolError(f"Incomplete search telemetry line: {line!r}")
    if any(parsed[key] < 0 for key in SEARCH_STATS_KEYS):
        raise EngineProtocolError(f"Negative search counter in line: {line!r}")
    return parsed

def parse_search_info_line(line: str) -> Optional[dict[str, Any]]:
    """Parse one completed root-iteration UCI info line."""
    if not line.startswith("info depth "):
        return None

    tokens = line.split()
    parsed: dict[str, Any] = {}
    integer_fields = {
        "depth": "depth",
        "seldepth": "seldepth",
        "multipv": "multipv",
        "nodes": "nodes",
        "nps": "nps",
        "tbhits": "tbhits",
        "time": "time_ms",
    }
    index = 1
    while index < len(tokens):
        token = tokens[index]
        if token in integer_fields:
            if index + 1 >= len(tokens):
                raise EngineProtocolError(f"Missing value for {token!r} in UCI info line: {line!r}")
            try:
                parsed[integer_fields[token]] = int(tokens[index + 1])
            except ValueError as exc:
                raise EngineProtocolError(f"Malformed {token!r} in UCI info line: {line!r}") from exc
            index += 2
        elif token == "score":
            if index + 2 >= len(tokens) or tokens[index + 1] not in {"cp", "mate"}:
                raise EngineProtocolError(f"Malformed score in UCI info line: {line!r}")
            try:
                parsed["score_type"] = tokens[index + 1]
                parsed["score_value"] = int(tokens[index + 2])
            except ValueError as exc:
                raise EngineProtocolError(f"Malformed score value in UCI info line: {line!r}") from exc
            index += 3
        elif token == "pv":
            parsed["pv"] = tokens[index + 1:]
            break
        else:
            index += 1

    if "depth" not in parsed or "score_type" not in parsed:
        return None
    parsed.setdefault("seldepth", parsed["depth"])
    parsed.setdefault("multipv", 1)
    return parsed


class EngineProcess:
    """Line-oriented UCI wrapper with bounded waits and EOF detection."""

    def __init__(
        self, command: Sequence[str], options: Sequence[str], timeout: float,
        label: str, cwd: Optional[str] = None,
    ):
        if not command:
            raise ValueError(f"{label} engine command is empty")
        self.command = list(command)
        self.timeout = timeout
        self.label = label
        self.cwd = str(Path(cwd).resolve()) if cwd is not None else None
        self.engine_name: Optional[str] = None
        self.engine_author: Optional[str] = None
        self.startup_info: list[str] = []
        self.search_telemetry: dict[str, int] = {
            "searches": 0,
            **{key: 0 for key in SEARCH_STATS_KEYS},
        }
        self.last_search_info: list[dict[str, Any]] = []
        self.last_search_stats: Optional[dict[str, int]] = None
        self._closed = False
        self._lines: queue.Queue[Optional[str]] = queue.Queue()
        self._write_lock = threading.Lock()
        try:
            self.proc = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, bufsize=1, cwd=self.cwd,
            )
        except OSError as exc:
            raise StrengthLabError(f"Cannot start {label} engine: {exc}") from exc
        assert self.proc.stdout is not None
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        try:
            self.send("uci")
            self._read_uci_handshake()
            for option in options:
                if "=" not in option:
                    raise ValueError(f"Invalid {label} option {option!r}; expected NAME=VALUE")
                name, value = option.split("=", 1)
                if not name.strip():
                    raise ValueError(f"Empty option name in {option!r}")
                self.send(f"setoption name {name.strip()} value {value}")
            self.ready()
        except Exception:
            self.close()
            raise

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self._lines.put(line.rstrip("\r\n"))
        except (OSError, ValueError):
            # close() may need to close stdout to unblock a stuck reader.
            pass
        finally:
            self._lines.put(None)

    def _read_uci_handshake(self) -> None:
        def capture_identity(line: str) -> bool:
            if line.startswith("id name "):
                self.engine_name = line[len("id name "):].strip()
            elif line.startswith("id author "):
                self.engine_author = line[len("id author "):].strip()
            elif line.startswith("info string "):
                self.startup_info.append(line[len("info string "):].strip())
            return line == "uciok"

        self._read_until(capture_identity, self.timeout, "uciok")

    def send(self, command: str) -> None:
        if self.proc.poll() is not None:
            raise EngineExited(f"{self.label} engine exited with code {self.proc.returncode}")
        assert self.proc.stdin is not None
        try:
            with self._write_lock:
                self.proc.stdin.write(command + "\n")
                self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise EngineExited(f"Could not write to {self.label} engine: {exc}") from exc

    def _read_until(self, predicate, timeout: float, expected: str) -> str:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EngineTimeout(f"{self.label} engine timed out waiting for {expected}")
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty as exc:
                raise EngineTimeout(f"{self.label} engine timed out waiting for {expected}") from exc
            if line is None:
                raise EngineExited(
                    f"{self.label} engine closed stdout waiting for {expected} "
                    f"(exit code {self.proc.poll()})"
                )
            if predicate(line):
                return line

    def ready(self) -> None:
        self.send("isready")
        self._read_until(lambda line: line == "readyok", self.timeout, "readyok")

    def new_game(self) -> None:
        self.send("ucinewgame")
        self.ready()

    def position_fen(self, moves: Sequence[str]) -> FenState:
        command = "position startpos"
        if moves:
            command += " moves " + " ".join(moves)
        self.send(command)
        self.send("fen")
        line = self._read_until(lambda item: item.startswith("fen "), self.timeout, "fen response")
        return parse_fen(line[4:])


    def validate_position(self, moves: Sequence[str]) -> tuple[int, int]:
        command = "position startpos"
        if moves:
            command += " moves " + " ".join(moves)
        self.send(command)
        self.send("validate")
        line = self._read_until(
            lambda item: item.startswith("validation "),
            self.timeout,
            "validation response",
        )
        tokens = line.split()
        if len(tokens) != 3:
            raise EngineProtocolError(f"{self.label} malformed validation response: {line!r}")
        try:
            return int(tokens[1]), int(tokens[2])
        except ValueError as exc:
            raise EngineProtocolError(f"{self.label} malformed validation counters: {line!r}") from exc

    def legal_moves(self) -> list[str]:
        self.send("legalmoves")
        line = self._read_until(
            lambda item: item.startswith("legalmoves"),
            self.timeout,
            "legal-moves response",
        )
        return line.split()[1:]

    def bestmove(self, moves: Sequence[str], movetime_ms: Optional[int], nodes: Optional[int]) -> str:
        self.last_search_info = []
        self.last_search_stats = None
        command = "position startpos"
        if moves:
            command += " moves " + " ".join(moves)
        self.send(command)
        self.send(f"go nodes {nodes}" if nodes is not None else f"go movetime {movetime_ms}")

        def capture_search_stats(item: str) -> bool:
            info = parse_search_info_line(item)
            if info is not None:
                self.last_search_info.append(info)
            parsed = parse_search_stats_line(item)
            if parsed is not None:
                self.last_search_stats = parsed
                self.search_telemetry["searches"] += 1
                for key in SEARCH_STATS_KEYS:
                    self.search_telemetry[key] += parsed[key]
            return item.startswith("bestmove ")

        line = self._read_until(capture_search_stats, self.timeout, "bestmove")
        tokens = line.split()
        if len(tokens) < 2:
            raise EngineProtocolError(f"{self.label} malformed bestmove line: {line!r}")
        move = tokens[1]
        if move.lower() in {"none", "0000", "(none)"}:
            return "none"
        if not is_valid_pdn_move(move):
            raise EngineProtocolError(f"{self.label} invalid PDN move token: {move!r}")
        return move

    def close(self) -> None:
        """Stop the child process and close every pipe; safe to call repeatedly."""
        if not hasattr(self, "proc") or self._closed:
            return
        self._closed = True

        try:
            if self.proc.poll() is None:
                try:
                    if self.proc.stdin is not None and not self.proc.stdin.closed:
                        with self._write_lock:
                            self.proc.stdin.write("quit\n")
                            self.proc.stdin.flush()
                except (BrokenPipeError, OSError, ValueError):
                    pass

                try:
                    self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    try:
                        self.proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            if self.proc.stdin is not None and not self.proc.stdin.closed:
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass

            if hasattr(self, "_reader"):
                self._reader.join(timeout=2.0)
                if self._reader.is_alive() and self.proc.stdout is not None:
                    # A misbehaving child can keep stdout open after quit.
                    try:
                        self.proc.stdout.close()
                    except OSError:
                        pass
                    self._reader.join(timeout=2.0)

            if self.proc.stdout is not None and not self.proc.stdout.closed:
                try:
                    self.proc.stdout.close()
                except OSError:
                    pass


def validate_opening_suite(referee: EngineProcess, openings: Sequence[Sequence[str]]) -> int:
    """Preflight every distinct opening and report all invalid lines together."""
    unique_openings = sorted({tuple(opening) for opening in openings})
    if not unique_openings:
        raise StrengthLabError("opening schedule is empty")

    referee.new_game()
    applied, expected = referee.validate_position([])
    if applied != expected:
        raise EngineProtocolError("Referee could not validate the empty start position")

    failures: list[str] = []
    for opening in unique_openings:
        moves: list[str] = []
        current = referee.position_fen(moves)
        if current.side != expected_side(0):
            raise EngineProtocolError("Unexpected side to move at startpos")

        for ply, move in enumerate(opening, start=1):
            if not is_valid_pdn_move(move):
                failures.append(
                    f"invalid PDN notation: opening={list(opening)}, ply={ply}, move={move}"
                )
                break

            moves.append(move)
            applied, expected = referee.validate_position(moves)
            if applied != expected:
                legal_position = referee.position_fen(moves[:applied])
                legal_moves = referee.legal_moves()
                failures.append(
                    f"illegal opening={list(opening)}, ply={ply}, "
                    f"applied={applied}/{expected}, position={legal_position.raw}, "
                    f"legal_moves={legal_moves}"
                )
                break

            current = referee.position_fen(moves)
            if current.side != expected_side(len(moves)):
                raise EngineProtocolError(
                    f"Opening {list(opening)} has inconsistent side-to-move after ply {ply}"
                )

    if failures:
        details = "\n".join(f"  - {failure}" for failure in failures)
        raise StrengthLabError(
            f"Opening preflight found {len(failures)} invalid prefix(es) "
            f"among {len(unique_openings)} distinct openings:\n{details}"
        )

    return len(unique_openings)


def _candidate_to_move(a_is_black: bool, side: str) -> bool:
    return (side == "B") == a_is_black


def _game_result(
    pair: int, game: int, opening: Sequence[str], a_is_black: bool, result: float,
    plies: int, final_fen: str, termination: str, moves: Sequence[str],
    search_trace: Optional[list[dict[str, Any]]] = None,
) -> GameResult:
    outcome = "win" if result == 1.0 else "draw" if result == 0.5 else "loss"
    return GameResult(
        pair, game, list(opening), "black" if a_is_black else "white",
        result, outcome, plies, final_fen, termination, list(moves), search_trace,
    )


def play_game(
    engine_a: EngineProcess, engine_b: EngineProcess, opening: Sequence[str],
    a_is_black: bool, pair: int, game: int, movetime_ms: Optional[int],
    nodes: Optional[int], max_plies: int, capture_search_trace: bool = False,
) -> GameResult:
    """Play one game; optionally retain one root-search trace per played position."""
    search_trace: Optional[list[dict[str, Any]]] = [] if capture_search_trace else None

    def finish(*args: Any) -> GameResult:
        return _game_result(*args, search_trace=search_trace)

    engine_a.new_game()
    engine_b.new_game()
    moves: list[str] = []
    seen: dict[str, int] = {}
    referee = engine_a

    applied, expected = referee.validate_position(moves)
    if applied != expected:
        raise EngineProtocolError("Referee could not validate the empty start position")
    current = referee.position_fen(moves)
    if current.side != expected_side(len(moves)):
        raise EngineProtocolError("Unexpected side to move at startpos")
    seen[current.repetition_key] = 1

    for move in opening:
        if len(moves) >= max_plies:
            raise StrengthLabError("max-plies is shorter than the selected opening")
        if not is_valid_pdn_move(move):
            raise StrengthLabError(f"Invalid built-in opening move: {move}")
        moves.append(move)
        applied, expected = referee.validate_position(moves)
        if applied != expected:
            raise StrengthLabError(
                f"Built-in opening is illegal at ply {len(moves)}: "
                f"{moves}; referee applied {applied}/{expected} plies"
            )
        current = referee.position_fen(moves)
        if current.side != expected_side(len(moves)):
            raise EngineProtocolError(
                f"Built-in opening has an inconsistent side at ply {len(moves)}: {moves}"
            )
        seen[current.repetition_key] = seen.get(current.repetition_key, 0) + 1

    # Engine A is the referee and must support the custom "fen" and "validate" commands.
    # Engine B may be an older UCI-compatible revision without those diagnostics.
    # command; every move it returns is still replayed and checked by A.

    while len(moves) <= max_plies:
        a_to_move = _candidate_to_move(a_is_black, current.side)
        to_move = engine_a if a_to_move else engine_b
        try:
            move = to_move.bestmove(moves, movetime_ms, nodes)
        except EngineTimeout:
            return finish(
                pair, game, opening, a_is_black, 0.0 if a_to_move else 1.0,
                len(moves), current.raw, f"timeout:{to_move.label}", moves,
            )
        except EngineExited:
            return finish(
                pair, game, opening, a_is_black, 0.0 if a_to_move else 1.0,
                len(moves), current.raw, f"engine-exit:{to_move.label}", moves,
            )

        if search_trace is not None:
            search_trace.append({
                "ply": len(moves),
                "side_to_move": current.side,
                "engine": to_move.label,
                "a_to_move": a_to_move,
                "position_fen": current.raw,
                "moves_before": list(moves),
                "bestmove": move,
                "iterations": list(getattr(to_move, "last_search_info", [])),
                "search_stats": getattr(to_move, "last_search_stats", None),
            })

        if move == "none":
            return finish(
                pair, game, opening, a_is_black, 0.0 if a_to_move else 1.0,
                len(moves), current.raw, "no-legal-move", moves,
            )

        # Confirm the player has a legal move before claiming a draw at this node.
        if current.quiet_plies >= 80:
            return finish(
                pair, game, opening, a_is_black, 0.5, len(moves), current.raw,
                "forty-move-rule", moves,
            )
        if current.quiet_plies >= 4 and seen.get(current.repetition_key, 0) >= 3:
            return finish(
                pair, game, opening, a_is_black, 0.5, len(moves), current.raw,
                "threefold-repetition", moves,
            )

        if len(moves) >= max_plies:
            return finish(
                pair, game, opening, a_is_black, 0.5, len(moves), current.raw,
                "max-plies-adjudication", moves,
            )

        moves.append(move)
        applied, expected = referee.validate_position(moves)
        if applied != expected:
            return finish(
                pair, game, opening, a_is_black, 0.0 if a_to_move else 1.0,
                len(moves) - 1, current.raw, f"illegal-move:{to_move.label}:{move}",
                moves[:-1],
            )
        next_state = referee.position_fen(moves)
        if next_state.side != expected_side(len(moves)):
            return finish(
                pair, game, opening, a_is_black, 0.0 if a_to_move else 1.0,
                len(moves) - 1, current.raw, f"illegal-move:{to_move.label}:{move}",
                moves[:-1],
            )

        current = next_state
        seen[current.repetition_key] = seen.get(current.repetition_key, 0) + 1
    return finish(
        pair, game, opening, a_is_black, 0.5, len(moves), current.raw,
        "max-plies-adjudication", moves,
    )


def _parse_command(value: str, label: str) -> list[str]:
    command = shlex.split(value)
    if not command:
        raise argparse.ArgumentTypeError(f"{label} command must not be empty")
    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run deterministic paired-colour AegisCheckers engine gauntlets."
    )
    parser.add_argument("engine_a", help="candidate engine command")
    parser.add_argument("engine_b", help="incumbent engine command")
    parser.add_argument("--pairs", type=int, default=14, help="paired opening match sets; each plays both colours")
    parser.add_argument(
        "--opening-suite", choices=[*sorted(OPENING_SUITES), "book"], default="baseline",
        help="baseline (14), extended (32), or all complete book prefixes",
    )
    parser.add_argument(
        "--book-path", type=Path, default=Path("src/book.cpp"),
        help="book source for --opening-suite book (default: src/book.cpp)",
    )

    parser.add_argument(
        "--validate-openings-only", action="store_true",
        help="validate the entire selected suite with engine A and exit without playing games",
    )
    parser.add_argument("--seed", type=int, default=20261220, help="opening-order seed")
    search = parser.add_mutually_exclusive_group()
    search.add_argument("--movetime-ms", type=int, default=100, help="time per move (default: 100 ms)")
    search.add_argument("--nodes", type=int, help="node budget per move")
    parser.add_argument("--timeout", type=float, default=30.0, help="engine response timeout in seconds")
    parser.add_argument(
        "--require-clean", action="store_true",
        help="abort unless both engine checkouts are clean Git worktrees",
    )
    parser.add_argument("--cwd-a", help="working directory for engine A (loads its relative NNUE/tablebase files)")
    parser.add_argument("--cwd-b", help="working directory for engine B (loads its relative NNUE/tablebase files)")
    parser.add_argument("--label-a", help="human-readable candidate revision label recorded in metadata")
    parser.add_argument("--label-b", help="human-readable incumbent revision label recorded in metadata")
    parser.add_argument("--max-plies", type=int, default=200, help="maximum total plies before draw")
    parser.add_argument(
        "--trace-search", action="store_true",
        help="embed per-ply FEN, iterative-deepening scores/PVs, and search counters in each game record",
    )
    parser.add_argument("--opt-a", action="append", default=None, metavar="NAME=VALUE")
    parser.add_argument("--opt-b", action="append", default=None, metavar="NAME=VALUE")
    parser.add_argument("--output", default="strength-lab.jsonl", help="per-game JSONL output")
    parser.add_argument("--summary", default="strength-lab-summary.json", help="summary JSON output")
    return parser


def _print_summary(summary: Summary) -> None:
    print("\nAegis Strength Lab — Candidate A vs Incumbent B")
    print(
        f"Games: {summary.games} in {summary.pairs} paired match sets "
        f"across {summary.opening_groups} distinct openings"
    )
    print(f"Observed game score: +{summary.wins} ={summary.draws} -{summary.losses} ({summary.score * 100:.2f}%)")
    print("Opening-group interval and LOS are exploratory diagnostics, not a calibrated engine Elo rating.")
    elo_text = f"{summary.elo:+.1f}" if math.isfinite(summary.elo) else ("+inf" if summary.elo > 0 else "-inf")
    print(f"Estimated Elo difference: {elo_text}")
    if summary.elo_ci95:
        low, high = summary.elo_ci95
        print(f"Paired 95% Elo interval: [{low:+.1f}, {high:+.1f}]")
        assert summary.paired_los is not None
        print(f"Paired likelihood of superiority (approx.): {summary.paired_los * 100:.1f}%")
    else:
        print("Opening-level confidence interval: unavailable (need at least two distinct openings)")
    print("Results: JSONL game log + JSON summary")


def run(args: argparse.Namespace) -> Optional[Summary]:
    if args.pairs < 1 or args.max_plies < 2 or args.timeout <= 0:
        raise ValueError("pairs and timeout must be positive; max-plies must be at least two")
    if args.nodes is not None and args.nodes < 1:
        raise ValueError("nodes must be positive")
    if args.movetime_ms is not None and args.movetime_ms < 1:
        raise ValueError("movetime-ms must be positive")

    command_a = _parse_command(args.engine_a, "engine A")
    command_b = _parse_command(args.engine_b, "engine B")
    def options_with_defaults(user_options: Optional[list[str]]) -> list[str]:
        options = ["OwnBook=false"]
        for option in user_options or []:
            key = option.split("=", 1)[0].strip().lower()
            if key == "ownbook":
                options = [item for item in options if item.split("=", 1)[0].strip().lower() != "ownbook"]
            options.append(option)
        return options

    options_a = options_with_defaults(args.opt_a)
    options_b = options_with_defaults(args.opt_b)
    provenance_a = engine_provenance(command_a, args.cwd_a)
    provenance_b = engine_provenance(command_b, args.cwd_b)
    if args.require_clean:
        for label, provenance in (("A", provenance_a), ("B", provenance_b)):
            if provenance["git_commit"] is None or provenance["git_dirty"] is None:
                raise StrengthLabError(
                    f"Engine {label} checkout is not a readable Git repository; "
                    "--require-clean cannot verify it"
                )
            if provenance["git_dirty"]:
                raise StrengthLabError(
                    f"Engine {label} checkout has uncommitted or untracked changes; "
                    "--require-clean requires a clean worktree"
                )
    run_started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if args.validate_openings_only:
        openings = (
            extract_book_openings(args.book_path)
            if args.opening_suite == "book"
            else [opening[:] for opening in OPENING_SUITES[args.opening_suite]]
        )
    else:
        openings = scheduled_openings(
            args.pairs, args.seed, args.opening_suite,
            args.book_path if args.opening_suite == "book" else None,
        )

    output_path = Path(args.output)
    summary_path = Path(args.summary)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    engine_a = EngineProcess(command_a, options_a, args.timeout, "A", cwd=args.cwd_a)
    try:
        engine_b = EngineProcess(command_b, options_b, args.timeout, "B", cwd=args.cwd_b)
    except Exception:
        engine_a.close()
        raise

    results: list[GameResult] = []
    try:
        validated_openings = validate_opening_suite(engine_a, openings)
        if args.validate_openings_only:
            print(
                f"Validated {validated_openings} distinct {args.opening_suite} "
                f"opening prefixes with {engine_a.engine_name or 'engine A'}.",
                flush=True,
            )
            return None

        with output_path.open("w", encoding="utf-8") as stream:
            metadata = {
                "type": "metadata",
                "run_started_utc": run_started_utc,
                "runtime": {
                    "python": platform.python_version(),
                    "system": platform.system(),
                    "release": platform.release(),
                    "machine": platform.machine(),
                    "implementation": platform.python_implementation(),
                },
                "engine_a_provenance": provenance_a,
                "engine_b_provenance": provenance_b,
                "engine_a": command_a, "engine_b": command_b,
                "engine_a_id_name": engine_a.engine_name,
                "engine_a_id_author": engine_a.engine_author,
                "engine_a_startup_info": engine_a.startup_info,
                "engine_b_id_name": engine_b.engine_name,
                "engine_b_id_author": engine_b.engine_author,
                "engine_b_startup_info": engine_b.startup_info,
                "label_a": args.label_a or engine_a.engine_name,
                "label_b": args.label_b or engine_b.engine_name,
                "cwd_a": engine_a.cwd or str(Path.cwd().resolve()),
                "cwd_b": engine_b.cwd or str(Path.cwd().resolve()),
                "options_a": options_a, "options_b": options_b, "pairs": args.pairs,
                "opening_suite": args.opening_suite,
                "distinct_openings_available": (
                    len(extract_book_openings(args.book_path))
                    if args.opening_suite == "book"
                    else len(OPENING_SUITES[args.opening_suite])
                ),
                "distinct_openings_scheduled": validated_openings,
                "seed": args.seed,
                "movetime_ms": args.movetime_ms if args.nodes is None else None,
                "nodes": args.nodes, "max_plies": args.max_plies,
                "trace_search": args.trace_search,
            }
            stream.write(json.dumps(metadata, sort_keys=True) + "\n")
            stream.flush()

            for pair_index, opening in enumerate(openings, start=1):
                for game_in_pair, a_is_black in enumerate((True, False), start=1):
                    game_number = (pair_index - 1) * 2 + game_in_pair
                    result = play_game(
                        engine_a, engine_b, opening, a_is_black, pair_index,
                        game_number, args.movetime_ms if args.nodes is None else None,
                        args.nodes, args.max_plies, capture_search_trace=args.trace_search,
                    )
                    results.append(result)
                    stream.write(json.dumps({"type": "game", **result.to_dict()}, sort_keys=True) + "\n")
                    stream.flush()
                    print(
                        f"Pair {pair_index}/{args.pairs}, game {game_in_pair}/2: "
                        f"A {result.outcome} ({result.termination}), plies={result.plies}",
                        flush=True,
                    )

            summary = summarize(results)
            search_telemetry = {
                "engine_a": dict(engine_a.search_telemetry),
                "engine_b": dict(engine_b.search_telemetry),
            }
            stream.write(json.dumps(
                {"type": "search_telemetry", **search_telemetry}, sort_keys=True
            ) + "\n")
            stream.flush()
            payload = {
                "type": "summary",
                **summary.to_dict(),
                "search_telemetry": search_telemetry,
                "run_metadata": metadata,
            }
            stream.write(json.dumps(payload, sort_keys=True) + "\n")
            stream.flush()
            summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    finally:
        engine_a.close()
        engine_b.close()

    _print_summary(summary)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except (StrengthLabError, ValueError, OSError) as exc:
        print(f"strength-lab: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
