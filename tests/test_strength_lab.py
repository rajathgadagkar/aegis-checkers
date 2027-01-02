import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import strength_lab as lab


class FakeEngine:
    def __init__(self, label, move="none", quiet_plies=0, wrong_side_after=None, repeat_position=False, invalid_at=None):
        self.label = label
        self.move = move
        self.quiet_plies = quiet_plies
        self.wrong_side_after = wrong_side_after
        self.repeat_position = repeat_position
        self.invalid_at = invalid_at

    def validate_position(self, moves):
        if self.invalid_at is not None and len(moves) >= self.invalid_at:
            return self.invalid_at - 1, len(moves)
        return len(moves), len(moves)

    def legal_moves(self):
        return ["11-15"]

    def new_game(self):
        pass

    def position_fen(self, moves):
        side = lab.expected_side(len(moves))
        if self.wrong_side_after == len(moves):
            side = "B" if side == "W" else "W"
        quiet = f":H{self.quiet_plies}" if self.quiet_plies else ""
        if self.repeat_position:
            return lab.parse_fen(f"{side}:W21,22,23:B1,2,3{quiet}")
        return lab.parse_fen(f"{side}:W21,22,23:B1,2,3{quiet}")

    def bestmove(self, moves, movetime_ms, nodes):
        return self.move


SEARCH_TEST_KEYS = ["negamax_nodes","qsearch_nodes","tt_probes","tt_hits","tt_cutoffs","q_tt_probes","q_tt_hits","q_tt_cutoffs","move_nodes","generated_moves","searched_moves","beta_cutoffs","first_move_cutoffs","cutoff_index_sum","cutoffs_2_3","cutoffs_4_7","cutoffs_8_plus","quiet_beta_cutoffs","tactical_beta_cutoffs","tt_move_first","tt_move_searched","tt_move_cutoffs","lmr_attempts","lmr_researches","lmr_deeper_researches","lmr_shallower_researches","lmp_prunes","futility_prunes","lmr_history_prunes","lmr_futility_prunes","qsearch_move_nodes","qsearch_generated_moves","qsearch_searched_moves","qsearch_beta_cutoffs"]


class StrengthLabTests(unittest.TestCase):
    def test_search_stats_parser_validates_complete_nonnegative_records(self):
        line = "info string searchstats " + " ".join(
            f"{key}={index}" for index, key in enumerate(SEARCH_TEST_KEYS)
        )
        parsed = lab.parse_search_stats_line(line)
        self.assertEqual(parsed["negamax_nodes"], 0)
        self.assertEqual(parsed["qsearch_beta_cutoffs"], len(SEARCH_TEST_KEYS) - 1)
        self.assertIsNone(lab.parse_search_stats_line("info depth 8 score cp 12"))
        with self.assertRaises(lab.EngineProtocolError):
            lab.parse_search_stats_line("info string searchstats negamax_nodes=1")
        with self.assertRaises(lab.EngineProtocolError):
            bad = line.replace("negamax_nodes=0", "negamax_nodes=-1")
            lab.parse_search_stats_line(bad)
    def test_search_info_parser_captures_score_depth_and_pv(self):
        parsed = lab.parse_search_info_line(
            "info depth 8 seldepth 11 score cp -37 nodes 1234 nps 5678 time 9 pv 11-15 22-18"
        )
        self.assertEqual(parsed, {
            "depth": 8, "seldepth": 11, "score_type": "cp", "score_value": -37,
            "nodes": 1234, "nps": 5678, "time_ms": 9, "pv": ["11-15", "22-18"],
            "multipv": 1,
        })
        mate = lab.parse_search_info_line(
            "info depth 12 score mate -3 nodes 99 pv 11x18x25"
        )
        self.assertEqual(mate["score_type"], "mate")
        self.assertEqual(mate["score_value"], -3)
        self.assertIsNone(lab.parse_search_info_line("info string searchstats"))
        with self.assertRaises(lab.EngineProtocolError):
            lab.parse_search_info_line("info depth 8 score cp nope pv 11-15")

    def test_opening_schedule_is_reproducible(self):
        first = lab.scheduled_openings(20, 1234)
        second = lab.scheduled_openings(20, 1234)
        other = lab.scheduled_openings(20, 5678)
        extended = lab.scheduled_openings(50, 1234, "extended")
        self.assertEqual(first, second)
        self.assertNotEqual(first, other)
        self.assertEqual(len(first), 20)
        counts = {}
        for opening in first:
            key = tuple(opening)
            counts[key] = counts.get(key, 0) + 1
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        self.assertEqual(len(counts), len(lab.BASELINE_OPENINGS))
        self.assertEqual(len(lab.BASELINE_OPENINGS), 14)
        self.assertEqual(len(lab.EXTENDED_OPENINGS), 18)
        self.assertEqual(len(lab.OPENING_SUITES["extended"]), 32)
        self.assertEqual(len(set(map(tuple, extended))), 32)
        self.assertEqual(len(extended), 50)
        self.assertLessEqual(
            max(extended.count(opening) for opening in lab.OPENING_SUITES["extended"])
            - min(extended.count(opening) for opening in lab.OPENING_SUITES["extended"]),
            1,
        )
        with self.assertRaises(ValueError):
            lab.scheduled_openings(1, 1, "missing")

    def test_book_prefix_extraction_deduplicates_and_keeps_complete_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            book = Path(directory) / "book.cpp"
            book.write_text(
                'add_line("A", "11-15 23-19 8-11 22-17", 100);\n'
                'add_line("B", "11-15 23-19 9-13 17-14", 90);\n'
                'add_line("C", "9-14 22-18", 90);\n',
                encoding="utf-8",
            )
            openings = lab.extract_book_openings(book)
            self.assertEqual(openings, [
                ["11-15", "23-19"],
                ["11-15", "23-19", "8-11", "22-17"],
                ["11-15", "23-19", "9-13", "17-14"],
                ["9-14", "22-18"],
            ])

    def test_book_suite_schedule_is_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            book = Path(directory) / "book.cpp"
            book.write_text(
                'add_line("A", "11-15 23-19 8-11 22-17", 100);\n'
                'add_line("B", "9-14 22-18 5-9 25-22", 90);\n',
                encoding="utf-8",
            )
            first = lab.scheduled_openings(5, 99, "book", book)
            second = lab.scheduled_openings(5, 99, "book", book)
            self.assertEqual(first, second)
            self.assertEqual(len(first), 5)
            self.assertEqual(len({tuple(x) for x in first}), 4)
            counts = [sum(tuple(x) == key for x in first)
                      for key in {tuple(x) for x in first}]
            self.assertLessEqual(max(counts) - min(counts), 1)

    def test_opening_suite_preflight_checks_every_distinct_prefix(self):
        referee = FakeEngine("A")
        count = lab.validate_opening_suite(
            referee,
            [["11-15", "23-19"], ["11-15", "23-19"], ["9-14", "22-18"]],
        )
        self.assertEqual(count, 2)

        rejecting_referee = FakeEngine("A", invalid_at=2)
        with self.assertRaisesRegex(
            lab.StrengthLabError, "Opening preflight found 2 invalid prefix"
        ) as caught:
            lab.validate_opening_suite(
                rejecting_referee,
                [["11-15", "22-18"], ["9-14", "24-19"]],
            )
        self.assertIn("opening=['11-15', '22-18']", str(caught.exception))
        self.assertIn("opening=['9-14', '24-19']", str(caught.exception))

    def test_fen_parser_ignores_quiet_counter_for_repetition_key(self):
        first = lab.parse_fen("B:W21,22,K23:B1,2,3:H12")
        second = lab.parse_fen("B:W21,22,K23:B1,2,3:H14")
        self.assertEqual(first.side, "B")
        self.assertEqual(first.quiet_plies, 12)
        self.assertEqual(first.repetition_key, second.repetition_key)

    def test_fen_parser_rejects_invalid_side(self):
        with self.assertRaises(lab.EngineProtocolError):
            lab.parse_fen("X:W21:B1")

    def test_side_alternates_after_each_ply(self):
        self.assertEqual([lab.expected_side(i) for i in range(4)], ["B", "W", "B", "W"])

    def test_move_notation_validation(self):
        self.assertTrue(lab.is_valid_pdn_move("11-15"))
        self.assertTrue(lab.is_valid_pdn_move("11x18x25"))
        self.assertFalse(lab.is_valid_pdn_move("11-"))
        self.assertFalse(lab.is_valid_pdn_move("33-40"))

    def test_score_to_elo(self):
        self.assertAlmostEqual(lab.score_to_elo(0.5), 0.0)
        self.assertGreater(lab.score_to_elo(0.6), 0.0)
        self.assertLess(lab.score_to_elo(0.4), 0.0)
        self.assertTrue(math.isinf(lab.score_to_elo(1.0)))

    def test_summary_uses_paired_opening_units(self):
        results = [
            lab.GameResult(1, 1, ["11-15"], "black", 1.0, "win", 90, "", "no-legal-move", []),
            lab.GameResult(1, 2, ["11-15"], "white", 0.5, "draw", 100, "", "rule40", []),
            lab.GameResult(2, 3, ["9-14"], "black", 0.0, "loss", 110, "", "no-legal-move", []),
            lab.GameResult(2, 4, ["9-14"], "white", 0.5, "draw", 100, "", "rule40", []),
        ]
        summary = lab.summarize(results)
        self.assertEqual((summary.wins, summary.draws, summary.losses), (1, 2, 1))
        self.assertEqual(summary.games, 4)
        self.assertEqual(summary.pairs, 2)
        self.assertEqual(summary.opening_groups, 2)
        self.assertAlmostEqual(summary.score, 0.5)
        self.assertAlmostEqual(summary.elo, 0.0)
        self.assertIsNotNone(summary.score_ci95)
        self.assertIsNotNone(summary.elo_ci95)

    def test_repeated_opening_matches_share_one_statistical_unit(self):
        results = [
            lab.GameResult(1, 1, ["11-15"], "black", 1.0, "win", 20, "", "x", []),
            lab.GameResult(1, 2, ["11-15"], "white", 0.5, "draw", 20, "", "x", []),
            lab.GameResult(2, 3, ["11-15"], "black", 0.5, "draw", 20, "", "x", []),
            lab.GameResult(2, 4, ["11-15"], "white", 0.0, "loss", 20, "", "x", []),
            lab.GameResult(3, 5, ["9-14"], "black", 1.0, "win", 20, "", "x", []),
            lab.GameResult(3, 6, ["9-14"], "white", 0.5, "draw", 20, "", "x", []),
            lab.GameResult(4, 7, ["9-14"], "black", 1.0, "win", 20, "", "x", []),
            lab.GameResult(4, 8, ["9-14"], "white", 0.5, "draw", 20, "", "x", []),
        ]
        summary = lab.summarize(results)
        self.assertEqual(summary.games, 8)
        self.assertEqual(summary.pairs, 4)
        self.assertEqual(summary.opening_groups, 2)
        # With only two independent opening groups, the small-sample
        # Student-t interval is deliberately much wider than a four-pair CI.
        self.assertEqual(summary.score_ci95, [0.0, 1.0])

    def test_extreme_score_summary_is_strict_json(self):
        results = [
            lab.GameResult(1, 1, ["11-15"], "black", 1.0, "win", 20, "", "no-legal-move", []),
            lab.GameResult(1, 2, ["11-15"], "white", 1.0, "win", 20, "", "no-legal-move", []),
            lab.GameResult(2, 3, ["9-14"], "black", 1.0, "win", 20, "", "no-legal-move", []),
            lab.GameResult(2, 4, ["9-14"], "white", 1.0, "win", 20, "", "no-legal-move", []),
        ]
        payload = lab.summarize(results).to_dict()
        self.assertIsNone(payload["elo"])
        self.assertEqual(payload["opening_groups"], 2)
        self.assertIn("unbounded", payload["elo_note"])
        self.assertLess(payload["score_ci95"][0], 1.0)
        self.assertAlmostEqual(payload["score_ci95"][1], 1.0)
        json.dumps(payload, allow_nan=False)

    def test_small_sample_interval_uses_student_t(self):
        self.assertAlmostEqual(lab._t_critical_95(1), 12.706, places=3)
        self.assertAlmostEqual(lab._t_critical_95(29), 2.045, places=3)
        self.assertAlmostEqual(lab._t_critical_95(30), 2.042, places=3)
        self.assertAlmostEqual(lab._t_critical_95(31), 1.96, places=2)

    def test_no_legal_move_result_is_from_candidate_perspective(self):
        a = FakeEngine("A", move="none")
        b = FakeEngine("B", move="none")
        a.last_search_info = [{
            "depth": 7, "seldepth": 9, "score_type": "cp", "score_value": 23,
            "pv": ["11-15"], "multipv": 1,
        }]
        a.last_search_stats = {"negamax_nodes": 123}
        traced = lab.play_game(
            a, b, [], True, 1, 1, 100, None, 200, capture_search_trace=True,
        )
        self.assertEqual(traced.result, 0.0)
        self.assertEqual(len(traced.search_trace), 1)
        position = traced.search_trace[0]
        self.assertEqual(position["ply"], 0)
        self.assertEqual(position["side_to_move"], "B")
        self.assertTrue(position["a_to_move"])
        self.assertEqual(position["bestmove"], "none")
        self.assertEqual(position["position_fen"], "B:W21,22,23:B1,2,3")
        self.assertEqual(position["iterations"][0]["score_value"], 23)
        self.assertEqual(position["search_stats"], {"negamax_nodes": 123})

        result = lab.play_game(a, b, [], True, 1, 1, 100, None, 200)
        self.assertIsNone(result.search_trace)
        self.assertEqual(result.result, 0.0)
        self.assertEqual(result.termination, "no-legal-move")

        result_white = lab.play_game(a, b, [], False, 1, 2, 100, None, 200)
        self.assertEqual(result_white.result, 1.0)

    def test_forty_move_draw_is_adjudicated_before_playing_an_extra_move(self):
        a = FakeEngine("A", move="11-15", quiet_plies=80)
        b = FakeEngine("B", move="11-15", quiet_plies=80)
        result = lab.play_game(a, b, [], True, 1, 1, 100, None, 200)
        self.assertEqual(result.result, 0.5)
        self.assertEqual(result.termination, "forty-move-rule")
        self.assertEqual(result.plies, 0)

    def test_threefold_repetition_is_adjudicated(self):
        a = FakeEngine("A", move="11-15", quiet_plies=4, repeat_position=True)
        b = FakeEngine("B", move="11-15", quiet_plies=4, repeat_position=True)
        opening = ["11-15", "22-18", "11-15", "22-18"]
        result = lab.play_game(a, b, opening, True, 1, 1, 100, None, 200)
        self.assertEqual(result.result, 0.5)
        self.assertEqual(result.termination, "threefold-repetition")
        self.assertEqual(result.plies, 4)

    def test_no_legal_move_takes_precedence_over_draw_claim(self):
        a = FakeEngine("A", move="none", quiet_plies=80)
        b = FakeEngine("B", move="none", quiet_plies=80)
        result = lab.play_game(a, b, [], True, 1, 1, 100, None, 200)
        self.assertEqual(result.result, 0.0)
        self.assertEqual(result.termination, "no-legal-move")

    def test_legacy_incumbent_does_not_need_custom_fen_command(self):
        class LegacyEngine:
            def new_game(self):
                pass

            def bestmove(self, moves, movetime_ms, nodes):
                return "none"

        # Engine A is the referee; B only needs the ordinary UCI move interface.
        result = lab.play_game(
            FakeEngine("A", move="11-15"), LegacyEngine(), [], False,
            1, 1, 100, None, 200,
        )
        self.assertEqual(result.result, 1.0)
        self.assertEqual(result.termination, "no-legal-move")

    def test_invalid_move_is_a_loss_for_the_mover(self):
        a = FakeEngine("A", move="11-15", wrong_side_after=1)
        b = FakeEngine("B", move="11-15")
        result = lab.play_game(a, b, [], True, 1, 1, 100, None, 200)
        self.assertEqual(result.result, 0.0)
        self.assertTrue(result.termination.startswith("illegal-move:A:"))

    def test_engine_provenance_records_revision_cleanliness_and_binary_hash(self):
        if shutil.which("git") is None:
            self.skipTest("git is required for provenance integration test")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "aegis-checkers"
            binary.write_bytes(b"synthetic engine executable")

            subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
            subprocess.run(
                ["git", "config", "user.name", "Strength Lab Tests"],
                cwd=root, check=True, capture_output=True,
            )
            subprocess.run(
                ["git", "config", "user.email", "strength-lab@example.invalid"],
                cwd=root, check=True, capture_output=True,
            )
            subprocess.run(["git", "add", "aegis-checkers"], cwd=root, check=True)
            subprocess.run(
                ["git", "commit", "-m", "baseline fixture"],
                cwd=root, check=True, capture_output=True,
            )

            clean = lab.engine_provenance(["./aegis-checkers"], directory)
            self.assertRegex(clean["git_commit"], r"^[0-9a-f]{40}$")
            self.assertFalse(clean["git_dirty"])
            self.assertTrue(clean["git_describe"].startswith(clean["git_commit"][:7]))
            self.assertEqual(clean["executable_path"], str(binary.resolve()))
            self.assertEqual(
                clean["executable_sha256"],
                hashlib.sha256(binary.read_bytes()).hexdigest(),
            )

            (root / "untracked-result.txt").write_text("uncommitted", encoding="utf-8")
            dirty = lab.engine_provenance(["./aegis-checkers"], directory)
            self.assertTrue(dirty["git_dirty"])

    def test_engine_provenance_handles_non_repository_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "engine"
            executable.write_bytes(b"engine")
            provenance = lab.engine_provenance(["./engine"], directory)
            self.assertIsNone(provenance["git_commit"])
            self.assertIsNone(provenance["git_dirty"])
            self.assertEqual(
                provenance["executable_sha256"],
                hashlib.sha256(executable.read_bytes()).hexdigest(),
            )

    def test_require_clean_refuses_dirty_engine_checkouts(self):
        if shutil.which("git") is None:
            self.skipTest("git is required for provenance integration test")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tracked.txt").write_text("baseline", encoding="utf-8")
            subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
            subprocess.run(
                ["git", "config", "user.name", "Strength Lab Tests"],
                cwd=root, check=True, capture_output=True,
            )
            subprocess.run(
                ["git", "config", "user.email", "strength-lab@example.invalid"],
                cwd=root, check=True, capture_output=True,
            )
            subprocess.run(["git", "add", "tracked.txt"], cwd=root, check=True)
            subprocess.run(
                ["git", "commit", "-m", "baseline fixture"],
                cwd=root, check=True, capture_output=True,
            )
            (root / "untracked.txt").write_text("dirty", encoding="utf-8")

            args = lab.build_parser().parse_args([
                "./missing-engine", "./missing-engine",
                "--cwd-a", directory, "--cwd-b", directory, "--require-clean",
            ])
            with self.assertRaisesRegex(
                lab.StrengthLabError, "checkout has uncommitted or untracked changes"
            ):
                lab.run(args)

    def test_engine_process_handshake_fen_and_bestmove(self):
        with tempfile.TemporaryDirectory() as directory:
            stub = Path(directory) / "fake_engine.py"
            stub.write_text(textwrap.dedent(
                """
                import os
                import sys
                for raw in sys.stdin:
                    command = raw.strip()
                    if command == "uci":
                        print("id name FakeCheckers " + os.getcwd(), flush=True)
                        print("id author Aegis Test Suite", flush=True)
                        print("info string NNUE loaded: networks/test.nnue", flush=True)
                        print("uciok", flush=True)
                    elif command == "isready":
                        print("readyok", flush=True)
                    elif command == "fen":
                        print("fen B:W21,22,23:B1,2,3", flush=True)
                    elif command == "validate":
                        print("validation 0 0", flush=True)
                    elif command == "legalmoves":
                        print("legalmoves 11-15", flush=True)
                    elif command.startswith("go "):
                        print(
                            "info depth 8 seldepth 10 score cp 42 nodes 1234 nps 5678 time 9 pv 11-15 22-18",
                            flush=True,
                        )
                        print(
                            "info string searchstats "
                            + " ".join(f"{key}={index + 1}" for index, key in enumerate(["negamax_nodes","qsearch_nodes","tt_probes","tt_hits","tt_cutoffs","q_tt_probes","q_tt_hits","q_tt_cutoffs","move_nodes","generated_moves","searched_moves","beta_cutoffs","first_move_cutoffs","cutoff_index_sum","cutoffs_2_3","cutoffs_4_7","cutoffs_8_plus","quiet_beta_cutoffs","tactical_beta_cutoffs","tt_move_first","tt_move_searched","tt_move_cutoffs","lmr_attempts","lmr_researches","lmr_deeper_researches","lmr_shallower_researches","lmp_prunes","futility_prunes","lmr_history_prunes","lmr_futility_prunes","qsearch_move_nodes","qsearch_generated_moves","qsearch_searched_moves","qsearch_beta_cutoffs"])),
                            flush=True,
                        )
                        print("bestmove 11-15", flush=True)
                    elif command == "quit":
                        break
                """
            ), encoding="utf-8")
            engine = lab.EngineProcess([sys.executable, str(stub)], [], 2.0, "fake", cwd=directory)
            try:
                self.assertIn(str(Path(directory).resolve()), engine.engine_name)
                self.assertEqual(engine.engine_author, "Aegis Test Suite")
                self.assertIn("NNUE loaded: networks/test.nnue", engine.startup_info)
                state = engine.position_fen([])
                self.assertEqual(state.side, "B")
                self.assertEqual(engine.validate_position([]), (0, 0))
                self.assertEqual(engine.legal_moves(), ["11-15"])
                self.assertEqual(engine.bestmove([], 10, None), "11-15")
                self.assertEqual(engine.last_search_info, [{
                    "depth": 8, "seldepth": 10, "score_type": "cp", "score_value": 42,
                    "nodes": 1234, "nps": 5678, "time_ms": 9,
                    "pv": ["11-15", "22-18"], "multipv": 1,
                }])
                self.assertEqual(engine.last_search_stats["negamax_nodes"], 1)
                self.assertEqual(engine.search_telemetry["searches"], 1)
                self.assertEqual(engine.search_telemetry["negamax_nodes"], 1)
                self.assertEqual(engine.search_telemetry["qsearch_nodes"], 2)
                self.assertEqual(engine.search_telemetry["qsearch_beta_cutoffs"], len(SEARCH_TEST_KEYS))
            finally:
                engine.close()
                engine.close()  # Shutdown must be idempotent.
            self.assertTrue(engine.proc.stdin.closed)
            self.assertTrue(engine.proc.stdout.closed)


if __name__ == "__main__":
    unittest.main()
