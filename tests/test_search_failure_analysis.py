import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyse_search_failures as analysis


class SearchFailureAnalysisTests(unittest.TestCase):
    def test_scores_are_normalized_to_engine_a_perspective(self):
        position_a = {
            "a_to_move": True,
            "iterations": [{"multipv": 1, "depth": 8, "score_type": "cp", "score_value": 120}],
        }
        position_b = {
            "a_to_move": False,
            "iterations": [{"multipv": 1, "depth": 9, "score_type": "cp", "score_value": -240}],
        }
        self.assertEqual(analysis.final_score_a_cp(position_a), 120)
        self.assertEqual(analysis.final_score_a_cp(position_b), 240)

    def test_collects_and_ranks_adjacent_position_swings(self):
        game = {
            "pair": 4,
            "game": 7,
            "result": 0.0,
            "outcome": "loss",
            "a_color": "black",
            "search_trace": [
                {
                    "ply": 2, "engine": "A", "a_to_move": True,
                    "bestmove": "11-15", "position_fen": "B:W21:B1",
                    "moves_before": ["11-15", "23-19"],
                    "iterations": [{"depth": 8, "multipv": 1, "score_type": "cp", "score_value": 100}],
                },
                {
                    "ply": 3, "engine": "B", "a_to_move": False,
                    "bestmove": "22-18", "position_fen": "W:W21:B1",
                    "moves_before": ["11-15", "23-19", "11-15"],
                    "iterations": [{"depth": 9, "multipv": 1, "score_type": "cp", "score_value": -350}],
                },
                {
                    "ply": 4, "engine": "A", "a_to_move": True,
                    "bestmove": "8-11", "position_fen": "B:W21:B1",
                    "moves_before": ["11-15", "23-19", "11-15", "22-18"],
                    "iterations": [{"depth": 8, "multipv": 1, "score_type": "cp", "score_value": -20}],
                },
            ],
        }
        swings = analysis.collect_eval_swings([game])
        self.assertEqual(len(swings), 2)
        self.assertEqual(swings[0]["delta_a_cp"], -370)
        self.assertEqual(swings[0]["move"], "22-18")
        self.assertEqual(swings[0]["mover"], "B")
        self.assertEqual(swings[1]["delta_a_cp"], 250)
        self.assertEqual(swings[1]["move"], "11-15")

    def test_losses_only_filters_game_results(self):
        games = [
            {
                "result": 0.0,
                "search_trace": [
                    {"ply": 0, "engine": "A", "a_to_move": True, "bestmove": "11-15",
                     "iterations": [{"depth": 1, "score_type": "cp", "score_value": 0}]},
                    {"ply": 1, "engine": "B", "a_to_move": False, "bestmove": "22-18",
                     "iterations": [{"depth": 1, "score_type": "cp", "score_value": 100}]},
                ],
            },
            {
                "result": 1.0,
                "search_trace": [
                    {"ply": 0, "engine": "A", "a_to_move": True, "bestmove": "11-15",
                     "iterations": [{"depth": 1, "score_type": "cp", "score_value": 0}]},
                    {"ply": 1, "engine": "B", "a_to_move": False, "bestmove": "22-18",
                     "iterations": [{"depth": 1, "score_type": "cp", "score_value": 500}]},
                ],
            },
        ]
        self.assertEqual(len(analysis.collect_eval_swings(games, losses_only=True)), 1)

    def test_ignores_mate_scores_and_missing_trace(self):
        games = [{
            "result": 0.0,
            "search_trace": [
                {"a_to_move": True, "iterations": [{"depth": 8, "score_type": "mate", "score_value": 3}]},
                {"a_to_move": False, "iterations": [{"depth": 8, "score_type": "cp", "score_value": 100}]},
            ],
        }, {"result": 0.5, "search_trace": None}]
        self.assertEqual(analysis.collect_eval_swings(games), [])

    def test_load_jsonl_reads_metadata_and_games(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text(
                json.dumps({"type": "metadata", "label_a": "standard"}) + "\n"
                + json.dumps({"type": "game", "result": 0.5, "search_trace": []}) + "\n",
                encoding="utf-8",
            )
            metadata, games = analysis.load_jsonl(path)
        self.assertEqual(metadata["label_a"], "standard")
        self.assertEqual(len(games), 1)

    def test_report_explains_score_perspective_and_limitations(self):
        report = analysis.render_report(
            {"label_a": "Standard", "label_b": "Aggressive"},
            [{"result": 0.5, "outcome": "draw", "search_trace": []}],
            [],
        )
        self.assertIn("normalized to Engine A's perspective", report)
        self.assertIn("not proof of a blunder", report)
        self.assertIn("Standard", report)


if __name__ == "__main__":
    unittest.main()
