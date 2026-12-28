"""Regression tests for biobrain hardening (fixtures, perception, search_graph, env, bench)."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

import biobrain
from biobrain._fixtures import fixtures
from biobrain.adapters.arc import env as arc_env
from biobrain.env import arena_env
from biobrain.perception.perceive import perceive
from biobrain.planner.search_graph import SearchGraph

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestFixturesHardening:
    def test_no_pickle_used_and_no_import_time_mkdir(self):
        src = pathlib.Path(fixtures.__file__).read_text(encoding="utf-8")
        assert "import pickle" not in src
        assert "pickle.load" not in src
        assert "pickle.dump" not in src

        # Fresh subprocess import must not create arena/fixtures/transcripts on disk
        transcripts_dir = REPO_ROOT / "arena" / "fixtures" / "transcripts"
        existed_before = transcripts_dir.exists()
        proc = subprocess.run(
            [sys.executable, "-c", "import biobrain._fixtures.fixtures"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.returncode == 0
        if not existed_before:
            assert not transcripts_dir.exists()

    def test_save_and_load_transcript_roundtrip_without_pickle(self, tmp_path, monkeypatch):
        monkeypatch.setattr(fixtures, "TRANSCRIPTS_DIR", tmp_path / "transcripts")

        frame_a = fixtures.two_entities_frame(agent_pos=(4, 5), target_pos=(12, 13))
        frame_b = fixtures.place_rect(frame_a, color=7, top=30, left=30, height=2, width=2)
        records = [
            {
                "frame": frame_a,
                "action": ("key", 1),
                "score": np.int64(0),
                "level": 0,
                "terminal": None,
            },
            {
                "frame": frame_b,
                "action": ("click", 30, 30),
                "score": np.float64(1.5),
                "level": 1,
                "tags": ["a", "b"],
            },
        ]

        saved_path = fixtures.save_transcript("vc33", 1, records)
        assert saved_path.suffix == ".npz"
        assert saved_path.exists()
        assert fixtures.has_transcript("vc33", 1)

        loaded = fixtures.load_transcript("vc33", 1)
        assert len(loaded) == 2
        np.testing.assert_array_equal(loaded[0]["frame"], frame_a)
        np.testing.assert_array_equal(loaded[1]["frame"], frame_b)
        assert loaded[0]["frame"].dtype == np.uint8
        assert loaded[0]["action"] == ("key", 1)
        assert loaded[1]["action"] == ("click", 30, 30)
        assert loaded[0]["score"] == 0
        assert loaded[1]["score"] == pytest.approx(1.5)
        assert loaded[1]["tags"] == ["a", "b"]

    @pytest.mark.parametrize(
        "bad_game",
        ["", "../escape", "../../etc/passwd", "vc33/sub", "vc33\\sub", "vc33.pkl", "bad name", "-rf .."],
    )
    def test_invalid_game_names_rejected(self, bad_game):
        with pytest.raises(ValueError, match="Invalid game identifier"):
            fixtures.transcript_path(bad_game)
        with pytest.raises(ValueError, match="Invalid game identifier"):
            fixtures.game_dir(bad_game)

    def test_object_dtype_array_rejected(self, tmp_path, monkeypatch):
        monkeypatch.setattr(fixtures, "TRANSCRIPTS_DIR", tmp_path / "transcripts")
        obj_arr = np.array([{"x": 1}], dtype=object)
        with pytest.raises(ValueError, match="Object-dtype"):
            fixtures.save_transcript("vc33", 1, [{"frame": obj_arr}])


class TestPerceiveDeterminism:
    def test_grid_hash_uses_blake2b_and_is_cross_process_deterministic(self):
        grid = fixtures.two_entities_frame(agent_pos=(10, 10), target_pos=(20, 20))
        expected = int.from_bytes(
            hashlib.blake2b(grid.tobytes(), digest_size=8).digest(),
            "little",
        )
        state = perceive(grid, None)
        assert state.grid_hash == expected

        script = (
            "from biobrain._fixtures.fixtures import two_entities_frame; "
            "from biobrain.perception.perceive import perceive; "
            "g = two_entities_frame(agent_pos=(10, 10), target_pos=(20, 20)); "
            "print(perceive(g, None).grid_hash)"
        )
        h1 = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONHASHSEED": "1"},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        h2 = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONHASHSEED": "999999"},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert h1 == h2 == str(expected)


class TestSearchGraphEviction:
    def test_evict_lru_prunes_dangling_incoming_edges_where_child_is_oldest(self):
        g = SearchGraph(max_nodes=3)
        # Insert node 1 first so it becomes LRU oldest
        g.add_edge(1, ("a",), 2, attempt_id=0)
        # Add edge 2 -> 1 (incoming edge whose child is oldest_hash == 1)
        g.add_edge(2, ("back",), 1, attempt_id=0)
        # Touch 2 and add 3, so LRU order is [1, 2, 3]
        g.add_edge(2, ("b",), 3, attempt_id=0)
        # Now add edge 3 -> 4; cap is 3 so node 1 is evicted
        g.add_edge(3, ("c",), 4, attempt_id=0)

        assert len(g) == 3
        assert not g.has_node(1)
        # Dangling edge (2, ("back",)) -> 1 MUST be pruned!
        assert g.child(2, ("back",)) is None
        assert 1 not in g._edges.values()
        # Reachable count from 2 must NOT count evicted node 1
        assert g.reachable_count(2, depth=1) == 1  # only node 3

    def test_add_edge_with_two_new_nodes_enforces_max_nodes_cap(self):
        g = SearchGraph(max_nodes=2)
        g.add_edge(1, ("a",), 2, attempt_id=0)
        assert len(g) == 2

        # Adding 2 brand-new nodes (3, 4) briefly creates 4 nodes; while loop must bring back to <= 2
        g.add_edge(3, ("b",), 4, attempt_id=1)
        assert len(g) == 2
        assert not g.has_node(1)
        assert not g.has_node(2)
        assert g.has_node(3)
        assert g.has_node(4)
        assert g.child(1, ("a",)) is None
        assert g.child(3, ("b",)) == 4


class TestEnvAndBenchIntegrity:
    def test_arena_env_delegates_to_arc_adapter(self):
        assert arena_env.ArenaEnv is arc_env.ArenaEnv
        assert arena_env.action_to_game_action is arc_env.action_to_game_action
        assert arena_env.make_arcade is arc_env.make_arcade
        src = pathlib.Path(arena_env.__file__).read_text(encoding="utf-8")
        assert "scripts._runtime" not in src

    def test_version_aligned(self):
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        assert f'version = "{biobrain.__version__}"' in pyproject
        assert biobrain.__version__ == "0.2.0"
        assert "numba" not in pyproject

    def test_all_bench_scripts_import_cleanly(self):
        bench_scripts = sorted((REPO_ROOT / "bench").glob("*.py"))
        assert len(bench_scripts) >= 10
        for script_path in bench_scripts:
            spec = importlib.util.spec_from_file_location(
                f"_bench_check_{script_path.stem}",
                script_path,
            )
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
