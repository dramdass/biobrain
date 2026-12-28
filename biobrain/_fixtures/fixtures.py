"""Fixtures for probes — cached observations, synthetic frames, game metadata.

Probes that need real game frames should call `load_transcript(game)`,
which returns a recorded transcript if available or raises FileNotFoundError.
Probes catch and convert to SKIP via:

    try:
        frames = load_transcript("vc33")
    except FileNotFoundError:
        return ProbeResult.skipped(...)

Probes that use synthetic data (most of them) construct frames inline.
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
TRANSCRIPTS_DIR = ROOT / "arena" / "fixtures" / "transcripts"
GAMES_DIR = ROOT / "environment_files"

_GAME_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_TYPE_TAG = "__biobrain_type__"

# 25 public games (per ARC-AGI-3 spec). The probe framework's
# game-set discipline references this list.
PUBLIC_GAMES: tuple[str, ...] = (
    "ar25", "bp35", "cd82", "cn04", "dc22", "ft09", "g50t", "ka59",
    "lf52", "lp85", "ls20", "m0r0", "r11l", "re86", "s5i5", "sb26",
    "sc25", "sk48", "sp80", "su15", "tn36", "tr87", "tu93", "vc33",
    "wa30",
)


def _validate_game_name(game: str) -> str:
    """Ensure `game` is a safe identifier with no path traversal."""
    if not isinstance(game, str) or not _GAME_NAME_RE.match(game):
        raise ValueError(
            f"Invalid game identifier {game!r}; must match {_GAME_NAME_RE.pattern}"
        )
    return game


def _validate_attempt(attempt: int) -> int:
    """Ensure `attempt` is a non-negative integer."""
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise ValueError(f"Invalid attempt number: {attempt!r}")
    return attempt


def _assert_contained(path: pathlib.Path, base_dir: pathlib.Path) -> pathlib.Path:
    """Assert `path` resolves strictly inside `base_dir`."""
    resolved_base = base_dir.resolve()
    resolved_path = path.resolve()
    if not resolved_path.is_relative_to(resolved_base) or resolved_path == resolved_base:
        raise ValueError(f"Path {resolved_path} escapes {resolved_base}")
    return resolved_path


# ---------------------------------------------------------------------------
# Synthetic frame builders
# ---------------------------------------------------------------------------

def empty_frame(bg_color: int = 0) -> np.ndarray:
    """A 64×64 grid filled with `bg_color`."""
    return np.full((64, 64), bg_color, dtype=np.uint8)


def place_rect(
    frame: np.ndarray,
    *,
    color: int,
    top: int,
    left: int,
    height: int,
    width: int,
) -> np.ndarray:
    """Paint a solid rectangle of `color` at (top, left) with given dims."""
    frame = frame.copy()
    frame[top:top + height, left:left + width] = color
    return frame


def two_entities_frame(
    *,
    bg: int = 0,
    agent_color: int = 1,
    target_color: int = 2,
    agent_pos: tuple[int, int] = (10, 10),
    target_pos: tuple[int, int] = (20, 20),
    entity_size: int = 3,
) -> np.ndarray:
    """A frame with one agent rect and one target rect.

    Useful for perception sanity checks (entity count = 2; colors
    distinct; positions known).
    """
    frame = empty_frame(bg)
    frame = place_rect(frame, color=agent_color, top=agent_pos[0],
                       left=agent_pos[1], height=entity_size, width=entity_size)
    frame = place_rect(frame, color=target_color, top=target_pos[0],
                       left=target_pos[1], height=entity_size, width=entity_size)
    return frame


# ---------------------------------------------------------------------------
# Safe JSON + numpy (.npz) transcript serialization (no pickle)
# ---------------------------------------------------------------------------

def _encode_value(value: Any, arrays: dict[str, np.ndarray]) -> Any:
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            raise ValueError("Object-dtype numpy arrays are not permitted in transcripts")
        key = f"arr_{len(arrays)}"
        arrays[key] = value
        return {_TYPE_TAG: "ndarray", "key": key}
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, tuple):
        return {_TYPE_TAG: "tuple", "items": [_encode_value(v, arrays) for v in value]}
    if isinstance(value, list):
        return [_encode_value(v, arrays) for v in value]
    if isinstance(value, dict):
        return {str(k): _encode_value(v, arrays) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Unsupported value type in transcript: {type(value).__name__}")


def _decode_value(value: Any, npz_data: Any) -> Any:
    if isinstance(value, list):
        return [_decode_value(v, npz_data) for v in value]
    if isinstance(value, dict):
        tag = value.get(_TYPE_TAG)
        if tag == "ndarray":
            return np.array(npz_data[value["key"]], copy=True)
        if tag == "tuple":
            return tuple(_decode_value(v, npz_data) for v in value["items"])
        return {k: _decode_value(v, npz_data) for k, v in value.items()}
    return value


# ---------------------------------------------------------------------------
# Cached transcripts (real game observations)
# ---------------------------------------------------------------------------

def transcript_path(game: str, attempt: int = 1) -> pathlib.Path:
    safe_game = _validate_game_name(game)
    safe_attempt = _validate_attempt(attempt)
    candidate = TRANSCRIPTS_DIR / safe_game / f"attempt-{safe_attempt:03d}.npz"
    return _assert_contained(candidate, TRANSCRIPTS_DIR)


def has_transcript(game: str, attempt: int = 1) -> bool:
    return transcript_path(game, attempt).exists()


def load_transcript(game: str, attempt: int = 1) -> list[dict[str, Any]]:
    """Load a recorded transcript safely without pickle.

    Returns a list of dicts: [{frame, action, score, level, ...}].
    Raises FileNotFoundError if the transcript hasn't been recorded.
    Probes typically catch and convert to SKIP.
    """
    p = transcript_path(game, attempt)
    if not p.exists():
        raise FileNotFoundError(f"no transcript at {p}")
    with np.load(p, allow_pickle=False) as data:
        if "__meta__" not in data.files:
            raise ValueError(f"Malformed transcript archive at {p}: missing '__meta__'")
        raw_meta = bytes(data["__meta__"].tobytes()).decode("utf-8")
        encoded = json.loads(raw_meta)
        decoded = _decode_value(encoded, data)
    if not isinstance(decoded, list):
        raise ValueError(f"Malformed transcript at {p}: expected list of frame dicts")
    return decoded


def save_transcript(game: str, attempt: int, frames: list[dict[str, Any]]) -> pathlib.Path:
    """Persist a transcript safely using JSON metadata + numpy .npz arrays."""
    p = transcript_path(game, attempt)
    arrays: dict[str, np.ndarray] = {}
    encoded = _encode_value(frames, arrays)
    meta_bytes = json.dumps(encoded, separators=(",", ":")).encode("utf-8")
    arrays["__meta__"] = np.frombuffer(meta_bytes, dtype=np.uint8)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        np.savez_compressed(f, **arrays)
    return p


# ---------------------------------------------------------------------------
# Game metadata
# ---------------------------------------------------------------------------

def game_dir(game: str) -> pathlib.Path:
    """Path to environment_files/<game>/, where the game's Python lives."""
    safe_game = _validate_game_name(game)
    return _assert_contained(GAMES_DIR / safe_game, GAMES_DIR)


def game_exists(game: str) -> bool:
    return game_dir(game).is_dir()
