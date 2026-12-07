"""The recorded participant protocol (Stage 0 split) and the freeze guard for the final-test participants.

``experiments/stage0_split.json`` is byte-identical to the file approved in Stage 0 (seed 42, hash f3768fa6...).
Final-test participants (S9, S14, S16) may be read ONLY after ``FREEZE.json`` of an experiment exists and matches
this protocol's hash. Nothing in the development experiment (extraction, comparison) ever touches them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import config

SPLIT_PATH = config.ROOT / "experiments" / "stage0_split.json"


class FreezeError(RuntimeError):
    """A step that would read final-test participants was attempted without a valid freeze."""


def _core(p: dict) -> dict:
    return {k: p[k] for k in ("candidates", "seed", "n_test", "test_subjects", "development_subjects")}


def protocol_hash(p: dict) -> str:
    return hashlib.sha256(json.dumps(_core(p), sort_keys=True).encode()).hexdigest()


def load_protocol(path: Path | str = SPLIT_PATH, required: bool = False) -> dict | None:
    """Load and verify the recorded split; ``None`` if the file does not exist (and it is not ``required``)."""
    path = Path(path)
    if not path.exists():
        if required:
            raise FreezeError(f"Protocol file {path} is missing.")
        return None
    p = json.loads(path.read_text(encoding="utf-8"))
    if protocol_hash(p) != p["sha256"]:
        raise FreezeError("stage0_split.json was modified (hash mismatch); refusing to continue.")
    if set(p["test_subjects"]) & set(p["development_subjects"]) or len(p["development_subjects"]) != 12 or len(p["test_subjects"]) != 3:
        raise FreezeError("stage0_split.json is inconsistent (expected 12 development and 3 test participants, disjoint).")
    from src.evaluation.splits import select_test_subjects
    if select_test_subjects(p["candidates"], p["n_test"], p["seed"]) != p["test_subjects"]:
        raise FreezeError("The recorded test participants are not reproducible from the recorded seed.")
    return p


def development_subjects(path: Path | str = SPLIT_PATH) -> list[str]:
    return list(load_protocol(path, required=True)["development_subjects"])


def test_subjects(path: Path | str = SPLIT_PATH) -> list[str]:
    return list(load_protocol(path, required=True)["test_subjects"])


def load_freeze(freeze_file: Path | str | None, split_path: Path | str = SPLIT_PATH) -> dict:
    if not freeze_file or not Path(freeze_file).exists():
        raise FreezeError("No FREEZE.json: the development experiment is not frozen, so the final-test participants (S9, S14, S16) must not be read.")
    fz = json.loads(Path(freeze_file).read_text(encoding="utf-8-sig"))
    p = load_protocol(split_path, required=True)
    if fz.get("protocol_sha256") != p["sha256"]:
        raise FreezeError("FREEZE.json belongs to a different participant protocol (hash mismatch).")
    for k in ("arm", "model", "frozen_at", "dev_results_sha256"):
        if k not in fz:
            raise FreezeError(f"FREEZE.json is missing '{k}'.")
    return fz


def guard_test_access(subjects: Iterable[str], freeze_file: Path | str | None, context: str,
                      split_path: Path | str = SPLIT_PATH) -> None:
    """Raise ``FreezeError`` if ``subjects`` include a final-test participant and no valid freeze exists."""
    p = load_protocol(split_path)
    if p is None:
        return
    touched = sorted(set(subjects) & set(p["test_subjects"]))
    if touched:
        load_freeze(freeze_file, split_path)            # raises when absent or invalid
