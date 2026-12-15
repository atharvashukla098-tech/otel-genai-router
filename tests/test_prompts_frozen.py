import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import graders  # noqa: E402

FROZEN_SHA256 = "7af608736268e55bb2ef3578e14907550da37dbef36365448f4e05c90516b81a"
ALLOWED_KEYS = {"id", "task_type", "grader", "prompt", "labels", "schema"}


def rows():
    return graders.load_prompts()


def test_counts_and_unique_ids():
    data = rows()
    assert len(data) == 27
    assert len({r["id"] for r in data}) == 27
    assert Counter(r["task_type"] for r in data) == {
        "classification": 9,
        "extraction": 9,
        "reasoning": 9,
    }
    for prefix, task in (("cls", "classification"), ("ext", "extraction"), ("rsn", "reasoning")):
        assert {r["id"] for r in data if r["task_type"] == task} == {
            f"{prefix}-{n:02d}" for n in range(1, 10)
        }


def test_every_grader_registered_and_no_answer_key_in_file():
    for r in rows():
        assert r["grader"] in graders.GRADERS
        assert set(r) <= ALLOWED_KEYS
        assert r["prompt"].strip()
        if r["task_type"] == "classification":
            assert len(r["labels"]) >= 2
        if r["task_type"] == "extraction":
            assert r["schema"]["type"] == "object"


def test_prompts_are_short_enough_for_no_length_override():
    assert max(len(r["prompt"]) for r in rows()) < 6000


def test_prompts_file_is_frozen():
    assert graders.prompts_sha256() == FROZEN_SHA256
