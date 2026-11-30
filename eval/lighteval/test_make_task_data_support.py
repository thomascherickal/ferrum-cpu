"""Shared helpers and base classes for test_make_task_data*.py (split for the 100-line limit)."""
"""make_task_data.py: heldout/cloze data from a test split. Pure stdlib."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


HERE = os.path.dirname(os.path.abspath(__file__))


sys.path.insert(0, HERE)
import make_task_data as mtd  # noqa: E402


SEP = "<|endoftext|>"


def story(i, n=5):
    return " ".join(f"Story {i} sentence {j} is here." for j in range(n))


def run(docs, sep=SEP):
    tmp = Path(tempfile.mkdtemp())
    src = tmp / "test.txt"
    src.write_text(sep.join(docs), encoding="utf-8")
    mtd.main(str(src), str(tmp / "out"))
    rd = lambda p: [json.loads(l) for l in (tmp / "out" / p / "test.jsonl").read_text(encoding="utf-8").splitlines()]  # noqa: E731
    return rd("heldout"), rd("cloze"), tmp


class SentencesTestBase(unittest.TestCase):
    pass


class MainTestBase(unittest.TestCase):
    pass
