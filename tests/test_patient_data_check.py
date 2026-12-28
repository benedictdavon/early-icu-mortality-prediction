"""The publishing guard, on invented rows. Identifiers are assembled so this file passes its own check."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import check_patient_data as guard  # noqa: E402

FAKE_ID = "1" + "7352946"
ROW = f"{FAKE_ID},{'2' + '8461937'},2154-03-07 04:11:00"
RECODED = "subject_id,hadm_id,stay_id,intime\n48213,77120,9931,2031-04-02 11:07:00\n"


def _notebook(**cell) -> str:
    base = {"cell_type": "code", "metadata": {}, "source": ["df.head()"], "outputs": []}
    return json.dumps({"cells": [{**base, **cell}], "metadata": {}, "nbformat": 4, "nbformat_minor": 5})


OUTPUTS = _notebook(outputs=[{"output_type": "execute_result", "data": {"text/plain": ["a table"]}}])
BLOCKED = {
    "notebooks/analysis.ipynb": OUTPUTS,
    "notebooks/a.ipynb.txt": OUTPUTS,
    "notebooks/a.IPYNB": OUTPUTS,
    "notebooks/markdown.ipynb": _notebook(cell_type="markdown", source=[ROW]),
    "notebooks/attachment.ipynb": _notebook(cell_type="markdown", attachments={"i.png": {}}),
    "docs/notes.md": RECODED,
    "report/rows.json": json.dumps({"stay": FAKE_ID}),
    "run.txt": ROW,
    "src/x.py": f"# {ROW}\n",
    "rows.tsv": "a\tb\n",
    "export.html": "<table></table>",
    "table.xlsx": "x",
    "local.db": "x",
    "cohort.csv": "a,b\n",
    "data/x.txt": "x",
    "tests/fixtures/real.csv": "a,b\n",
    "tests/test_x.py": f"ID = {FAKE_ID}\n",
    "figures/patient_light.png": "x",
    "docs/embedded.md": base64.b64encode(b"made up " * 40).decode(),
}


@pytest.mark.parametrize("path", BLOCKED)
def test_leaks_are_caught(path):
    assert guard.check_file(path, BLOCKED[path].encode())


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le", "utf-16-be"])
def test_utf16_is_decoded_not_skipped(encoding):
    assert (1, "timestamp") in guard.check_file("notes.txt", RECODED.splitlines()[1].encode(encoding))


def test_rows_with_recoded_ids_and_no_times_are_caught():
    text = "| subject_id | stay_id | age |\n|---|---|---|\n| 412 | 9931 | 64 |\n"
    assert (3, "row under a patient-ID header") in guard.check_text(text)


@pytest.mark.parametrize("path, text", [
    ("src/a.py", "SEED = 20261129\nkeys = ['subject_id', 'hadm_id', 'stay_id']\n"),
    ("docs/a.md", "Run on 2026-11-29. 16,651 stays; `subject_id`, `hadm_id` and `stay_id` are identifiers.\n"),
    ("notebooks/clean.ipynb", _notebook()),
    ("tests/test_a.py", 'frame["intime"] = "2150-01-01 00:00:00"\n'),
    ("docs/feature_dictionary.csv", "feature_name,notes\n"),
    ("figures/roc_pr_light.png", "\0"),
])
def test_ordinary_files_pass(path, text):
    assert guard.check_file(path, text.encode()) == []


def _run(cwd, *args, ok=True):
    done = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
                          cwd=cwd, capture_output=True, text=True)
    assert not ok or done.returncode == 0, done.stderr
    return done


@pytest.fixture
def clone(tmp_path):
    """A repository with the hook installed and one clean commit already pushed."""
    work = tmp_path / "work"
    work.mkdir()
    _run(tmp_path, "init", "-q", "--bare", "remote.git")
    _run(work, "init", "-q", "-b", "main")
    _run(work, "remote", "add", "origin", "../remote.git")
    (work / "tools").mkdir()
    shutil.copy(ROOT / "tools/check_patient_data.py", work / "tools")
    hook = work / ".git/hooks/pre-push"
    hook.parent.mkdir(exist_ok=True)
    hook.write_bytes((ROOT / "tools/git-hooks/pre-push").read_bytes().replace(b"\r\n", b"\n"))
    hook.chmod(0o755)
    _run(work, "add", "-A")
    _run(work, "commit", "-qm", "base")
    _run(work, "push", "-q", "origin", "main")
    return work


def _commit(work, path, text, message="change"):
    target = work / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    _run(work, "add", "-A", "-f")
    _run(work, "commit", "-qm", message)


def test_hook_lets_clean_work_through(clone):
    _commit(clone, "docs/a.md", "clean\n")
    _run(clone, "push", "-q", "origin", "main")


def test_hook_blocks_a_leak_even_if_a_later_commit_removes_it_and_hides_the_value(clone):
    _commit(clone, "docs/a.md", ROW)
    (clone / "docs/a.md").unlink()
    _run(clone, "add", "-A")
    _run(clone, "commit", "-qm", "remove")
    done = _run(clone, "push", "origin", "main", ok=False)
    assert done.returncode != 0 and "docs/a.md" in done.stderr
    assert FAKE_ID not in done.stderr + done.stdout


def test_hook_reads_commit_and_tag_messages(clone):
    _run(clone, "tag", "-a", "v1", "-m", ROW)
    assert _run(clone, "push", "origin", "v1", ok=False).returncode != 0
    _commit(clone, "docs/a.md", "clean\n", message=f"row {ROW}")
    assert _run(clone, "push", "origin", "main", ok=False).returncode != 0


def test_hook_blocks_a_retired_history_named_in_local_config(clone):
    _commit(clone, "docs/a.md", "clean\n")
    _run(clone, "config", "--add", "hooks.blockedHistory", _run(clone, "rev-parse", "HEAD~1").stdout.strip())
    done = _run(clone, "push", "origin", "main", ok=False)
    assert done.returncode != 0 and "retired history" in done.stderr


def test_hook_fails_closed_without_the_checker(clone):
    (clone / "tools/check_patient_data.py").unlink()
    _run(clone, "commit", "-qam", "drop the checker")
    assert _run(clone, "push", "origin", "main", ok=False).returncode != 0
