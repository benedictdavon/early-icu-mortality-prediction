"""Block commits that look like they carry patient-level data.

    python tools/check_patient_data.py HEAD                       # every commit reachable from HEAD
    python tools/check_patient_data.py main --not --remotes=origin  # arguments go to `git rev-list`

It reads each new file version, commit message and tag message in the given
range. `tools/git-hooks/pre-push` runs it before a push and CI runs it on the
full history. It prints the place and the rule, never the text that matched.

Two kinds of rule:

* Paths. Data, model, spreadsheet, archive and database files are refused. CSV
  and image files must be on the short lists below.
* Content. Saved notebook outputs and attachments (whatever the file is called),
  MIMIC-style identifiers, clock timestamps, rows under a patient-ID header, and
  embedded base64. The course extract has recoded identifiers and shifted dates,
  so timestamps and ID headers are checked in any format, not only MIMIC's.

A clean result is not proof. It cannot see inside images or judge a table of
clinical values that has no identifier or time. Read what you publish.
"""

from __future__ import annotations

import datetime
import json
import re
import subprocess
import sys

ALLOWED_CSV = {
    "docs/feature_dictionary.csv",
    "tests/fixtures/synthetic_cohort.csv",
    "tests/fixtures/synthetic_events.csv",
}
ALLOWED_IMAGE = re.compile(
    r"figures/(?:(?:roc_pr|calibration|cohort_flow|subgroup_forest|subgroup_gain|subgroup_calibration)_(?:light|dark)"
    r"|feature_count_comparison|missing_data_comparison)\.png"
)
IMAGE = re.compile(r"\.(?:png|jpe?g|gif|svg|webp|bmp|tiff?|pdf)$", re.I)
BLOCKED_PATH = re.compile(
    r"^(?:data|results|checkpoints|processed|mlruns|wandb)/"
    r"|\.(?:parquet|feather|pkl|pickle|joblib|pt|pth|ckpt|onnx|npy|npz|mat|h5|hdf5|tsv|xlsx?|xlsm|ods|docx?|pptx?"
    r"|db|sqlite3?|duckdb|zip|gz|tgz|bz2|xz|7z|rar|html?|log)$",
    re.I,
)

MIMIC_ID = re.compile(r"(?<![\w.#])[123]\d{7}(?:\.0+)?(?!\w)")
TIMESTAMP = re.compile(r"(?<!\d)\d{4}-\d{1,2}-\d{1,2}[ T]\d{1,2}:\d{2}(?::\d{2})?")
SHIFTED_DATE = re.compile(r"(?<!\d)2[12]\d\d-\d{1,2}-\d{1,2}(?!\d)")
ID_HEADER = re.compile(r"\b(?:subject_id|hadm_id|stay_id|patientunitstayid|uniquepid)\b", re.I)
DATA_ROW = re.compile(r"^\W*\d+(?:\.\d+)?[\s,;|]+\d+(?:\.\d+)?(?:[\s,;|]|$)")
BASE64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{200,}={0,2}|;base64,[A-Za-z0-9+/]{40,}")


def _is_recent_date(token: str) -> bool:
    """Random seeds here are written as dates, such as year-month-day of the run."""
    try:
        day = datetime.date(int(token[:4]), int(token[4:6]), int(token[6:8]))
    except ValueError:
        return False
    return datetime.date(2025, 1, 1) <= day <= datetime.date(2035, 12, 31)


def decode(raw: bytes) -> str | None:
    """Text of a file, or None if it is binary. UTF-16 is decoded, not skipped."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", "replace")
    head = raw[:4000]
    if b"\0" in head:
        even, odd = head[0::2].count(0), head[1::2].count(0)
        if odd > 0.4 * len(head[1::2]) and even < 0.1 * len(head[0::2]):
            return raw.decode("utf-16-le", "replace")
        if even > 0.4 * len(head[0::2]) and odd < 0.1 * len(head[1::2]):
            return raw.decode("utf-16-be", "replace")
        return None
    return raw.decode("utf-8", "replace")


def check_path(path: str) -> list[str]:
    if BLOCKED_PATH.search(path):
        return ["data, model, archive or export file"]
    if path.lower().endswith(".csv") and path not in ALLOWED_CSV:
        return ["CSV that is not on the allowed list"]
    if IMAGE.search(path) and not ALLOWED_IMAGE.fullmatch(path):
        return ["image that is not on the allowed list"]
    return []


def _notebook_problems(text: str) -> list[tuple[int, str]]:
    if not text.lstrip("\ufeff \t\r\n").startswith("{") or '"cells"' not in text or '"cell_type"' not in text:
        return []
    try:
        cells = json.loads(text).get("cells", [])
    except (ValueError, AttributeError):
        # A damaged notebook still counts if it holds outputs.
        return [(1, "notebook with saved outputs")] if '"output_type"' in text else []
    found = []
    if any(cell.get("outputs") for cell in cells):
        found.append((1, "notebook with saved outputs"))
    if any(cell.get("attachments") for cell in cells):
        found.append((1, "notebook with attachments"))
    return found


def check_text(text: str, *, is_test: bool = False) -> list[tuple[int, str]]:
    """(line, rule) for each problem. Tests may hold made-up timestamps and rows."""
    found = _notebook_problems(text)
    header_line = None
    for number, line in enumerate(text.splitlines(), 1):
        if any(not _is_recent_date(m.group(0)) for m in MIMIC_ID.finditer(line)):
            found.append((number, "MIMIC-style identifier"))
        if BASE64.search(line):
            found.append((number, "embedded base64 data"))
        if is_test:
            continue
        if TIMESTAMP.search(line) or SHIFTED_DATE.search(line):
            found.append((number, "timestamp"))
        if len(ID_HEADER.findall(line)) >= 2:
            header_line = number
        elif header_line and number - header_line <= 3 and DATA_ROW.search(line):
            found.append((number, "row under a patient-ID header"))
            header_line = None
    return found


def check_file(path: str, raw: bytes) -> list[tuple[int, str]]:
    problems = [(0, rule) for rule in check_path(path)]
    if IMAGE.search(path) and not path.lower().endswith(".svg"):
        return problems
    text = decode(raw)
    if text is None:
        return problems or [(0, "binary file that cannot be checked")]
    return problems + check_text(text, is_test=path.startswith("tests/"))


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def check_range(rev_args: list[str]) -> list[str]:
    problems, seen = [], set()
    for commit in _git("rev-list", "--reverse", *rev_args).decode().split():
        short = commit[:7]
        for line, rule in check_text(_git("show", "-s", "--format=%B", commit).decode("utf-8", "replace")):
            problems.append(f"{short} commit message line {line}: {rule}")
        changed = _git("diff-tree", "--root", "--no-commit-id", "-r", "-m", "-z", "--no-renames",
                       "--diff-filter=AMT", commit).split(b"\0")
        for meta, name in zip(changed[0::2], changed[1::2]):
            _, mode, _, blob, _ = meta.decode().split()
            path = name.decode("utf-8", "replace")
            if mode == "160000" or (blob, path) in seen:
                continue
            seen.add((blob, path))
            for line, rule in check_file(path, _git("cat-file", "blob", blob)):
                problems.append(f"{short} {path}{f':{line}' if line else ''}: {rule}")
    return problems


def check_tags(refs: list[str]) -> list[str]:
    problems = []
    for ref in refs:
        if _git("cat-file", "-t", ref).strip() == b"tag":
            body = _git("cat-file", "tag", ref).decode("utf-8", "replace").partition("\n\n")[2]
            problems += [f"tag message line {line}: {rule}" for line, rule in check_text(body)]
    return problems


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv) or ["HEAD"]
    problems = check_tags([a for a in args if not a.startswith("-") and ".." not in a]) + check_range(args)
    for problem in problems:
        print(f"check_patient_data: {problem}", file=sys.stderr)
    if problems:
        print("check_patient_data: matched text is not shown. Open the file locally to review it.", file=sys.stderr)
        return 1
    print("check_patient_data: nothing found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
