"""Prepare BIRD SQLite splits from the original nested archives, outside the image."""
import argparse
import json
import re
import shutil
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path


def member(archive, name):
    matches = [p for p in archive.namelist()
               if not p.startswith("__MACOSX/") and Path(p).name == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name}, got {matches}")
    return matches[0]


def unpack(archive, name, dest):
    with archive.open(member(archive, name)) as src, dest.open("xb") as dst:
        shutil.copyfileobj(src, dst, length=2**20)


def verify(directory):
    tasks = [json.loads(line) for line in (directory / "tasks.jsonl").read_text().splitlines()]
    labels = json.loads((directory / "gold.json").read_text())
    if not tasks or len(labels) != len(tasks) or set(labels) != {q["id"] for q in tasks}:
        raise ValueError("Inconsistent BIRD task/label IDs")
    for task in tasks:
        if set(task) != {"id", "db_id", "question", "evidence"} or not labels[task["id"]].strip():
            raise ValueError("Unexpected task fields or missing SQL")
    dbs = {q["db_id"] for q in tasks}
    for db in sorted(dbs):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", db):
            raise ValueError(f"Invalid db_id {db}")
        uri = (directory / "db" / f"{db}.sqlite").resolve().as_uri()
        with closing(sqlite3.connect(uri + "?mode=ro&immutable=1", uri=True)) as con:
            if not con.execute("SELECT 1 FROM sqlite_schema WHERE type='table' LIMIT 1").fetchone():
                raise ValueError(f"Missing tables in {db}")
    print(f"{directory.name}: {len(tasks)} tasks, {len(dbs)} readable databases", flush=True)
    return dbs


def prepare(root, split):
    out = root / split
    if out.exists():
        return verify(out)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / split
        (stage / "db").mkdir(parents=True)
        inner = Path(tmp) / "databases.zip"
        with zipfile.ZipFile(root / f"{split}.zip") as z:
            rows = json.loads(z.read(member(z, f"{split}.json")))
            unpack(z, f"{split}_databases.zip", inner)
        gold = {}
        with (stage / "tasks.jsonl").open("w") as f:
            for i, row in enumerate(rows):
                uid = f"{split}-{row.get('question_id', i)}"
                gold[uid] = row["SQL"]
                task = dict(id=uid, db_id=row["db_id"], question=row["question"],
                            evidence=row.get("evidence") or "")
                print(json.dumps(task, ensure_ascii=False), file=f)
        (stage / "gold.json").write_text(json.dumps(gold, ensure_ascii=False))
        with zipfile.ZipFile(inner) as z:
            for db in sorted({row["db_id"] for row in rows}):
                if not re.fullmatch(r"[a-zA-Z0-9_-]+", db):
                    raise ValueError(f"Invalid db_id {db}")
                unpack(z, f"{db}.sqlite", stage / "db" / f"{db}.sqlite")
        result = verify(stage)
        stage.rename(out)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+", choices=["dev", "train"])
    parser.add_argument("--root", type=Path, default=Path("/data/bird"))
    args = parser.parse_args()
    for split in args.splits:
        prepare(args.root, split)
