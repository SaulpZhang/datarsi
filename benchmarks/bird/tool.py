"""Restricted DB access for the timing pilot. No paths from model input."""
import json
import re
import sqlite3
import sys
from pathlib import Path

from evaluate import rows, score


def run(db_id, operation, args):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", db_id):
        raise ValueError("invalid database")
    path = Path("/db") / f"{db_id}.sqlite"
    if operation == "list_tables":
        return sorted(r[0] for r in rows(path, "SELECT name FROM sqlite_schema WHERE type='table'"))
    if operation == "describe_table":
        names = args["tables"]
        if not 1 <= len(names) <= 4:
            raise ValueError("choose one to four tables")
        info = dict(rows(path, "SELECT name,sql FROM sqlite_schema WHERE type='table'"))
        return {name: info.get(name, "Unknown table") for name in names}
    if operation == "execute_sql":
        result = rows(path, args["sql"], timeout=5, limit=1000)
        return {"distinct_rows": len(result), "sample": sorted(result, key=repr)[:3],
                "submission": "If verified, submit the SQL statement itself. Do not report the result values."}
    if operation == "_score":
        return score(path, args["sql"], args["reference"])
    raise ValueError("unknown tool")


def render(value, limit=3400):
    text = json.dumps(value, default=str, ensure_ascii=False)
    if len(text) <= limit:
        return text
    # Never slice the JSON envelope. Explicitly identify partial observations.
    preview = text[:limit]
    while True:
        output = json.dumps({"truncated": True, "preview": preview}, ensure_ascii=False)
        if len(output) <= limit:
            return output
        if not preview:
            raise ValueError("limit too small for truncation envelope")
        preview = preview[:len(preview) * 3 // 4]


if __name__ == "__main__":
    try:
        value = run(sys.argv[1], sys.argv[2], json.load(sys.stdin))
        print(render(value))
    except (sqlite3.Error, ValueError, KeyError) as exc:
        if sys.argv[2] == "_score":
            raise
        print(json.dumps({"error": str(exc)[:200]}))
