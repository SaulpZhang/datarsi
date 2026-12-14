import json
import sqlite3
import tempfile
import unittest
import zipfile
from contextlib import closing
from pathlib import Path

from evaluate import rows, score
from prepare import prepare


class BirdTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "tiny.sqlite"
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("CREATE TABLE t(x); INSERT INTO t VALUES(2),(1),(1);")

    def test_ex(self):
        self.assertTrue(score(self.path, "SELECT DISTINCT x FROM t", "SELECT x FROM t"))
        self.assertFalse(score(self.path, "SELECT 3", "SELECT x FROM t"))
        self.assertFalse(score(self.path, "SELECT bad", "SELECT x FROM t"))
        with self.assertRaises(sqlite3.Error):
            score(self.path, "SELECT 1", "SELECT bad")

    def test_readonly(self):
        for query in ["DELETE FROM t", "ATTACH ':memory:' AS b", "PRAGMA user_version=3"]:
            with self.assertRaises(sqlite3.Error):
                rows(self.path, query)
        self.assertEqual(rows(self.path, "SELECT count(*) FROM t"), {(3,)})

    def test_archive(self):
        inner = self.root / "train_databases.zip"
        with zipfile.ZipFile(inner, "w") as z:
            z.write(self.path, "train_databases/tiny/tiny.sqlite")
        with zipfile.ZipFile(self.root / "train.zip", "w") as z:
            z.write(inner, "train/train_databases.zip")
            z.writestr("train/train.json", json.dumps(
                [dict(question="Which?", db_id="tiny", SQL="SELECT x FROM t")]))
        self.assertEqual(prepare(self.root, "train"), {"tiny"})
        self.assertNotIn("SELECT", (self.root / "train/tasks.jsonl").read_text())
        self.assertEqual(prepare(self.root, "train"), {"tiny"})

    def test_submission_format(self):
        for text in ["SELECT 2", "```sql\nSELECT 2\n```", "```SQLite\nSELECT 2;\n```"]:
            self.assertTrue(score(self.path, text, "SELECT 2"))
        for text in ["2", "the answer is 2", "SELECT 2; SELECT 2", ""]:
            self.assertFalse(score(self.path, text, "SELECT 2"))

    def test_timeout_row_cap_and_clean_connection(self):
        with self.assertRaises(ValueError):
            rows(self.path, "SELECT x FROM t", limit=2)
        with self.assertRaises(sqlite3.OperationalError):
            rows(self.path, "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT sum(i) FROM n", timeout=0)
        self.assertEqual(rows(self.path, "SELECT 7"), {(7,)})

    def test_tool_payload(self):
        from tool import render, run
        for value in [False, True, {"name": "列名"}, ["t1","t2"]]:
            self.assertEqual(json.loads(render(value)), value)
        huge = {"description": '"\\\n数据库' * 3000}
        with self.assertRaises(ValueError):
            render(huge, limit=5)
        payload = render(huge)
        self.assertLessEqual(len(payload), 3400)
        self.assertTrue(json.loads(payload)["truncated"])
        with self.assertRaises(ValueError):
            run("../invalid", "list_tables", {})

    def test_invalid_split(self):
        from prepare import verify
        task = {"id":"train-0", "db_id":"tiny", "question":"x", "evidence":""}
        (self.root / "tasks.jsonl").write_text(json.dumps(task))
        (self.root / "gold.json").write_text(json.dumps({"train-1":"SELECT 1"}))
        with self.assertRaises(ValueError):
            verify(self.root)
        (self.root / "gold.json").write_text(json.dumps({"train-0":"SELECT 1"}))
        (self.root / "tasks.jsonl").write_text(json.dumps(dict(task, SQL="SELECT 1")))
        with self.assertRaises(ValueError):
            verify(self.root)
