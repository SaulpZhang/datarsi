"""Local BIRD EX, following the upstream set-of-rows comparison."""
import sqlite3
import time
from contextlib import closing


def rows(path, sql, timeout=30, limit=100_000):
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    deadline = time.monotonic() + timeout
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
               sqlite3.SQLITE_RECURSIVE}

    def authorize(op, arg1, arg2, db, source):
        if op not in allowed or (arg2 or "").lower() == "load_extension":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.set_authorizer(authorize)
        db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8 * 1024 * 1024)
        db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 100_000)
        cursor = db.execute(sql)
        if cursor.description is None:
            raise ValueError("expected a query")
        result = cursor.fetchmany(limit + 1)
        if len(result) > limit:
            raise ValueError("query row limit exceeded")
        return set(result)


def score(path, prediction, reference):
    # Reference failures must surface as evaluation errors, not student failures.
    expected = rows(path, reference)
    try:
        got = rows(path, prediction)
    except (sqlite3.Error, ValueError, OverflowError):
        return False
    return got == expected
