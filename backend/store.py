"""SQLite storage: an API/embedding cache and the usability-study log."""
import json
import sqlite3
import threading
import time

import numpy as np

from .config import DATA_DIR

SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, value BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS searches (
  visitor TEXT NOT NULL, query TEXT NOT NULL, filters TEXT NOT NULL, papers TEXT NOT NULL,
  created REAL NOT NULL, PRIMARY KEY (visitor, query));
CREATE TABLE IF NOT EXISTS study_sessions (
  id TEXT PRIMARY KEY, number INTEGER NOT NULL UNIQUE, created REAL NOT NULL,
  swap_labels INTEGER NOT NULL, sus TEXT, preferred TEXT, finished REAL);
CREATE TABLE IF NOT EXISTS study_tasks (
  session_id TEXT NOT NULL, position INTEGER NOT NULL, task_id TEXT NOT NULL,
  system TEXT NOT NULL, started REAL, ended REAL, answer TEXT, correct INTEGER,
  queries INTEGER NOT NULL DEFAULT 0, opened INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (session_id, position));
"""


class Store:
    def __init__(self, path=None):
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path or DATA_DIR / "app.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")  # a crash or restart cannot leave a half-written file
        self.db.execute("PRAGMA busy_timeout=5000")
        self.db.executescript(SCHEMA)

    def query(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    def execute(self, sql, args=()):
        with self.lock, self.db:
            return self.db.execute(sql, args).rowcount

    def get(self, key):
        rows = self.query("SELECT value FROM cache WHERE key=? AND expires>?", (key, time.time()))
        return json.loads(rows[0]["value"]) if rows else None

    def put(self, key, value, days=7):
        self.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?)",
                     (key, json.dumps(value), time.time() + days * 86400))

    def get_vectors(self, keys):
        found = {}
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            marks = ",".join("?" * len(part))
            for r in self.query(f"SELECT key, value FROM vectors WHERE key IN ({marks})", part):
                found[r["key"]] = np.frombuffer(r["value"], dtype=np.float32)
        return found

    def put_vectors(self, items):
        with self.lock, self.db:
            self.db.executemany("INSERT OR REPLACE INTO vectors VALUES (?,?)",
                                [(k, v.astype(np.float32).tobytes()) for k, v in items.items()])

    def tidy(self, vectors=150_000):
        """Drop expired entries and the oldest vectors, so the file cannot fill the disk."""
        self.execute("DELETE FROM cache WHERE expires<?", (time.time(),))
        self.execute("DELETE FROM vectors WHERE rowid<=(SELECT MAX(rowid) FROM vectors)-?", (vectors,))


store = Store()
