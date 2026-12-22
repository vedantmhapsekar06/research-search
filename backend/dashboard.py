"""What a returning visitor sees first: their recent searches.

There are no accounts. A random cookie tells visitors apart, and nobody sees anyone else's searches.
"""
import json
import time

from .store import store

RECENT = 10
KEEP_DAYS = 90


def remember(visitor, query, filters, papers):
    now = time.time()
    store.execute("INSERT OR REPLACE INTO searches (visitor, query, filters, papers, created) VALUES (?,?,?,?,?)",
                  (visitor, query, json.dumps(filters), json.dumps([p["id"] for p in papers]), now))
    store.execute("DELETE FROM searches WHERE created<?", (now - KEEP_DAYS * 86400,))


def recent(visitor):
    rows = store.query("SELECT * FROM searches WHERE visitor=? ORDER BY created DESC LIMIT ?", (visitor, RECENT))
    return [{"query": r["query"], "filters": json.loads(r["filters"]), "searched_at": r["created"]} for r in rows]


def forget(visitor):
    return store.execute("DELETE FROM searches WHERE visitor=?", (visitor,))
