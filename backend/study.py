"""Usability study: people hunt for papers with two unlabelled search systems, and we time them.

Within-subject and counterbalanced: everyone uses both systems on three tasks each, and the
pairing of task to system flips between consecutive participants. Labels come from NFCorpus.
"""
import csv
import io
import json
import secrets
import statistics
import time

import numpy as np

from evaluation import collection

from .store import store

# Scenarios avoid the wording of the papers, so participants must phrase the search themselves.
TASKS = [
    {"id": "PLAIN-2710", "text": "Your little cousin seems to bounce off the walls after eating brightly coloured sweets. "
                                 "Find a paper that looks at whether what makes them colourful changes how children behave."},
    {"id": "PLAIN-2740", "text": "A friend has had several hospital scans this year and worries about the long-term harm. "
                                 "Find a paper about whether the scans themselves could make someone seriously ill later."},
    {"id": "PLAIN-2560", "text": "A parent says their toddler hardly ever manages to go to the toilet and suspects what they drink. "
                                 "Find a paper that looks at this."},
    {"id": "PLAIN-2510", "text": "You drink several cups a day to get through lectures. "
                                 "Find a paper about what that does to your blood vessels."},
    {"id": "PLAIN-2750", "text": "Everyone in your flat gets the sniffles each winter. Someone suggests eating “good bacteria”. "
                                 "Find a paper that tests whether it works."},
    {"id": "PLAIN-2690", "text": "A relative has had a sore head for months and a doctor asked about undercooked meat. "
                                 "Find a paper that explains the connection."},
]
SUS_ITEMS = 10
TIME_LIMIT = 300


class StudyError(Exception):
    pass


def start():
    if not collection.ready():
        raise StudyError("The study collection is not built yet. Run: python -m evaluation.collection")
    with store.lock:
        number = store.query("SELECT COALESCE(MAX(number), 0) + 1 AS n FROM study_sessions")[0]["n"]
        session_id = secrets.token_urlsafe(12)
        # number//2 flips the A/B labels at a different rhythm from the task pairing below.
        store.execute("INSERT INTO study_sessions (id, number, created, swap_labels) VALUES (?,?,?,?)",
                      (session_id, number, time.time(), (number // 2) % 2))
        shift = number % len(TASKS)
        for position in range(len(TASKS)):
            task = (position + shift) % len(TASKS)
            system = "semantic" if (task + number) % 2 else "keyword"
            store.execute("INSERT INTO study_tasks (session_id, position, task_id, system) VALUES (?,?,?,?)",
                          (session_id, position, TASKS[task]["id"], system))
    return describe(session_id)


def session(session_id):
    rows = store.query("SELECT * FROM study_sessions WHERE id=?", (session_id,))
    if not rows:
        raise StudyError("This study session does not exist. Start a new one.")
    return rows[0]


def describe(session_id):
    s = session(session_id)
    text = {t["id"]: t["text"] for t in TASKS}
    tasks = store.query("SELECT * FROM study_tasks WHERE session_id=? ORDER BY position", (session_id,))
    return {"session_id": session_id, "participant": s["number"], "time_limit": TIME_LIMIT,
            "tasks": [{"position": t["position"], "text": text[t["task_id"]],
                       "system": "A" if (t["system"] == "keyword") != bool(s["swap_labels"]) else "B",
                       "done": t["ended"] is not None} for t in tasks]}


def _open_task(session_id, position):
    rows = store.query("SELECT * FROM study_tasks WHERE session_id=? AND position=?", (session_id, position))
    if not rows:
        raise StudyError("Unknown task.")
    if rows[0]["ended"] is not None:
        raise StudyError("This task is already finished.")
    return rows[0]


def begin(session_id, position):
    _open_task(session_id, position)
    store.execute("UPDATE study_tasks SET started=COALESCE(started, ?) WHERE session_id=? AND position=?",
                  (time.time(), session_id, position))


def search(session_id, position, query):
    task = _open_task(session_id, position)
    if task["started"] is None:
        raise StudyError("Start the task first.")
    store.execute("UPDATE study_tasks SET queries=queries+1 WHERE session_id=? AND position=?",
                  (session_id, position))
    return [{"id": d["_id"], "title": d["title"], "abstract": d["text"]}
            for d in collection.load().search(query, task["system"], limit=10)]


def opened(session_id, position):
    _open_task(session_id, position)
    store.execute("UPDATE study_tasks SET opened=opened+1 WHERE session_id=? AND position=?",
                  (session_id, position))


def answer(session_id, position, doc_id):
    task = _open_task(session_id, position)
    if task["started"] is None:
        raise StudyError("Start the task first.")
    labels = collection.load().qrels["test"][task["task_id"]]
    store.execute("UPDATE study_tasks SET ended=?, answer=?, correct=? WHERE session_id=? AND position=?",
                  (time.time(), doc_id, int(labels.get(doc_id, 0) > 0), session_id, position))


def finish(session_id, sus, preferred):
    s = session(session_id)
    if s["finished"]:
        raise StudyError("This session is already submitted.")
    if store.query("SELECT 1 FROM study_tasks WHERE session_id=? AND ended IS NULL", (session_id,)):
        raise StudyError("Finish all tasks first.")
    keyword_label = "B" if s["swap_labels"] else "A"
    choice = "none" if preferred == "none" else "keyword" if preferred == keyword_label else "semantic"
    store.execute("UPDATE study_sessions SET sus=?, preferred=?, finished=? WHERE id=?",
                  (json.dumps(sus), choice, time.time(), session_id))


def sus_score(answers):
    """Standard System Usability Scale scoring, 0 to 100."""
    return 2.5 * sum(a - 1 if i % 2 == 0 else 5 - a for i, a in enumerate(answers))


def sign_flip_p(differences):
    """Two-sided paired permutation test on the mean; exact for up to 16 people."""
    d = np.array(differences, dtype=float)
    n = len(d)
    if n < 2 or not d.any():
        return None
    if n <= 16:
        signs = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
    else:
        signs = np.random.default_rng(0).choice([-1, 1], (20000, n))
    return round(float((np.abs(signs @ d) >= abs(d.sum()) - 1e-9).mean()), 4)


def _rows():
    return store.query("""SELECT s.number, s.sus, s.preferred, t.* FROM study_tasks t
        JOIN study_sessions s ON s.id = t.session_id
        WHERE s.finished IS NOT NULL ORDER BY s.number, t.position""")


def results():
    rows = _rows()
    people = {}
    for r in rows:
        people.setdefault(r["number"], []).append(r)
    systems = {}
    for name in ("keyword", "semantic"):
        mine = [r for r in rows if r["system"] == name]
        if mine:
            systems[name] = {
                "tasks": len(mine),
                "success": round(sum(r["correct"] for r in mine) / len(mine), 4),
                "median_seconds": round(statistics.median(r["ended"] - r["started"] for r in mine), 1),
                "mean_queries": round(statistics.mean(r["queries"] for r in mine), 2),
                "mean_opened": round(statistics.mean(r["opened"] for r in mine), 2)}

    def differences(value):
        return [statistics.mean(value(r) for r in tasks if r["system"] == "semantic")
                - statistics.mean(value(r) for r in tasks if r["system"] == "keyword")
                for tasks in people.values()]

    scores = [sus_score(json.loads(tasks[0]["sus"])) for tasks in people.values()]
    votes = [tasks[0]["preferred"] for tasks in people.values()]
    return {
        "participants": len(people), "systems": systems,
        "p_time": sign_flip_p(differences(lambda r: r["ended"] - r["started"])),
        "p_success": sign_flip_p(differences(lambda r: r["correct"])),
        "sus_mean": round(statistics.mean(scores), 1) if scores else None,
        "preferred": {k: votes.count(k) for k in ("keyword", "semantic", "none")},
        "ready": collection.ready()}


def export_csv():
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["participant", "position", "task", "system", "seconds", "correct", "queries",
                     "papers_opened", "answer", "sus", "preferred"])
    for r in _rows():
        writer.writerow([r["number"], r["position"] + 1, r["task_id"], r["system"],
                         round(r["ended"] - r["started"], 1), r["correct"], r["queries"], r["opened"],
                         r["answer"] or "", sus_score(json.loads(r["sus"])), r["preferred"]])
    return out.getvalue()
