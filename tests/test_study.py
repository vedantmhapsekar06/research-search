import pytest

from backend import study
from backend.store import Store


class FakeCollection:
    qrels = {"test": {t["id"]: {"good": 1} for t in study.TASKS}}

    def search(self, query, system, limit):
        return [{"_id": "good", "title": system, "text": "text"}]


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "store", Store(tmp_path / "study.db"))
    monkeypatch.setattr(study.collection, "ready", lambda: True)
    monkeypatch.setattr(study.collection, "load", FakeCollection)


def complete(answer="good", preferred="A"):
    sid = study.start()["session_id"]
    for i in range(6):
        study.begin(sid, i)
        study.search(sid, i, "words")
        study.answer(sid, i, answer)
    study.finish(sid, [5, 1] * 5, preferred)
    return sid


def test_assignment_is_counterbalanced():
    pairs = {}
    for _ in range(12):
        sid = study.start()["session_id"]
        rows = study.store.query("SELECT task_id, system FROM study_tasks WHERE session_id=?", (sid,))
        assert sorted(r["system"] for r in rows) == ["keyword"] * 3 + ["semantic"] * 3
        for r in rows:
            pairs.setdefault(r["task_id"], []).append(r["system"])
    assert all(v.count("keyword") == v.count("semantic") == 6 for v in pairs.values())


def test_labels_hide_the_system_and_swap_between_people():
    labels = set()
    for _ in range(4):
        s = study.start()
        rows = study.store.query("SELECT system FROM study_tasks WHERE session_id=? ORDER BY position",
                                 (s["session_id"],))
        mapping = {(t["system"], r["system"]) for t, r in zip(s["tasks"], rows)}
        assert len(mapping) == 2
        labels |= mapping
    assert len(labels) == 4


def test_results_count_only_finished_sessions():
    complete()
    complete(answer=None)
    study.start()
    r = study.results()
    assert r["participants"] == 2 and r["sus_mean"] == 100
    assert r["systems"]["keyword"]["success"] == 0.5 and r["systems"]["semantic"]["mean_queries"] == 1
    assert len(study.export_csv().strip().splitlines()) == 13


def test_preference_is_decoded_from_the_label():
    for _ in range(2):
        sid = complete(preferred="A")
        s = study.session(sid)
        assert s["preferred"] == ("semantic" if s["swap_labels"] else "keyword")


def test_a_task_cannot_be_answered_twice_or_before_it_starts():
    sid = study.start()["session_id"]
    with pytest.raises(study.StudyError):
        study.answer(sid, 0, "good")
    study.begin(sid, 0)
    study.answer(sid, 0, "good")
    with pytest.raises(study.StudyError):
        study.answer(sid, 0, "good")
    with pytest.raises(study.StudyError):
        study.finish(sid, [3] * 10, "none")


def test_statistics():
    assert study.sus_score([3] * 10) == 50
    assert study.sign_flip_p([1, 1, 1, 1, 1]) == 2 / 32
    assert study.sign_flip_p([1]) is None
