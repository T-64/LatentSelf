import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from latentself.db import connect
from latentself.fact_slots import canonicalize, ensure_table, label, resolve
from tests.fakes import FakeLLM

FACTS = [  # id, text, date_from, date_to, slot, value
    ("bj", "资料所在地为北京交通大学", "2026-01-06", None, "residence_city", "北京"),
    ("bj2", "住在北京海淀", "2026-03-01", None, "residence_city", "北京"),
    ("st", "住在斯图加特", "2026-11-17", None, "residence_city", "斯图加特"),
    ("bs", "2022-09 至 2026-06 在北交大读本科", "2022-09", "2026-06", "school", "北京交通大学"),
    ("us", "在斯图加特大学读硕士", "2026-10-05", None, "school", "斯图加特大学"),
    ("film", "喜欢看昆汀的电影", "2026-02-01", None, None, ""),
    ("nodate", "住在宿舍", None, None, "housing", "宿舍"),
]


class FactSlotTest(unittest.TestCase):
    def test_label_then_end_only_facts_a_later_different_value_replaced(self):
        slots = {text: (slot, value) for _, text, _, _, slot, value in FACTS}
        calls = []
        def reply(messages):
            rows = messages[-1]["content"].splitlines()
            calls.append(len(rows))
            return {"items": [{"index": i, "slot": slots[r.split("\t")[2]][0], "value": slots[r.split("\t")[2]][1]}
                              for i, r in enumerate(rows)]}
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "db")
            self.addCleanup(db.close)
            db.executemany("INSERT INTO fact(id,text,kind,date_from,date_to,confidence,status) VALUES (?,?,'state',?,?,2,'active')",
                           [f[:4] for f in FACTS])
            db.commit()
            llm = FakeLLM(reply)
            self.assertEqual(label(db, llm, workers=2, batch=3, emit=lambda _: None)["labelled"], 7)
            self.assertEqual(label(db, llm, emit=lambda _: None)["pending"], 0)
            result = resolve(db)
            state = {r[0]: tuple(r[1:]) for r in db.execute("SELECT id,status,date_to,superseded_by FROM fact")}
            # Both Beijing facts end when Stuttgart starts; the same value repeated does not end the earlier one.
            self.assertEqual(state["bj"], ("superseded", "2026-11-17", "st"))
            self.assertEqual(state["bj2"], ("superseded", "2026-11-17", "st"))
            self.assertEqual(state["st"], ("active", None, None))
            # A fact that already ended before the new value starts keeps its own end date.
            self.assertEqual(state["bs"], ("active", "2026-06", None))
            # Facts outside every slot, and undated facts, are never ended.
            self.assertEqual(state["film"][0], "active")
            self.assertEqual(state["nodate"][0], "active")
            self.assertEqual(result["superseded"], 2)
            # A rerun recomputes from scratch and lands on the same state.
            self.assertEqual(resolve(db)["superseded"], 2)
            self.assertEqual({r[0]: tuple(r[1:]) for r in db.execute("SELECT id,status,date_to,superseded_by FROM fact")}, state)

    def test_a_passing_different_value_does_not_end_a_state_that_is_stated_again(self):
        rows = [("g1", "2025-10-01", "恋爱中"), ("blip", "2026-06-25", "单身"), ("g2", "2026-11-01", "恋爱中"),
                ("bj", "2026-01-01", "北京"), ("st", "2026-10-01", "斯图加特")]
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "db")
            self.addCleanup(db.close)
            ensure_table(db)
            db.executemany("INSERT INTO fact(id,text,kind,date_from,confidence,status) VALUES (?,?,'state',?,2,'active')",
                           [(i, i, d) for i, d, _ in rows])
            db.executemany("INSERT INTO fact_slot VALUES (?,?,?,'h')",
                           [(i, "residence_city" if i in ("bj", "st") else "relationship", v) for i, _, v in rows])
            db.commit()
            resolve(db)
            state = {r[0]: tuple(r[1:]) for r in db.execute("SELECT id,status,superseded_by FROM fact")}
            self.assertEqual(state["g1"], ("active", None))
            self.assertEqual(state["g2"], ("active", None))
            # The passing mention itself ends once the earlier state is stated again.
            self.assertEqual(state["blip"], ("superseded", "g2"))
            self.assertEqual(state["bj"], ("superseded", "st"))

    def test_self_assessed_slots_never_end_facts(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "db")
            self.addCleanup(db.close)
            ensure_table(db)
            db.executemany("INSERT INTO fact(id,text,kind,date_from,confidence,status) VALUES (?,?,'state',?,2,'active')",
                           [("a2", "A2.1", "2026-10-18"), ("meh", "德语不太好", "2026-11-14")])
            db.executemany("INSERT INTO fact_slot VALUES (?,'german_level',?,'h')", [("a2", "A2.1"), ("meh", "不太好")])
            db.commit()
            self.assertEqual(resolve(db)["superseded"], 0)

    def test_values_canonicalized_to_empty_are_left_out(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "db")
            self.addCleanup(db.close)
            ensure_table(db)
            db.executemany("INSERT INTO fact(id,text,kind,date_from,confidence,status) VALUES (?,?,'state',?,2,'active')",
                           [("de", "德国学生签证", "2026-09-11"), ("uk", "没有英国签证", "2026-09-30")])
            db.executemany("INSERT INTO fact_slot VALUES (?,'residence_permit',?,'h')", [("de", "德国学生签证"), ("uk", "无英国签证")])
            db.commit()
            canonicalize(db, FakeLLM({"items": [{"index": 0, "canonical": "德国学生签证"}, {"index": 1, "canonical": ""}]}),
                         emit=lambda _: None)
            self.assertEqual(resolve(db)["superseded"], 0)

    def test_incomplete_labels_fail_the_batch_without_writing(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "db")
            self.addCleanup(db.close)
            db.execute("INSERT INTO fact(id,text,kind,date_from,confidence,status) VALUES ('a','x','state','2026-01-01',2,'active')")
            db.commit()
            result = label(db, FakeLLM(lambda _: {"items": []}), emit=lambda _: None)
            self.assertEqual((result["failed"], result["labelled"]), (1, 0))
            self.assertEqual(db.execute("SELECT count(*) FROM fact_slot").fetchone()[0], 0)


class CanonicalTest(unittest.TestCase):
    def test_spellings_of_one_state_do_not_end_each_other_and_resolve_recomputes(self):
        rows = [("a", "有女朋友", "2025-10-01", "恋爱中（有女朋友）"), ("b", "和女友吵架", "2025-11-01", "恋爱中（女友）"),
                ("c", "恋爱中", "2025-12-01", "恋爱中")]
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "db")
            self.addCleanup(db.close)
            ensure_table(db)
            db.executemany("INSERT INTO fact(id,text,kind,date_from,confidence,status) VALUES (?,?,'state',?,2,'active')",
                           [r[:3] for r in rows])
            db.executemany("INSERT INTO fact_slot VALUES (?,'relationship',?,'h')", [(r[0], r[3]) for r in rows])
            db.commit()
            # Without canonical values the three spellings look like changes of state.
            self.assertEqual(resolve(db)["superseded"], 2)
            llm = FakeLLM(lambda m: {"items": [{"index": i, "canonical": "恋爱中"} for i in range(3)]})
            self.assertEqual(canonicalize(db, llm, emit=lambda _: None)["values"], 3)
            self.assertEqual(canonicalize(db, llm, emit=lambda _: None)["slots"], 0)
            # Rerunning resolve undoes its earlier ends before recomputing with the canonical value.
            self.assertEqual(resolve(db)["superseded"], 0)
            self.assertEqual({r[0] for r in db.execute("SELECT status FROM fact")}, {"active"})
            self.assertEqual(db.execute("SELECT count(*) FROM fact WHERE date_to IS NOT NULL").fetchone()[0], 0)
