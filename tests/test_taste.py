from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from latentself.db import connect
from latentself.taste import feedback_text, load_feedback, mark, material_parts, merge_entries, norm, screen


def entry(title, status="mentioned", original=None, day="2026-01-01", domain="film"):
    return dict(domain=domain, title=title, original_title=original, creator=None, status=status,
                dates=[day], impressions=f"seen {day}", quotes=[], sources=[f"{day} · c"])


class TasteTest(unittest.TestCase):
    def test_merge_joins_by_title_or_original_and_keeps_furthest_status(self):
        merged = merge_entries([entry("《罪与罚》", "partial", "Crime and Punishment", "2026-02-18", "book"),
                                entry("crime and punishment", "finished", None, "2026-07-15", "book"),
                                entry("罪与罚", "wishlist", None, "2026-01-01", "film")])
        self.assertEqual(len(merged), 2)
        book = next(m for m in merged if m["domain"] == "book")
        self.assertEqual((book["status"], book["dates"]), ("finished", ["2026-02-18", "2026-07-15"]))

    def test_screen_drops_known_and_unconfirmed_and_applies_corrections(self):
        rec = lambda t, o=None: dict(title=t, original_title=o, creator="A", year=2000, why="", evidence=[],
                                     caveat="", tier="safe", language="")
        recs = [rec("Known", "《已看》"), rec("Ghost"), rec("Real")]
        verdicts = [dict(index=1, exists=False, creator=None, year=None, note="no such film"),
                    dict(index=2, exists=True, creator="B", year=2000, note="")]
        kept, dropped = screen(recs, verdicts, {norm("已看")})
        self.assertEqual([k["title"] for k in kept], ["Real"])
        self.assertEqual(kept[0]["creator"], "B")
        self.assertEqual([d["dropped"] for d in dropped], ["已在作品集中", "no such film"])

    def test_parts_keep_months_apart_and_respect_the_limit(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "db")
            self.addCleanup(db.close)
            for i, month in enumerate(["2026-01", "2026-01", "2026-02"]):
                db.execute("INSERT INTO conversation(id,source,first_ts,title) VALUES (?,'fixture',?,?)",
                           (f"c{i}", f"{month}-0{i+1}", f"t{i}"))
                db.execute("INSERT INTO turn(id,source,kind,ts,prompt,snapshot) VALUES (?,'fixture','prompt',?,?,'s')",
                           (f"u{i}", f"{month}-0{i+1}", "x" * 300))
                db.execute("INSERT INTO turn_conv VALUES (?,?,0)", (f"u{i}", f"c{i}"))
            parts = material_parts(db, cap=200, limit=400)
            self.assertEqual([m for m, _ in parts], ["2026-01", "2026-01", "2026-02"])
            self.assertTrue(all("[省略 100 字]" in text for _, text in parts))

    def test_mark_replaces_earlier_verdict_and_rejects_unknown(self):
        with TemporaryDirectory() as work:
            mark(work, "窃听大阴谋", "want", today="2026-12-01")
            mark(work, "《窃听 大阴谋》", "like", "录音那段太好了", today="2026-12-07")
            mark(work, "蒲公英", "skip", today="2026-12-07")
            items = load_feedback(work)
            self.assertEqual([(f["title"], f["verdict"]) for f in items], [("《窃听 大阴谋》", "like"), ("蒲公英", "skip")])
            self.assertIn("看了，喜欢 | 录音那段太好了", feedback_text(items))
            with self.assertRaises(ValueError):
                mark(work, "切腹", "meh")


class QueueAndPartsTest(unittest.TestCase):
    def test_queue_writes_a_request_and_a_written_answer_is_reused(self):
        from latentself.backends.llm import Pending, QueueLLM
        from latentself.taste import _ask
        with TemporaryDirectory() as tmp:
            llm = QueueLLM(Path(tmp) / "queue")
            answer = Path(tmp) / "read" / "k.json"
            with self.assertRaises(Pending):
                _ask(llm, answer, "system", "material", {"type": "object"})
            req = __import__("json").loads((Path(tmp) / "queue" / "k.json").read_text())
            self.assertEqual((req["answer"], req["system"], req["material"]), (str(answer), "system", "material"))
            answer.parent.mkdir()
            answer.write_text('{"items": []}')
            self.assertEqual(_ask(llm, answer, "system", "material", {"type": "object"}), {"items": []})

    def test_claude_conversations_get_parts_of_their_own(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp) / "db")
            self.addCleanup(db.close)
            for cid in ("g1", "claude:u1"):
                db.execute("INSERT INTO conversation(id,source,first_ts,title) VALUES (?,'x','2026-07-01',?)", (cid, cid))
                db.execute("INSERT INTO turn(id,source,kind,ts,prompt,snapshot) VALUES (?,'x','prompt','2026-07-01',?,'s')",
                           ("t" + cid, "words " + cid))
                db.execute("INSERT INTO turn_conv VALUES (?,?,0)", ("t" + cid, cid))
            parts = material_parts(db)
            by_month = dict(parts)
            self.assertEqual(set(by_month), {"2026-07", "2026-07 · Claude"})
            self.assertNotIn("claude:u1", by_month["2026-07"])
