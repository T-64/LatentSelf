from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from latentself.db import connect
from latentself.taste import (SHELVES, build_recs, feedback_text, load_feedback, mark, material_parts, merge_entries,
                              norm, revise_profile, screen)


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


class FakeLLM:
    model = "fake"

    def __init__(self):
        self.calls = []

    def chat(self, messages, json_schema=None, **_):
        self.calls.append(messages[-1]["content"])
        if json_schema is None:
            return "修订后的画像"
        return {"items": []}


class CompactRecsTest(unittest.TestCase):
    def test_revise_profile_keeps_base_without_feedback(self):
        with TemporaryDirectory() as work:
            llm = FakeLLM()
            self.assertEqual(revise_profile(llm, "原画像", [], work), "原画像")
            self.assertEqual(llm.calls, [])

    def test_compact_run_revises_profile_and_lists_only_the_shelf(self):
        item = lambda title: dict(title=title, original_title=None, creator=None, status="finished",
                                  impressions="很长的体会" * 40)
        catalog = {"film": {"items": [item("某电影")]}, "game": {"items": [item("某游戏")]}}
        with TemporaryDirectory() as work:
            mark(work, "某推荐", "like", "好", today="2026-12-07")
            llm = FakeLLM()
            build_recs(catalog, llm, llm, work, workers=1, emit=lambda *_: None, base_profile="原画像")
            self.assertIn("<现有画像>\n原画像", llm.calls[0])
            film = next(c for c in llm.calls[1:] if "某电影" in c)
            self.assertNotIn("某游戏", film)
            self.assertLess(film.count("很长的体会"), 40)
            self.assertIn("<画像>\n修订后的画像", film)
            self.assertEqual(sum("<画像>" in c for c in llm.calls), len(SHELVES))
