"""Regressions for the PR #1 review: source titles, partial failures, AI Studio grouping, search edge cases."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from latentself.backends.llm import OutputLimitExceeded
from latentself.db import connect
from latentself.digests import SECTIONS, digests
from latentself.evidence import references
from latentself.ingest.aistudio import groups
from latentself.search import _judge, _previews
from latentself.titles import titles
from tests.fakes import FakeLLM


def fixture_db(test):
    tmp = tempfile.TemporaryDirectory()
    test.addCleanup(tmp.cleanup)
    db = connect(Path(tmp.name) / "test.db")
    test.addCleanup(db.close)
    return db, Path(tmp.name)


def add_conversation(db, cid, ts, title=None, prompt="reading", kind="prompt"):
    db.execute("INSERT INTO conversation(id,source,title) VALUES (?,'fixture',?)", (cid, title))
    db.execute("INSERT INTO turn (id,source,kind,ts,prompt,snapshot) VALUES (?,'fixture',?,?,?,'s')", (cid, kind, ts, prompt))
    db.execute("INSERT INTO turn_conv VALUES (?,?,0)", (cid, cid))


class TitleTest(unittest.TestCase):
    def test_source_title_survives_and_generated_title_is_stored_with_the_summary(self):
        db, _ = fixture_db(self)
        add_conversation(db, "studio", "2024-01-01", title="Owner title")
        add_conversation(db, "gemini", "2024-01-02")
        llm = FakeLLM({"title": "生成标题", "summary": "用户在阅读。", "kinds": ["学习"]})
        titles(db, llm, emit=lambda _: None)
        shown = dict(db.execute("SELECT id,title FROM conversation"))
        self.assertEqual(shown, {"studio": "Owner title", "gemini": "生成标题"})
        self.assertEqual({r[0] for r in db.execute("SELECT title FROM conv_summary")}, {"生成标题"})
        # A refreshed summary replaces the generated title it wrote, never the source title.
        db.execute("UPDATE turn SET prompt='changed'")
        llm.reply = {"title": "新标题", "summary": "用户改了。", "kinds": ["学习"]}
        titles(db, llm, emit=lambda _: None)
        self.assertEqual(dict(db.execute("SELECT id,title FROM conversation")), {"studio": "Owner title", "gemini": "新标题"})

    def test_output_limit_retries_with_a_larger_budget(self):
        db, _ = fixture_db(self)
        add_conversation(db, "c", "2024-01-01")
        budgets = []
        class Limited(FakeLLM):
            def chat(self, messages, images=(), json_schema=None, max_tokens=None):
                budgets.append(max_tokens)
                if max_tokens < 1024:
                    raise OutputLimitExceeded()
                return {"title": "标题", "summary": "摘要。", "kinds": ["其他"]}
        result = titles(db, Limited(None), emit=lambda _: None)
        self.assertEqual((result["success"], result["output_limit_retries"], budgets), (1, 1, [512, 1024]))

    def test_existing_database_backfills_the_generated_title(self):
        db, root = fixture_db(self)
        add_conversation(db, "c", "2024-01-01", title="旧生成")
        db.execute("INSERT INTO conv_summary(conv_id,summary,kinds,model,input_hash) VALUES ('c','s','[]','m','h')")
        db.execute("ALTER TABLE conv_summary DROP COLUMN title")
        db.commit()
        db.close()
        again = connect(root / "test.db")
        self.addCleanup(again.close)
        self.assertEqual(again.execute("SELECT title FROM conv_summary").fetchone()[0], "旧生成")


class DigestFailureTest(unittest.TestCase):
    def test_missing_summary_and_failed_month_do_not_stop_other_periods(self):
        db, out = fixture_db(self)
        for cid, ts in (("a", "2024-01-05"), ("b", "2024-02-05"), ("c", "2024-05-05"), ("d", "2024-05-06")):
            add_conversation(db, cid, ts, title="标题")
            if cid != "d":
                db.execute("INSERT INTO conv_summary(conv_id,summary,kinds,model,input_hash) VALUES (?,'摘要','[]','m','h')", (cid,))
        db.commit()
        def answer(messages):
            refs = sorted(references(messages[-1]["content"]))
            if messages[-1]["content"].startswith("2024-02"):
                return {s: [] for s in SECTIONS}  # no supported claims -> ValueError for this month
            return {s: ["记录 " + " ".join(f"[{r}]" for r in refs)] if s == "事件" else [] for s in SECTIONS}
        result = digests(db, FakeLLM(answer), out, period="2024")
        self.assertEqual(result["missing_summaries"], ["d"])
        self.assertEqual([f["period"] for f in result["failures"]], ["2024-02"])
        self.assertEqual(result["blocked"], ["2024-Q1", "2024"])
        self.assertTrue((out / "digests/month/2024-05.md").exists())
        self.assertTrue((out / "digests/quarter/2024-Q2.md").exists())
        self.assertFalse((out / "digests/year/2024.md").exists())


class DigestConvergenceTest(unittest.TestCase):
    def test_verbose_summaries_still_converge(self):
        from latentself.digests import reduce_material
        # One long point per cited source: without a cap every summary is as long as its input.
        def verbose(messages):
            refs = sorted(references(messages[-1]["content"]))
            return {s: [f"要点{'x' * 80} [{r}]" for r in refs] if s == "事件" else [] for s in SECTIONS}
        entries = [(i // 5, "y" * 100 + f" [c:{i}]", {f"c:{i}"}) for i in range(30)]
        stats = dict(intermediate_summaries=0, invalid_citations=0, uncited_points=0)
        body = reduce_material(FakeLLM(verbose), "2024-01", entries, 1000, stats)
        self.assertTrue(references(body))
        self.assertGreater(stats["trimmed_points"], 0)


class StudioGroupingTest(unittest.TestCase):
    def test_leading_model_chunk_joins_the_first_prompt(self):
        messages = [dict(index=0, role="model", text="template reply"), dict(index=1, role="user", text="question"),
                    dict(index=2, role="model", text="answer"), dict(index=3, role="user", text="next")]
        blocks = list(groups(messages))
        self.assertEqual([[m["index"] for m in b] for b in blocks], [[0, 1, 2], [3]])
        self.assertTrue(all(any(m["role"] == "user" for m in b) for b in blocks))


class SearchEdgeTest(unittest.TestCase):
    def test_preview_without_a_dialogue_turn(self):
        db, _ = fixture_db(self)
        add_conversation(db, "c", "2024-01-01", kind="feedback", prompt="note")
        db.execute("INSERT INTO conversation(id,source,first_ts,last_ts,n_turns) VALUES ('x','fixture','','',0) ON CONFLICT DO NOTHING")
        row, evidence = _previews(db, "c", {"c": (1.0, {"keyword"})}, ["note"], False, {"judge_prompt_chars_omitted": 0})
        self.assertEqual(row["first_prompt"], "")

    def test_judge_cache_ignores_retrieval_settings(self):
        db, _ = fixture_db(self)
        llm = FakeLLM(lambda m: {"results": [{"conv_id": "1", "relevant": True, "reason": "r"}]})
        _judge(db, llm, "q", {"c": "excerpt"}, {"text_threshold": 0.2}, None)
        _judge(db, llm, "q", {"c": "excerpt"}, {"text_threshold": 0.3, "text_floor": 10}, None)
        self.assertEqual(len(llm.calls), 1)


class LegacyCalibrateTest(unittest.TestCase):
    def test_v1_report_refuses_to_persist_a_policy(self):
        from latentself.stratified_metrics import report
        db, _ = fixture_db(self)
        with self.assertRaisesRegex(ValueError, "not supported on v1"):
            report(db, sqlite3.connect(":memory:"), [], persist=True)


if __name__ == "__main__":
    unittest.main()
