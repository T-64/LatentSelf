import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from latentself.db import connect
from latentself.evidence import SourceTurn
from latentself.facts import extract,fact_batches,valid_date
from tests.fakes import FakeLLM


class FactExtractTest(unittest.TestCase):
    def test_complete_long_input_and_calendar_date_validation(self):
        text = "abcd"*5000
        batches = list(fact_batches([SourceTurn("t","2024-01-01",text,text)]))
        self.assertEqual(len(batches),3)
        parts = [b[0][1] for b in batches]
        self.assertEqual(parts[0]+"".join(s[119:] for s in parts[1:]),text)
        with self.assertRaises(ValueError):
            valid_date("2021-02-29")

    def test_rejects_non_owner_quotes_and_resumes_extraction(self):
        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp)/"db")
            self.addCleanup(db.close)
            db.execute("INSERT INTO turn (id,source,kind,ts,prompt,snapshot) VALUES ('t','fixture','prompt','2024-02-03','在看 书','s')")
            db.execute("INSERT INTO conversation(id,source) VALUES ('c','fixture')")
            db.execute("INSERT INTO turn_conv VALUES ('t','c',0)")
            item = dict(text="用户在看书。",kind="event",confidence=3,evidence=[dict(turn_id="1",quote="看书")])
            llm = FakeLLM({"facts":[item,{**item,"evidence":[dict(turn_id="1",quote="去跑步")]}]})
            result = extract(db,llm,emit=lambda _:None)
            self.assertEqual((result["candidates"],result["invalid_quotes"],result["invalid_candidates"]),(1,1,1))
            stored = json.loads(db.execute("SELECT candidates FROM fact_source").fetchone()[0])[0]
            self.assertEqual((stored["date_from"],stored["evidence"]),("2024-02-03",{"t":"看 书"}))
            self.assertEqual(extract(db,llm)["skipped"],1)

    def test_concurrent_workers_store_every_result_and_stop_on_outage(self):
        from concurrent.futures import wait
        from threading import Lock
        from unittest.mock import patch
        from latentself.backends import InferenceUnavailable

        class Flaky:
            model = "fake"
            def __init__(self, down_after=None):
                self.calls, self.lock, self.down_after = 0, Lock(), down_after
            def chat(self, messages, **_):
                with self.lock:
                    self.calls += 1
                    if self.down_after is not None and self.calls > self.down_after:
                        raise InferenceUnavailable("quota")
                item = json.loads(messages[-1]["content"])[0]
                return {"facts":[dict(text="用户在看书。",kind="event",date_from=None,date_to=None,confidence=3,
                                      evidence=[dict(turn_id=item["turn_id"],quote="看书")])]}

        with TemporaryDirectory() as tmp:
            db = connect(Path(tmp)/"db")
            self.addCleanup(db.close)
            for i in range(12):
                db.execute("INSERT INTO turn (id,source,kind,ts,prompt,snapshot) VALUES (?,'fixture','prompt','2024-02-03','看书','s')",(f"t{i}",))
                db.execute("INSERT INTO conversation(id,source,first_ts) VALUES (?,'fixture','2024-02-03')",(f"c{i}",))
                db.execute("INSERT INTO turn_conv VALUES (?,?,0)",(f"t{i}",f"c{i}"))
            # A delayed consumer can observe the outage first even with one worker.
            def outage_first(futures):
                wait(futures)
                return iter(sorted(futures,key=lambda f: f.exception() is None))
            with patch("latentself.facts.as_completed",side_effect=outage_first):
                down = extract(db,Flaky(down_after=3),workers=1,emit=lambda _:None)
            self.assertEqual((down["success"],down["interrupted"]),(3,"quota"))
            result = extract(db,Flaky(),workers=4,emit=lambda _:None)
            self.assertEqual((result["success"],result["skipped"],result["candidates"],result["requests"]),(9,3,9,9))
            self.assertEqual(db.execute("SELECT count(*) FROM fact_source").fetchone()[0],12)
