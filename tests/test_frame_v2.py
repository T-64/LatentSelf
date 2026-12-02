import json
import tempfile
import unittest
from pathlib import Path

from latentself.frame_v2 import QUOTAS_V2, draw_v2, fast_report
from latentself.stratified import open_review


class FrameV2Test(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = open_review(Path(tmp.name)/"review.sqlite3")
        self.addCleanup(self.db.close)
        self.rows = [{"q":"topic"}]
        frame = []
        for i in range(60):
            tier = "R1" if i < 20 else ("R2" if i < 40 else "R5")
            frame.append(("topic",f"c{i:02d}","gemini" if i % 4 else "aistudio",tier,"[]","x","u"))
        with self.db:
            self.db.executemany("INSERT INTO frame VALUES(?,?,?,?,?,?,?)",frame)
            # A decision from an earlier design must not be forced into the sample.
            self.db.execute("INSERT INTO decision VALUES('topic','c59','y')")
            draw_v2(self.db,self.rows,seed=7)
            self.db.execute("INSERT INTO review_meta VALUES('sealed',?)",(json.dumps(self.rows,sort_keys=True),))
            self.db.execute("INSERT INTO strategy VALUES('dual','m',0.2)")
            self.db.executemany("INSERT INTO prediction VALUES('topic','dual',?,?)",[(i+1,f"c{i:02d}") for i in range(40)])

    def test_draw_respects_band_quotas_and_does_not_force_old_labels(self):
        drawn = dict(self.db.execute("SELECT f.tier,count(*) FROM sample s JOIN frame f USING(q,cid) GROUP BY f.tier"))
        self.assertEqual(drawn,{"R1":QUOTAS_V2["R1"],"R2":QUOTAS_V2["R2"],"R5":QUOTAS_V2["R5"]})
        kept = self.db.execute("SELECT count(*) FROM decision").fetchone()[0]
        in_sample = self.db.execute("SELECT count(*) FROM sample WHERE cid='c59'").fetchone()[0]
        self.assertEqual(kept,in_sample)

    def test_fast_report_counts_relevant_items_outside_the_output_as_misses(self):
        with self.db:
            for (cid,) in self.db.execute("SELECT cid FROM sample").fetchall():
                relevant = cid in ("c00","c41") or cid > "c40"
                self.db.execute("INSERT OR REPLACE INTO decision VALUES('topic',?,?)",(cid,"y" if relevant else "n"))
        report = fast_report(self.db,self.rows,top=10,bootstrap=0)["dual"]
        self.assertLess(report["candidate_recall"],1.0)
        self.assertFalse(report["meets_gate"])
        self.assertEqual(report["candidates_per_query"],[40])


if __name__ == "__main__":
    unittest.main()
