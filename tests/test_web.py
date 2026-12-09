import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from http.server import ThreadingHTTPServer
import unittest
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

from tests.fakes import FakeLLM
from latentself.db import connect
from latentself.search import search
from latentself.web.server import Features, conversation, make_handler, memory_pack, memory_packs, search_page


def seed(con):
    rows = [  # conv, turn, ts, prompt, pasted, answer html
        ("own", "t1", "2026-11-02T09:00:00Z", "我的膝盖走路会疼", 0, "<p>先看<strong>骨科</strong><script>x()</script></p>"),
        ("own", "t2", "2026-11-20T09:00:00Z", "鞋垫要一直穿吗", 0, "<p>不用一直穿</p>"),
        ("paste", "t3", "2026-12-01T09:00:00Z", "一段别人写的文章，里面提到膝盖", 1, "<p>好的</p>"),
        ("other", "t4", "2026-05-01T09:00:00Z", "德语怎么学", 0, "<p>多听</p>"),
    ]
    for cid, tid, ts, prompt, pasted, html in rows:
        con.execute("INSERT OR IGNORE INTO conversation VALUES (?,'gemini',?,?,0,'')", (cid, ts, ts))
        con.execute("UPDATE conversation SET last_ts=max(last_ts,?),n_turns=n_turns+1 WHERE id=?", (ts, cid))
        con.execute("INSERT INTO turn VALUES (?,'gemini','prompt',?,?,'s',?)", (tid, ts, prompt, pasted))
        con.execute("INSERT INTO turn_conv VALUES (?,?,0)", (tid, cid))
        con.execute("INSERT INTO answer VALUES (?,0,?,?)", (tid, html, html.replace("<p>", "").replace("</p>", "")))
        con.execute("INSERT INTO fts_turn(turn_id,prompt,extra,answer) VALUES (?,?,'',?)", (tid, prompt, html))
    con.execute("""INSERT INTO conv_summary(conv_id,summary,kinds,model,input_hash,created_at,title)
        VALUES ('own','用户咨询膝盖和鞋垫','["健康"]','m','h','now','膝盖与鞋垫')""")
    con.commit()


class WebTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root/"ls.db"
        self.con = connect(self.db)
        self.addCleanup(self.con.close)
        seed(self.con)
        (self.root/"t/膝盖与运动损伤").mkdir(parents=True)
        (self.root/"t/膝盖与运动损伤/MEMORY.md").write_text("# 膝盖\n- 保守治疗\n- 2026-11-20：鞋垫日常穿")
        (self.root/"t/_LatentSelf").mkdir()
        (self.root/"t/_LatentSelf/MEMORY.md").write_text("膝盖 internal")

    def retrieve(self, con, query, **kwargs):
        return search(con, query, terms=[], indexes=[], llm=FakeLLM(lambda m: {}), **kwargs)

    def test_own_only_skips_pasted_turns_and_answers(self):
        everything = {r["conv_id"] for r in self.retrieve(self.con, "膝盖")["results"]}
        own = {r["conv_id"] for r in self.retrieve(self.con, "膝盖", own_only=True)["results"]}
        self.assertEqual(everything, {"own", "paste"})
        self.assertEqual(own, {"own"})
        self.assertEqual(self.retrieve(self.con, "骨科", own_only=True)["results"], [])

    def test_search_page_labels_paste_and_sorts_by_last_message(self):
        page = search_page(self.con, "膝盖", sort="time", retrieve=self.retrieve)
        self.assertEqual([r["conv_id"] for r in page["results"]], ["paste", "own"])
        own = page["results"][1]
        self.assertEqual((own["title"], own["kinds"]), ("膝盖与鞋垫", ["健康"]))
        self.assertFalse(own["snippets"][0]["pasted"])
        self.assertTrue(page["results"][0]["snippets"][0]["pasted"])
        ranked = search_page(self.con, "膝盖", retrieve=self.retrieve)
        self.assertEqual(ranked["results"][0]["conv_id"], "own")  # a pasted-only match is demoted

    def test_conversation_keeps_order_and_raw_html_for_the_page_to_sanitize(self):
        c = conversation(self.con, "own")
        self.assertEqual([t["prompt"] for t in c["turns"]], ["我的膝盖走路会疼", "鞋垫要一直穿吗"])
        self.assertIn("<strong>骨科</strong>", c["turns"][0]["html"])
        self.assertEqual(c["url"], "https://gemini.google.com/app/own")
        with self.assertRaises(KeyError):
            conversation(self.con, "missing")

    def test_memory_packs_match_by_topic_and_refuse_other_paths(self):
        packs = memory_packs(self.root/"t", "膝盖")
        self.assertEqual([p["topic"] for p in packs], ["膝盖与运动损伤"])
        self.assertIn("鞋垫日常穿", packs[0]["excerpt"])
        self.assertEqual(memory_packs(self.root/"t", "德语"), [])
        for bad in ("../t/膝盖与运动损伤", "_LatentSelf/../膝盖与运动损伤", "nope"):
            with self.assertRaises(KeyError):
                memory_pack(self.root/"t", bad)

    def test_http_routes(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.db, self.root/"t", Features(self.db, "none")))
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        self.assertIn(b"LatentSelf", urlopen(base+"/").read())
        overview = json.load(urlopen(base+"/api/overview"))
        self.assertEqual((overview["conversations"], overview["turns"], overview["own_turns"]), (3, 4, 3))
        pack = json.load(urlopen(base+"/api/memory?topic="+quote("膝盖与运动损伤")))
        self.assertIn("保守治疗", pack["text"])
        browse = json.load(urlopen(base+"/api/browse?kind="+quote("健康")))
        self.assertEqual([r["conv_id"] for r in browse["results"]], ["own"])
        from urllib.request import Request
        with self.assertRaises(HTTPError) as caught:
            urlopen(Request(base+"/api/overview", headers={"Host": "evil.example"}))
        self.assertEqual(caught.exception.code, 403)
        for path, code in (("/api/conversation?id=missing", 404), ("/api/search?q=", 400), ("/etc/passwd", 404)):
            with self.assertRaises(HTTPError) as caught:
                urlopen(base+path)
            self.assertEqual(caught.exception.code, code)


if __name__ == "__main__":
    unittest.main()
