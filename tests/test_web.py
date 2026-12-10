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

from latentself.web.server import STATIC, Features, conversation, make_handler, memory_pack, memory_packs, search_page, split_terms
from latentself.web.explain import Explainer, peek, search_trace
from latentself.web.sky import Sky, feature_stars, stars, tsne
import numpy as np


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
        asset = next((STATIC/"assets").glob("*.js"))
        self.assertEqual(urlopen(base+"/assets/"+asset.name).headers["Content-Type"],"text/javascript; charset=utf-8")
        for bad in ("/assets/../index.html","/assets/%2e%2e/index.html","/assets/nope.js"):
            with self.assertRaises(HTTPError) as e:
                urlopen(base+bad)
            self.assertEqual(e.exception.code,404)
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

    def add_embeddings(self):
        rng = np.random.default_rng(1)
        for tid in ("t1", "t2", "t3", "t4"):
            vec = rng.normal(size=8).astype(np.float16).tobytes()
            self.con.execute("INSERT INTO embedding VALUES ('turn',?,'Qwen/Qwen3-Embedding-8B',8,'h',?)", (tid, vec))
        self.con.commit()

    def test_sky_places_each_conversation_once_and_caches_the_layout(self):
        self.add_embeddings()
        positions = Sky(self.db, self.root/"web").load()
        self.assertEqual(set(positions), {"own", "paste", "other"})
        self.assertTrue((self.root/"web/sky.json").exists())
        self.assertEqual(Sky(self.db, self.root/"web").load(), positions)  # read back from the cache
        rows = stars(self.con, positions)
        self.assertEqual([r[0] for r in rows], ["other", "own", "paste"])  # oldest first
        self.assertEqual(rows[1][5:], [2, "健康", "膝盖与鞋垫"])
        self.con.executemany("INSERT INTO sae_act VALUES ('r',?,7,?,0,0)", [("t1", 2.0), ("t2", 1.0), ("t3", 9.0)])
        self.con.commit()
        placed = feature_stars(self.con, "r", positions)
        self.assertEqual([c for c, _ in placed[7]["stars"]], ["own"])  # the pasted turn does not count
        self.assertEqual((placed[7]["x"], placed[7]["y"]), tuple(round(v, 4) for v in positions["own"]))

    def test_tsne_keeps_clusters_apart(self):
        rng = np.random.default_rng(0)
        x = np.vstack([rng.normal(0, .1, (20, 10)), rng.normal(3, .1, (20, 10))])
        y = tsne(x, iters=300)
        inside = np.linalg.norm(y[:20]-y[:20].mean(0), axis=1).mean()
        between = np.linalg.norm(y[:20].mean(0)-y[20:].mean(0))
        self.assertGreater(between, 3*inside)

    def test_sky_route_reports_pending_until_the_map_exists(self):
        self.add_embeddings()
        sky = Sky(self.db, self.root/"web")
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.db, self.root/"t", Features(self.db, "none", sky), sky))
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        self.assertTrue(json.load(urlopen(base+"/api/sky"))["pending"])
        sky.load()
        self.assertEqual(len(json.load(urlopen(base+"/api/sky"))["stars"]), 3)


    def test_split_terms_keeps_topic_words_the_user_has_typed(self):
        self.assertIn("德语", split_terms("怎么学德语"))
        self.assertEqual(split_terms("德国 TK 医保"), ["德国", "TK", "医保"])
        self.assertEqual(split_terms("膝盖"), [])
        self.assertEqual(split_terms("我的膝盖疼怎么办", self.con), ["膝盖"])  # 膝盖疼 was never typed

    def test_search_falls_back_to_split_words(self):
        def retrieve(con, query, **kwargs):
            return search(con, query, indexes=[], llm=FakeLLM(lambda m: {}), **{"terms": [], **kwargs})
        page = search_page(self.con, "我的膝盖疼怎么办", retrieve=retrieve)
        self.assertEqual(page["split"], ["膝盖"])
        self.assertIn("own", [r["conv_id"] for r in page["results"]])
        self.assertTrue(next(r for r in page["results"] if r["conv_id"] == "own")["literal"])

    def test_peek_and_search_trace(self):
        found = peek(self.con, "膝盖", self.root/"t")
        self.assertEqual((found["n"], found["ids"]), (2, ["own", "paste"]))
        self.assertEqual([t["conv_id"] for t in found["titles"]], ["own"])
        self.assertEqual([p["topic"] for p in found["packs"]], ["膝盖与运动损伤"])
        self.assertEqual(peek(self.con, "我的膝盖疼怎么办", self.root/"t")["words"], ["膝盖"])
        trace = search_trace(self.con, "膝盖")
        self.assertEqual(trace["routes"]["orig_prompt"]["conversations"], 2)
        self.assertEqual({r["conv_id"] for r in trace["top"]}, {"own", "paste"})
        self.assertAlmostEqual(trace["top"][0]["score"], sum(1/(60+r) for r in trace["top"][0]["ranks"].values()), places=4)

    def test_explain_route_reads_the_database(self):
        self.add_embeddings()
        sky = Sky(self.db, self.root/"web")
        features = Features(self.db, "none", sky)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.db, self.root/"t", features, sky,
                                                                    Explainer(self.db, sky, features, self.root/"t")))
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        self.assertTrue(json.load(urlopen(base+"/api/explain"))["pending"])
        sky.load()
        page = json.load(urlopen(base+"/api/explain"))
        self.assertEqual((page["sources"]["conversations"], page["sources"]["own"], page["sources"]["pasted"]), (3, 3, 1))
        self.assertEqual(page["layout"]["n"], 3)
        self.assertEqual(page["memory"]["n"], 1)  # folders starting with _ are not packs
        sample = json.load(urlopen(base+"/api/explain/sample"))["points"]
        self.assertEqual(len(sample), 3)
        self.assertTrue(all(len(p["p"]) <= 50 for p in sample))
        self.assertEqual(json.load(urlopen(base+"/api/explain/search?q="+quote("膝盖")))["query"], "膝盖")


if __name__ == "__main__":
    unittest.main()


class RecsWebTest(unittest.TestCase):
    def test_recs_page_and_feedback_write(self):
        import tempfile
        from pathlib import Path
        from threading import Thread
        from urllib.request import Request
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work/"catalog.json").write_text(json.dumps({"film": {"overview": "", "items": [dict(
                domain="film", title="潜行者", original_title="Stalker", creator="塔可夫斯基", status="finished",
                dates=[], impressions="慢", quotes=["看完很安静"], sources=["2026-01-01 · c"])]}}))
            (work/"recs-latest.json").write_text(json.dumps(dict(date="2026-12-10", model="m", profile="p", shelves=[
                dict(name="电影与剧集", dropped=[], kept=[dict(title="镜子", original_title=None, creator="塔可夫斯基",
                    year=1975, why="w", evidence=["Stalker"], caveat="c", tier="safe", language="俄语", corrections=[])])])))
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(work/"db", work/"t", None, taste_work=work))
            Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            base = f"http://127.0.0.1:{server.server_port}"
            page = json.load(urlopen(base+"/api/recs"))
            rec = page["shelves"][0]["kept"][0]
            self.assertEqual(rec["met"][0]["quotes"], ["看完很安静"])
            self.assertIsNone(rec["feedback"])
            post = lambda origin, body, kind="application/json": urlopen(Request(base+"/api/recs/feedback", data=body,
                method="POST", headers={"Origin": origin, "Content-Type": kind}))
            with self.assertRaises(HTTPError) as e:
                post("https://evil.example", b'{"title":"x","verdict":"like"}')
            self.assertEqual(e.exception.code, 403)
            with self.assertRaises(HTTPError) as e:
                post(base, b"title=x", "application/x-www-form-urlencoded")
            self.assertEqual(e.exception.code, 403)
            with self.assertRaises(HTTPError) as e:
                post(base, b'{"title":"x","verdict":"nope"}')
            self.assertEqual(e.exception.code, 400)
            post(base, json.dumps({"title": "镜子", "verdict": "want", "note": "冬天看"}).encode())
            self.assertEqual(json.load(urlopen(base+"/api/recs"))["shelves"][0]["kept"][0]["feedback"]["verdict"], "want")
