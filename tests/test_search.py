import json
import tempfile
import unittest
from threading import Barrier
from unittest.mock import patch
from pathlib import Path

from tests.fakes import FakeEmbed,FakeLLM
from latentself.db import connect
from latentself.embed import index
from latentself.ingest.gemini import ingest
from latentself.search import search,VectorIndex


class SearchTest(unittest.TestCase):
    def test_cold_search_overlaps_models_and_reuses_both_responses(self):
        barrier = Barrier(2,timeout=5)
        original_embed = self.embed.embed_texts

        def terms(messages):
            barrier.wait()
            return {"terms":["green"]}

        def vector(texts,kind):
            barrier.wait()
            return original_embed(texts,kind)

        llm = FakeLLM(terms)
        with patch.object(self.embed,"embed_texts",side_effect=vector) as embedding:
            first = search(self.con,"topic",force_expand=True,llm=llm,indexes=[self.idx])
            again = search(self.con,"topic",llm=llm,indexes=[self.idx])
        self.assertEqual(first,again)
        self.assertTrue(first["results"])
        self.assertEqual(len(llm.calls),1)
        embedding.assert_called_once()

    def test_cold_fast_does_not_call_llm(self):
        llm = FakeLLM(lambda _: self.fail("cold fast called the LLM"))
        search(self.con,"unknown",llm=llm,indexes=[self.idx])
        self.assertFalse(llm.calls)

    def test_strict_overlaps_cold_expansion_and_respects_explicit_terms(self):
        rendezvous = Barrier(2, timeout=5)
        original = self.embed.embed_texts
        def expand(messages):
            batch = json.loads(messages[-1]["content"]) if messages[-1]["content"].startswith("{") else None
            if batch and "candidates" in batch:
                return {"results":[dict(conv_id=r["conv_id"],relevant=True,reason="r") for r in batch["candidates"]]}
            rendezvous.wait()
            return {"terms":["green"]}
        def embed(texts,kind):
            rendezvous.wait()
            return original(texts,kind)
        llm = FakeLLM(expand)
        with patch.object(self.embed,"embed_texts",side_effect=embed):
            search(self.con,"topic",mode="strict",llm=llm,indexes=[self.idx],cap=0)
        search(self.con,"another",mode="strict",terms=["green"],force_expand=True,
               llm=llm,indexes=[self.idx],cap=0)
        self.assertEqual(sum("candidates" not in c[0][-1]["content"] for c in llm.calls),1)

    def test_parallel_judgments_keep_batches_separate_and_reuse_committed_rows(self):
        from latentself.search import _judge
        both = Barrier(2,timeout=5)
        def judge(messages):
            batch = json.loads(messages[-1]["content"])["candidates"]
            both.wait()
            return {"results":[dict(conv_id=r["conv_id"],relevant=True,reason=r["excerpt"]) for r in batch]}
        items = {str(i):f"example {i}" for i in range(18)}
        model = FakeLLM(judge)
        with patch.dict("os.environ",LATENTSELF_JUDGE_SLOTS="2"):
            for _ in range(2):
                result = _judge(self.con,model,"topic",items,{},None)
                self.assertEqual({cid:r["reason"] for cid,r in result.items()},items)
        self.assertEqual(len(model.calls),2)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.con = connect(root/"test.db")
        self.addCleanup(self.con.close)
        rows = [{"title":"Prompted green sample " + str(i),"time":f"2020-0{i+1}-01T00:00:00Z",
                 "details":[{"url":"https://gemini.google.com/app/"+cid} for cid in cids]}
                for i,cids in enumerate([["ab","cd"],["ab"],["ef"]])]
        (root/"MyActivity.json").write_text(json.dumps(rows))
        ingest(self.con,root)
        self.embed = FakeEmbed()
        index(self.con,self.embed,emit=lambda _:None)
        self.idx = VectorIndex(self.con,self.embed,("turn",))

    def run_search(self,query="green",**kwargs):
        return search(self.con,query,terms=[],indexes=[self.idx],sort="score",**kwargs)

    def test_strict_judges_every_candidate_not_only_the_shown_ones(self):
        seen = []
        def judge(messages):
            batch = json.loads(messages[-1]["content"])["candidates"]
            seen.extend(r["conv_id"] for r in batch)
            return {"results":[dict(conv_id=r["conv_id"],relevant=True,reason="r") for r in batch]}
        out = self.run_search(mode="strict",llm=FakeLLM(judge),cap=1)
        self.assertEqual(len(seen),3)
        self.assertEqual(len(out["results"]),1)
        self.assertEqual(out["counts"]["conversations_omitted"],2)

    def test_union_shared_turns_filters_and_counted_cap(self):
        out = self.run_search(top_k=1,cap=2)
        self.assertEqual(len(out["results"]),2)
        self.assertEqual(out["counts"]["conversations_omitted"],1)
        self.assertEqual(out["counts"]["vector_turns_omitted"],2)
        full = self.run_search(top_k=0)
        self.assertEqual(full["results"][0]["conv_id"],"ab")
        self.assertEqual(full["results"][0]["hits"],2)
        # Reciprocal rank fusion: tied keyword hits share rank 1 in both original-word routes.
        self.assertAlmostEqual(full["results"][0]["score"],2/61)
        self.assertEqual(full["counts"]["candidates"],3)
        self.assertEqual([r["conv_id"] for r in self.run_search(since="2020-02",until="2020-02")["results"]],["ab"])
        self.assertEqual(self.run_search(images_only=True)["results"],[])

    def test_repeated_query_uses_exact_cached_vector_across_index_reloads(self):
        before = self.run_search()
        self.idx = VectorIndex(self.con,self.embed,("turn",))
        def offline(*args,**kwargs):
            raise ConnectionError("offline")
        self.embed.embed_texts = offline
        after = self.run_search()
        self.assertEqual(before,after)
        self.assertEqual(self.con.execute("SELECT count(*) FROM search_cache WHERE kind='query_vector'").fetchone()[0],1)
        self.assertTrue(any("仅关键词" in s for s in self.run_search("uncached")["notices"]))

    def test_judgments_are_cached_and_invalidate_on_evidence_change(self):
        def judge(messages):
            candidates = json.loads(messages[-1]["content"])["candidates"]
            self.assertTrue(all(c["conv_id"].isdecimal() for c in candidates))
            return {"results":[{"conv_id":c["conv_id"],"relevant":any(s in c["excerpt"] for s in
                               ("sample 1","sample 2","changed green")),"reason":"fixture"} for c in reversed(candidates)]}
        llm = FakeLLM(judge)
        for _ in range(2):
            out = self.run_search(mode="strict",llm=llm)
            self.assertEqual({r["conv_id"] for r in out["results"]},{"ab","ef"})
        self.assertEqual(len(llm.calls),1)
        self.con.execute("UPDATE turn SET prompt='changed green' WHERE ts LIKE '2020-02%'")
        self.run_search(mode="strict",llm=llm)
        self.assertEqual(len(llm.calls),2)

    def test_unavailable_backend_returns_labeled_keyword_results(self):
        def unavailable(*args,**kwargs):
            raise ConnectionError("offline")
        self.embed.embed_texts = unavailable
        out = self.run_search(mode="strict",llm=FakeLLM(unavailable))
        self.assertEqual(out["mode"],"unjudged")
        self.assertTrue(any("仅关键词" in n for n in out["notices"]))
        self.assertEqual(len(out["results"]),3)

    def test_incomplete_batch_retries_only_unresolved_id(self):
        calls = []
        def judge(messages):
            candidates = json.loads(messages[-1]["content"])["candidates"]
            ids = [c["conv_id"] for c in candidates]
            calls.append([c["excerpt"] for c in candidates])
            if len(ids)>1:
                ids = ids[:-1]
            return {"results":[{"conv_id":cid,"relevant":True,"reason":"fixture"} for cid in ids]}
        out = self.run_search(mode="strict",llm=FakeLLM(judge))
        self.assertEqual(len(out["results"]),3)
        self.assertEqual(calls[1:],[calls[0][-1:]])


class FuseTest(unittest.TestCase):
    def test_rank_fusion_ignores_score_scales_and_shares_tied_ranks(self):
        from latentself.search import fuse
        members = [("a","t1"),("b","t2"),("c","t3"),("c","t4")]
        # The image route uses a much larger cosine scale; only ranks may matter.
        ranked,groups = fuse({"text":{"t1":0.30,"t2":0.10},"image":{"t3":0.90,"t2":0.80},
                              "orig_prompt":{"t1":1.0,"t4":1.0}},members,k=60)
        scores = dict((cid,v) for v,cid in ranked)
        self.assertAlmostEqual(scores["a"],1/61+1/61)          # text rank 1 + keyword tie rank 1
        self.assertAlmostEqual(scores["b"],1/62+1/62)          # text rank 2 + image rank 2
        self.assertAlmostEqual(scores["c"],1/61+1/61)          # image rank 1 + keyword tie rank 1
        self.assertEqual(groups["c"]["t3"][1],{"semantic"})
        self.assertEqual(groups["c"]["t4"][1],{"keyword"})
