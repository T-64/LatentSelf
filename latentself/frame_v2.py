"""P1 review frame v2 (2026-12 spec revision).

Changes from v1 (stratified.py):
- Outputs are the fused (RRF) candidate lists of search(), with no 200-conversation cap.
- The pool also holds the deep vector lists of both embedding models, so model choice is scored on the same frame.
- Strata come from retrieval itself, not from an LLM judge, so the frame needs no GPU:
  bands of the production fused rank (1-50, 51-200, 201-600, 601+) plus pool items outside the output.
  Any fixed stratification keeps Horvitz-Thompson estimates unbiased; it only changes their variance.
- Earlier decisions are reused when an item is drawn again, but are never forced into the sample,
  because a label chosen by an earlier, different design is not a random draw from the new stratum.
"""
from collections import defaultdict
import json
import random

from .backends.embed import TEXT, VL
from .evaluation import evaluation_vector
from .search import DEFAULT_POLICY, VectorIndex, _previews, cached, expansion_key, keyword_routes, search
from .sources import conversation_url
from .stratified import allocate

# Strata are bands of the production (dual) fused rank; relevant conversations concentrate near the top.
BANDS = (("R1", 50), ("R2", 200), ("R3", 600), ("R4", None))   # R5: in the pool but not in the dual output
QUOTAS_V2 = {"R1": 10, "R2": 10, "R3": 8, "R4": 6, "R5": 6}
DEEP = 1500          # deep vector list per model used only to widen the pool
CONFIGS = {
    "dual": dict(DEFAULT_POLICY),
    "vl": {**DEFAULT_POLICY, "text_model": VL, "text_threshold": 0.40},
}


class _Stored:
    """Query vectors come from the review database, so preparing a frame needs no embedding server."""
    def __init__(self, db, model):
        self.db, self.model = db, model

    def embed_texts(self, texts, kind):
        return [evaluation_vector(self.db, self, texts[0])]


def candidate_frame_v2(con, db, rows, *, backends=None, seed=42, llm=None, progress=lambda s: None):
    if db.execute("SELECT 1 FROM review_meta WHERE k='sealed'").fetchone():
        raise ValueError("this review is frozen; use another --review-db for a new frame")
    if len({r["q"] for r in rows}) != len(rows):
        raise ValueError("duplicate evaluation query")
    stored = {m: (backends or {}).get(m) or _Stored(db, m) for m in (TEXT, VL)}
    convs = dict(con.execute("SELECT id,source FROM conversation"))
    membership = con.execute("SELECT conv_id,turn_id FROM turn_conv").fetchall()
    by_turn = defaultdict(set)
    for cid, tid in membership:
        by_turn[tid].add(cid)
    photos = {r[0] for r in con.execute("""SELECT turn_id FROM attachment WHERE path IS NOT NULL
                        AND (mime LIKE 'image/%' OR origin='live_frame')""")}
    all_ids = {r[0] for r in con.execute("SELECT id FROM turn")}
    deep = {"vl-turn": VectorIndex(con, stored[VL], ("turn",), route="text"),
            "text-turn": VectorIndex(con, stored[TEXT], ("turn",), route="text"),
            "vl-image": VectorIndex(con, stored[VL], ("attachment",), route="image")}

    class _Offline:
        model = (llm.model if llm else "qwen3.8-27b")
        def chat(self, *a, **k):
            raise OSError("frame preparation never calls the LLM")

    offline = llm or _Offline()
    configs, predictions, frame = [], [], []
    for number, row in enumerate(rows, 1):
        q = row["q"]
        eligible = photos if row.get("photo") else all_ids
        terms = cached(con, expansion_key(offline, q)) or []
        kinds = defaultdict(set)
        fused_rank = {}
        for name, policy in CONFIGS.items():
            indexes = [VectorIndex(con, stored[policy["text_model"]], ("turn",), route="text"),
                       VectorIndex(con, stored[VL], ("attachment",), route="image")]
            out = search(con, q, mode="fast", images_only=bool(row.get("photo")), terms=terms, llm=offline,
                         indexes=indexes, policy=policy, sort="score", cap=None)
            if any("不可用" in n for n in out["notices"]):
                raise ValueError("; ".join(out["notices"]))
            configs.append((name, policy["text_model"], policy["text_threshold"]))
            for rank, r in enumerate(out["results"], 1):
                predictions.append((q, name, rank, r["conv_id"]))
                kinds[r["conv_id"]]
                if name == "dual":
                    fused_rank[r["conv_id"]] = rank
        # Route families: any keyword list, text-model vectors, VL vectors (turns or images).
        for tids in keyword_routes(con, q, [q, *terms], eligible).values():
            for tid in tids:
                for cid in by_turn.get(tid, ()):
                    kinds[cid].add("keyword")
        for name, idx in deep.items():
            best = idx.scores(q, eligible, evaluation_vector(db, stored[idx.backend.model], q))
            family = "text-vector" if name == "text-turn" else "vl-vector"
            for tid, _ in sorted(best.items(), key=lambda x: (-x[1], x[0]))[:DEEP]:
                for cid in by_turn.get(tid, ()):
                    kinds[cid].add(family)
        for (cid,) in db.execute("SELECT cid FROM decision WHERE q=?", (q,)).fetchall():
            if cid in convs:
                kinds[cid]
        for cid, fams in kinds.items():
            if cid not in convs:
                continue
            rank = fused_rank.get(cid)
            tier = "R5" if rank is None else next(b for b, top in BANDS if top is None or rank <= top)
            frame.append((q, cid, convs[cid], tier, json.dumps(sorted(fams))))
        progress(dict(query=number, pool=sum(1 for f in frame if f[0] == q),
                      tiers={t: sum(1 for f in frame if f[0] == q and f[3] == t) for t in QUOTAS_V2}))
    excerpts = {}
    by_conv = defaultdict(list)
    for cid, tid in membership:
        by_conv[cid].append(tid)
    for q, cid, *_ in frame:
        if cid not in excerpts:
            turns = {t: (1.0, {"keyword"}) for t in by_conv[cid][:8]}
            excerpts[cid] = _previews(con, cid, turns, [], False, {"judge_prompt_chars_omitted": 0})[1]
    with db:
        db.execute("DELETE FROM frame"); db.execute("DELETE FROM prediction"); db.execute("DELETE FROM strategy")
        db.executemany("INSERT OR REPLACE INTO strategy VALUES(?,?,?)", sorted(set(configs)))
        db.executemany("INSERT INTO prediction VALUES(?,?,?,?)", predictions)
        db.executemany("INSERT INTO frame VALUES(?,?,?,?,?,?,?)",
                       [(q, cid, src, tier, routes, excerpts[cid], conversation_url(con, cid))
                        for q, cid, src, tier, routes in frame])
        draw_v2(db, rows, seed)
        db.execute("INSERT INTO review_meta VALUES('sealed',?)", (json.dumps(rows, sort_keys=True),))
        db.execute("INSERT INTO review_meta VALUES('seed',?)", (seed,))
        db.execute("INSERT INTO review_meta VALUES('design','v2')")


def draw_v2(db, queries, seed=42):
    selected = []
    for row in queries:
        q = row["q"]
        for tier, quota in QUOTAS_V2.items():
            groups = defaultdict(list)
            for cid, source in db.execute("SELECT cid,source FROM frame WHERE q=? AND tier=? ORDER BY cid", (q, tier)):
                groups[source].append(cid)
            for source, n in allocate(groups, set(), quota).items():
                rng = random.Random(json.dumps([seed, q, tier, source], ensure_ascii=False))
                selected.extend((q, cid) for cid in rng.sample(groups[source], n))
    random.Random(seed).shuffle(selected)
    db.executemany("INSERT INTO sample VALUES(?,?,?)", [(q, cid, i) for i, (q, cid) in enumerate(selected, 1)])
    # Drop decisions on items that were not drawn; they stay in the previous review database.
    db.execute("DELETE FROM decision WHERE (q,cid) NOT IN (SELECT q,cid FROM sample)")
    db.execute("DELETE FROM delegated_label WHERE (q,cid) NOT IN (SELECT q,cid FROM sample)")


def fast_report(db, rows, *, top=50, bootstrap=1000):
    """Design-weighted fast-mode metrics per configuration on a v2 frame (no model calls)."""
    from .stratified_metrics import cells, estimate
    data = cells(db, rows)
    text = {r["q"] for r in rows if not r.get("photo")}
    out = {}
    for (config,) in db.execute("SELECT config FROM strategy ORDER BY config").fetchall():
        full, head = {}, {}
        for r in rows:
            ranked = [c for (c,) in db.execute("SELECT cid FROM prediction WHERE q=? AND config=? ORDER BY rank",
                                               (r["q"], config))]
            full[r["q"]], head[r["q"]] = set(ranked), set(ranked[:top])
        pick = lambda keep: {k: v for k, v in data.items() if keep(k)}
        candidate = estimate(pick(lambda k: k[0] in text), full, bootstrap=bootstrap)
        shown = estimate(pick(lambda k: k[0] in text), head, bootstrap=0)
        out[config] = dict(
            candidate_recall=candidate["recall"], candidate_precision=candidate["precision"], ci95=candidate["ci95"],
            meets_gate=candidate["recall"] is not None and candidate["recall"] >= .95,
            top=dict(n=top, recall=shown["recall"], precision=shown["precision"]),
            by_source={s: estimate(pick(lambda k, s=s: k[0] in text and k[2] == s), full, bootstrap=0)["recall"]
                       for s in ("gemini", "aistudio")},
            photo_queries={r["q"]: estimate(pick(lambda k, q=r["q"]: k[0] == q), full, bootstrap=0)["recall"]
                           for r in rows if r.get("photo")},
            candidates_per_query=[len(full[r["q"]]) for r in rows],
            missed=len(candidate["missed"]))
    return out


def strict_report(con, db, rows, *, llm, reranker, judge_all=False, progress=lambda s: None):
    """Score every dual candidate with the reranker, calibrate the cascade on labeled items, then judge.

    Thresholds are fitted on the same labels they are evaluated on, so the report says so; the
    held-out check is per-query leave-one-out on the cascade bounds.
    """
    import time
    from itertools import batched
    from .calibration import MeasuredReranker, cascade_bounds
    from .search import _judge
    from .stratified_metrics import cells, estimate
    data = cells(db, rows)
    text = {r["q"] for r in rows if not r.get("photo")}
    gold = {(q, cid): y for (q, _, _), (_, labels) in data.items() for cid, y in labels}
    rr = MeasuredReranker(db, reranker)
    stored = {m: _Stored(db, m) for m in (TEXT, VL)}
    policy = CONFIGS["dual"]
    material, scores, seconds = {}, {}, {}
    for number, row in enumerate(rows, 1):
        q = row["q"]
        terms = cached(con, expansion_key(llm, q)) or []
        indexes = [VectorIndex(con, stored[TEXT], ("turn",), route="text"),
                   VectorIndex(con, stored[VL], ("attachment",), route="image")]
        material[q] = search(con, q, mode="fast", images_only=bool(row.get("photo")), terms=terms, llm=llm,
                             indexes=indexes, policy=policy, evidence_only=True)
        frozen = [c for (c,) in db.execute("SELECT cid FROM prediction WHERE q=? AND config='dual' ORDER BY rank", (q,))]
        if list(material[q]) != frozen:
            raise ValueError("retrieval changed after freezing this frame; prepare a new review")
        start = time.monotonic()
        before = rr.serving_seconds
        ids = list(material[q])
        values = []
        for chunk in batched(ids, 16):
            values.extend(rr.score(q, [material[q][c] for c in chunk]))
        scores[q] = dict(zip(ids, values))
        seconds[q] = {"rerank": rr.serving_seconds - before}
        progress(dict(query=number, candidates=len(ids), rerank_seconds=round(seconds[q]["rerank"], 1)))
    observations = [(scores[q][c], y) for (q, c), y in gold.items() if q in text and c in scores[q]]
    low, high = cascade_bounds(observations)
    options = {"judge": "llm"} if judge_all else {"judge": "cascade", "rerank_low": low, "rerank_high": high}
    predicted, decided_by_llm = {}, {}
    for row in rows:
        q = row["q"]
        start = time.monotonic()
        border = [c for c, v in scores[q].items() if low < v < high]
        decided_by_llm[q] = len(border) if not judge_all else len(scores[q])

        class _Replay:
            model = reranker.model
            def score(self, query, docs):
                lookup = {material[q][c]: scores[q][c] for c in material[q]}
                return [lookup[d] for d in docs]

        verdicts = _judge(con, llm, q, material[q], options, _Replay(), use_cache=True)
        predicted[q] = {c for c, v in verdicts.items() if v["relevant"]}
        seconds[q]["judge"] = time.monotonic() - start
    pick = lambda keep: {k: v for k, v in data.items() if keep(k)}
    pooled = estimate(pick(lambda k: k[0] in text), predicted)
    return dict(policy={**policy, **options}, recall=pooled["recall"], precision=pooled["precision"], ci95=pooled["ci95"],
                meets_gate=bool(pooled["recall"] and pooled["precision"] and pooled["recall"] >= .95 and pooled["precision"] >= .90),
                by_source={s: {k: v for k, v in estimate(pick(lambda k, s=s: k[0] in text and k[2] == s), predicted,
                                                         bootstrap=0).items() if k in ("recall", "precision")}
                           for s in ("gemini", "aistudio")},
                llm_judged=decided_by_llm, seconds=seconds, thresholds_fitted_on_eval_labels=True)
