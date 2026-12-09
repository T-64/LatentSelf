"""Data for the live search preview and the 'how this was made' page. Every number here is read from the database."""
from collections import Counter
from math import sqrt
from pathlib import Path

import numpy as np

from .server import kinds, memory_packs, split_terms


def peek(con, query, memory_root, features=None, limit=3000):
    """What a query would light up, cheap enough to run on every keystroke: conversations whose prompts,
    titles or summaries contain it, plus titles, memory packs and features to jump to."""
    words = [query]
    ids = conversations_saying(con, query, limit)
    if len(ids) < 8 and (terms := split_terms(query, con)):
        words = [query, *terms[:4]] if ids else terms[:4]
        for t in terms[:4]:
            ids |= conversations_saying(con, t, limit)
    titles = [dict(r) for r in con.execute("""SELECT s.conv_id,s.title,c.last_ts FROM conv_summary s
        JOIN conversation c ON c.id=s.conv_id WHERE instr(s.title,?)>0 ORDER BY c.last_ts DESC LIMIT 5""", (query,))]
    packs = [dict(topic=p["topic"], hits=p["hits"]) for p in memory_packs(memory_root, query)[:3]]
    feats = []
    if features is not None and features._listing is not None:
        q = query.lower()
        feats = [dict(feature=f["feature"], label=f["label"]) for f in features._listing["features"]
                 if q in f["label"].lower()][:4]
    return dict(query=query, words=words, n=len(ids), ids=sorted(ids)[:limit], titles=titles, packs=packs, features=feats)


def conversations_saying(con, word, limit):
    rows = con.execute("""SELECT DISTINCT tc.conv_id FROM turn t JOIN turn_conv tc ON tc.turn_id=t.id
        WHERE instr(t.prompt,?)>0 LIMIT ?""", (word, limit))
    found = {r[0] for r in rows}
    found.update(r[0] for r in con.execute(
        "SELECT conv_id FROM conv_summary WHERE instr(title,?)>0 OR instr(summary,?)>0", (word, word)))
    return found


def histogram(values, edges):
    counts = [0]*(len(edges)-1)
    for v in values:
        for i in range(len(edges)-1):
            if edges[i] <= v < edges[i+1] or (i == len(edges)-2 and v == edges[-1]):
                counts[i] += 1
                break
    return counts


class Explainer:
    """Computes the page once (a few seconds: vectors, PCA) and keeps it."""
    def __init__(self, db_path, sky, features, memory_root):
        self.db_path, self.sky, self.features, self.memory_root = db_path, sky, features, memory_root
        self._vectors = None
        self._page = None

    def vectors(self, con):
        """Conversation vectors, their PCA scores and the variance each component explains."""
        if self._vectors is None:
            from .sky import conversation_vectors
            ids, x = conversation_vectors(con)
            centred = x-x.mean(0)
            u, s, _ = np.linalg.svd(centred, full_matrices=False)
            variance = s**2/np.sum(s**2)
            self._vectors = dict(ids=ids, index={c: i for i, c in enumerate(ids)}, x=x.astype(np.float16),
                                 pca=(u[:, :50]*s[:50]).astype(np.float32), variance=variance[:50].tolist())
        return self._vectors

    def page(self, con):
        if self._page is None:
            self._page = self.build(con)
        return self._page

    def build(self, con):
        run = self.features.run
        out = {}
        # 1. sources
        conv = con.execute("SELECT count(*) n,min(first_ts) a,max(last_ts) b FROM conversation WHERE first_ts!=''").fetchone()
        turn = con.execute("SELECT count(*) n,sum(is_paste=0) own,sum(is_paste=1) paste FROM turn").fetchone()
        out["sources"] = dict(
            conversations=conv["n"], first=conv["a"], last=conv["b"],
            by_source=dict(con.execute("SELECT source,count(*) FROM conversation GROUP BY 1").fetchall()),
            turns=turn["n"], own=turn["own"], pasted=turn["paste"],
            turn_kinds=dict(con.execute("SELECT kind,count(*) FROM turn GROUP BY 1 ORDER BY 2 DESC").fetchall()),
            answers=con.execute("SELECT count(*) FROM answer").fetchone()[0],
            attachments=con.execute("SELECT count(*) FROM attachment").fetchone()[0],
            episodes=con.execute("SELECT count(*) FROM episode").fetchone()[0],
            months=[dict(m=m, own=o, paste=p) for m, o, p in con.execute("""SELECT substr(ts,1,7) m,sum(is_paste=0),sum(is_paste=1)
                FROM turn WHERE ts!='' GROUP BY m ORDER BY m""")])
        lengths = sorted(len(r[0]) for r in con.execute("SELECT prompt FROM turn WHERE is_paste=0 AND prompt!=''"))
        out["sources"]["own_length"] = dict(median=lengths[len(lengths)//2], p90=lengths[int(len(lengths)*.9)]) if lengths else {}
        # 2. one example turn, followed through every step
        vec = self.vectors(con)
        example = con.execute("""SELECT t.id,t.ts,t.prompt,tc.conv_id,e.vec,e.dim FROM turn t JOIN turn_conv tc ON tc.turn_id=t.id
            JOIN embedding e ON e.item_id=t.id AND e.item_kind='turn' AND e.model='Qwen/Qwen3-Embedding-8B'
            JOIN conv_summary s ON s.conv_id=tc.conv_id
            WHERE t.is_paste=0 AND length(t.prompt) BETWEEN 14 AND 48 AND s.kinds NOT LIKE '%其他%'
            ORDER BY t.ts DESC LIMIT 1""").fetchone()
        if example:
            v = np.frombuffer(example["vec"], dtype=np.float16).astype(np.float32)
            summary = con.execute("SELECT title,summary,kinds FROM conv_summary WHERE conv_id=?", (example["conv_id"],)).fetchone()
            near = []
            if example["conv_id"] in vec["index"]:
                x = vec["x"].astype(np.float32)
                me = x[vec["index"][example["conv_id"]]]
                sims = x@me
                order = np.argsort(-sims)[1:6]
                titles = dict(con.execute(f"SELECT conv_id,title FROM conv_summary WHERE conv_id IN ({','.join('?'*len(order))})",
                                          [vec["ids"][i] for i in order]).fetchall())
                near = [dict(conv_id=vec["ids"][i], title=titles.get(vec["ids"][i], ""), sim=round(float(sims[i]), 3)) for i in order]
                far = int(np.argmin(sims))
                near.append(dict(conv_id=vec["ids"][far], title=con.execute("SELECT title FROM conv_summary WHERE conv_id=?",
                                 (vec["ids"][far],)).fetchone()[0], sim=round(float(sims[far]), 3), farthest=True))
            out["example"] = dict(turn_id=example["id"], ts=example["ts"], prompt=example["prompt"], conv_id=example["conv_id"],
                                  title=summary["title"], summary=summary["summary"], kinds=kinds(summary["kinds"]),
                                  dim=example["dim"], vector=[round(float(a), 4) for a in v], norm=round(float(np.linalg.norm(v)), 4),
                                  neighbours=near)
        # 3. summaries
        kind_counts = Counter(k for (value,) in con.execute("SELECT kinds FROM conv_summary") for k in kinds(value))
        out["summaries"] = dict(n=con.execute("SELECT count(*) FROM conv_summary").fetchone()[0],
                                models=dict(con.execute("SELECT model,count(*) FROM conv_summary GROUP BY 1").fetchall()),
                                kinds=kind_counts.most_common())
        # 4. embeddings and layout
        out["embeddings"] = [dict(kind=k, model=m, dim=d, n=n) for k, m, d, n in con.execute(
            "SELECT item_kind,model,dim,count(*) FROM embedding GROUP BY 1,2,3 ORDER BY 4 DESC")]
        out["layout"] = dict(n=len(vec["ids"]), variance=[round(v, 5) for v in vec["variance"]],
                             perplexity=30, iterations=750, early=250, exaggeration=12)
        # 5. SAE features
        spec = con.execute("SELECT * FROM sae_run WHERE id=?", (run,)).fetchone()
        units = con.execute("SELECT count(*) FROM sae_unit WHERE run_id=?", (run,)).fetchone()[0]
        acts = con.execute("SELECT count(*) FROM sae_act WHERE run_id=?", (run,)).fetchone()[0]
        base_run = run.replace("turn_self", "baseline")
        baseline = con.execute("SELECT count(*),min(source) FROM baseline_unit").fetchone()
        feats = con.execute("""SELECT count(*) n,sum(label IS NOT NULL) labelled,sum(enrich_z>3) enriched,sum(enrich_z<-3) depleted
            FROM feature WHERE run_id=?""", (run,)).fetchone()
        from ..interp.dashboard import detection_scores
        scores = detection_scores(con, run)
        values = [s for s, _ in scores.values() if s is not None]
        zs = [r[0] for r in con.execute("SELECT enrich_z FROM feature WHERE run_id=? AND label IS NOT NULL", (run,))]
        layers = [dict(id=r["id"], layer=r["layer"], formula=r["notes"]) for r in con.execute(
            "SELECT id,layer,notes FROM sae_run WHERE id LIKE 'exp-%' ORDER BY layer,id")]
        out["sae"] = dict(run=run, reader=spec["reader"] if spec else None, layer=spec["layer"] if spec else None,
                          sae_repo=spec["sae_repo"] if spec else None, width=spec["width"] if spec else None,
                          topk=spec["topk"] if spec else None, units=units, activations=acts,
                          baseline=dict(n=baseline[0], source=baseline[1],
                                        units=con.execute("SELECT count(*) FROM sae_unit WHERE run_id=?", (base_run,)).fetchone()[0]),
                          features=dict(feats), layers_tried=sorted({r["layer"] for r in layers}),
                          score_edges=[.3, .4, .5, .6, .65, .7, .8, .9, 1.0],
                          score_hist=histogram(values, [.3, .4, .5, .6, .65, .7, .8, .9, 1.0001]),
                          methods=Counter(m for _, m in scores.values()),
                          z_edges=[-10, -3, 0, 3, 5, 10, 20, 40, 1000],
                          z_hist=histogram(zs, [-1000, -3, 0, 3, 5, 10, 20, 40, 1000]))
        out["sae"]["walk"] = self.walk(con, run, scores, units, baseline[0])
        # 6. memory
        packs = memory_packs(self.memory_root)
        out["memory"] = dict(n=len(packs), chars=sum(p["chars"] for p in packs), largest=packs and max(packs, key=lambda p: p["chars"])["topic"])
        return out

    def walk(self, con, run, scores, n_self, n_base):
        """One feature followed from activations to its name and its test."""
        rows = con.execute("""SELECT feature,label,label_note,freq_self,freq_base,enrich_logodds,enrich_z FROM feature
            WHERE run_id=? AND label IS NOT NULL AND enrich_z>8 ORDER BY enrich_z DESC LIMIT 200""", (run,)).fetchall()
        best = next((r for r in rows if (scores.get(r["feature"]) or (0,))[0] and scores[r["feature"]][0] >= .9), rows[0] if rows else None)
        if best is None:
            return None
        from ..analysis.report import search_feature
        hits = [h for h in search_feature(con, run, best["feature"]) if h["prompt"]]
        detection = con.execute("""SELECT evaluation,truth_bits,prediction_bits FROM feature_detection WHERE run_id=? AND feature=?
            ORDER BY evaluation='single-probability-v1@0.15' DESC LIMIT 1""", (run, best["feature"])).fetchone()
        p1, p2 = best["freq_self"], best["freq_base"]
        pooled = (p1*n_self+p2*n_base)/(n_self+n_base) if n_self and n_base else 0
        se = sqrt(pooled*(1-pooled)*(1/n_self+1/n_base)) if pooled and n_self and n_base else 0
        return dict(dict(best), score=(scores.get(best["feature"]) or (None, None))[0],
                    method=(scores.get(best["feature"]) or (None, None))[1], n_self=n_self, n_base=n_base,
                    pooled=pooled, se=se, z_check=(p1-p2)/se if se else None,
                    samples=[dict(text=h["prompt"][:160], act=round(h["act"], 2), ts=h["ts"]) for h in hits[:4]],
                    detection=dict(detection) if detection else None)

    def sample(self, con, n=360):
        """An evenly spaced sample of conversations in the 50-dimensional PCA space, for the in-browser t-SNE."""
        vec = self.vectors(con)
        positions = self.sky.get() or {}
        ids = vec["ids"]
        meta = {r[0]: (r[1], kinds(r[2])) for r in con.execute("SELECT conv_id,title,kinds FROM conv_summary")}
        step = max(1, len(ids)//n)
        rows = []
        for i in range(0, len(ids), step)[:n]:
            cid = ids[i]
            title, ks = meta.get(cid, ("", []))
            named = [k for k in ks if k != "其他"]
            rows.append(dict(id=cid, title=title, kind=named[0] if named else "其他",
                             xy=positions.get(cid), p=[round(float(v), 3) for v in vec["pca"][i][:50]]))
        return dict(points=rows)


def search_trace(con, query, k=60):
    """The keyword half of search, step by step: which lists a conversation enters, at what rank, and what that adds."""
    from ..search import keyword_routes
    terms = split_terms(query, con)
    eligible = {r[0] for r in con.execute("SELECT id FROM turn")}
    routes = keyword_routes(con, query, [query, *terms], eligible)
    members = con.execute("SELECT conv_id,turn_id FROM turn_conv").fetchall()
    by_turn = {}
    for cid, tid in members:
        by_turn.setdefault(tid, set()).add(cid)
    table, fused = {}, Counter()
    for name, scores in routes.items():
        best, count = {}, Counter()
        for tid, score in scores.items():
            for cid in by_turn.get(tid, ()):
                best[cid] = max(score, best.get(cid, 0))
                count[cid] += 1
        # Ordinal ranks; equal scores are broken by how many turns of the conversation matched.
        ordered = sorted(best, key=lambda c: (-best[c], -count[c], c))
        table[name] = dict(turns=len(scores), conversations=len(best))
        for rank, cid in enumerate(ordered, 1):
            fused[cid] += 1/(k+rank)
            table.setdefault("_ranks", {}).setdefault(cid, {})[name] = rank
    ranks = table.pop("_ranks", {})
    top = fused.most_common(8)
    titles = dict(con.execute(f"SELECT conv_id,title FROM conv_summary WHERE conv_id IN ({','.join('?'*len(top)) or 'NULL'})",
                              [c for c, _ in top]).fetchall())
    return dict(query=query, terms=terms, k=k, routes=table,
                top=[dict(conv_id=c, title=titles.get(c, ""), score=round(s, 5), ranks=ranks.get(c, {})) for c, s in top])
