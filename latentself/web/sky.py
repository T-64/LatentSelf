"""Star map for the web app: one star per conversation, placed by meaning, and features drawn over it.

Positions come from the stored turn embeddings: each conversation is the mean of its turns, reduced with PCA and
laid out with t-SNE (numpy only, exact; a few thousand points take about 20 seconds). The layout is cached next to
the database and recomputed only when the set of conversations changes.
"""
import hashlib
import json
from pathlib import Path
import threading

import numpy as np

MODEL = "Qwen/Qwen3-Embedding-8B"


def conversation_vectors(con, model=MODEL):
    sums, counts = {}, {}
    for cid, blob in con.execute("""SELECT tc.conv_id,e.vec FROM embedding e JOIN turn_conv tc ON tc.turn_id=e.item_id
            WHERE e.item_kind='turn' AND e.model=?""", (model,)):
        v = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
        v /= np.linalg.norm(v)+1e-9
        if cid in sums:
            sums[cid] += v
            counts[cid] += 1
        else:
            sums[cid], counts[cid] = v.copy(), 1
    ids = sorted(sums)
    if not ids:
        return ids, np.zeros((0, 0), np.float32)
    x = np.stack([sums[i] for i in ids])
    return ids, x/np.linalg.norm(x, axis=1, keepdims=True)


def affinities(x, perplexity):
    n = len(x)
    sq = np.square(x).sum(1)
    dist = np.maximum(sq[:, None]+sq[None, :]-2*x@x.T, 0)
    p = np.zeros((n, n))
    target = np.log(perplexity)
    for i in range(n):
        d = np.delete(dist[i], i)
        d = d-d.min()
        lo, hi, beta = 0.0, np.inf, 1.0
        for _ in range(60):
            row = np.exp(-d*beta)
            total = row.sum()
            entropy = np.log(total)+beta*(row*d).sum()/total
            if abs(entropy-target) < 1e-4:
                break
            if entropy > target:
                lo, beta = beta, beta*2 if hi == np.inf else (beta+hi)/2
            else:
                hi, beta = beta, (beta+lo)/2
        p[i] = np.insert(row/total, i, 0)
    p = (p+p.T)/(2*n)
    return np.maximum(p, 1e-12)


def tsne(x, *, perplexity=30, iters=750, seed=0):
    n = len(x)
    p = affinities(x, min(perplexity, max(2, (n-1)/3)))
    y = np.random.default_rng(seed).normal(0, 1e-4, (n, 2))
    velocity, gains = np.zeros_like(y), np.ones_like(y)
    rate = max(50, n/12)
    for it in range(iters):
        early = it < 250
        sq = np.square(y).sum(1)
        kernel = 1/(1+sq[:, None]+sq[None, :]-2*y@y.T)
        np.fill_diagonal(kernel, 0)
        q = np.maximum(kernel/kernel.sum(), 1e-12)
        w = ((12 if early else 1)*p-q)*kernel
        grad = 4*((np.diag(w.sum(1))-w)@y)
        gains = np.maximum(np.where(np.sign(grad) != np.sign(velocity), gains+.2, gains*.8), .01)
        velocity = (.5 if early else .8)*velocity-rate*gains*grad
        y += velocity
        y -= y.mean(0)
    return y


def layout(x):
    """2-D positions in [-1, 1], aspect kept."""
    n = len(x)
    if n == 0:
        return np.zeros((0, 2))
    if n < 6:
        angle = np.linspace(0, 2*np.pi, n, endpoint=False)
        return np.stack([np.cos(angle), np.sin(angle)], 1)*.6
    centred = x-x.mean(0)
    u, s, _ = np.linalg.svd(centred, full_matrices=False)
    y = tsne(u[:, :50]*s[:50])
    y -= (y.max(0)+y.min(0))/2
    return y/np.abs(y).max()


class Sky:
    """Computes or loads the layout once, in the background; `get` returns None until it is ready."""
    def __init__(self, db_path, cache_dir):
        self.db_path, self.cache = Path(db_path), Path(cache_dir)/"sky.json"
        self.lock = threading.Lock()
        self.positions = None
        self.error = None

    def load(self):
        from ..read_api import readonly
        with self.lock:
            if self.positions is not None:
                return self.positions
            try:
                con = readonly(self.db_path)
                ids, x = conversation_vectors(con)
                con.close()
                key = hashlib.sha1("\n".join(ids).encode()).hexdigest()
                if self.cache.exists():
                    saved = json.loads(self.cache.read_text())
                    if saved.get("key") == key:
                        self.positions = {i: tuple(p) for i, p in zip(saved["ids"], saved["xy"])}
                        return self.positions
                xy = np.round(layout(x), 5).tolist()
                self.cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.cache.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(key=key, model=MODEL, ids=ids, xy=xy)))
                tmp.replace(self.cache)
                self.positions = {i: tuple(p) for i, p in zip(ids, xy)}
            except Exception as e:  # surfaced to the page instead of killing the thread silently
                self.error = repr(e)
                raise
            return self.positions

    def get(self):
        return self.positions


def primary_kind(kinds):
    named = [k for k in kinds if k != "其他"]
    return named[0] if named else "其他"


def stars(con, positions):
    """Every placed conversation, oldest first, in a compact row form the page unpacks."""
    from .server import kinds
    rows = con.execute("""SELECT c.id,c.first_ts,c.last_ts,c.n_turns,coalesce(s.title,c.title,'') title,s.kinds
        FROM conversation c LEFT JOIN conv_summary s ON s.conv_id=c.id WHERE c.first_ts!='' ORDER BY c.first_ts,c.id""")
    out = []
    for r in rows:
        if r["id"] not in positions:
            continue
        x, y = positions[r["id"]]
        out.append([r["id"], x, y, r["first_ts"][:10], (r["last_ts"] or r["first_ts"])[:10], r["n_turns"],
                    primary_kind(kinds(r["kinds"])), r["title"]])
    return out


def feature_stars(con, run, positions, keep=24):
    """Per feature: the conversations it fires in most strongly (own words only) and their weighted centre."""
    weights = {}
    for feature, cid, w in con.execute("""SELECT a.feature,tc.conv_id,sum(a.act) FROM sae_act a
            JOIN turn t ON t.id=a.unit_id AND t.is_paste=0 JOIN turn_conv tc ON tc.turn_id=a.unit_id
            WHERE a.run_id=? GROUP BY a.feature,tc.conv_id""", (run,)):
        if cid in positions:
            weights.setdefault(feature, []).append((w, cid))
    out = {}
    for feature, pairs in weights.items():
        top = sorted(pairs, reverse=True)[:keep]
        total = sum(w for w, _ in top) or 1
        x = sum(w*positions[c][0] for w, c in top)/total
        y = sum(w*positions[c][1] for w, c in top)/total
        out[feature] = dict(x=round(x, 4), y=round(y, 4), stars=[[c, round(w, 2)] for w, c in top])
    return out
