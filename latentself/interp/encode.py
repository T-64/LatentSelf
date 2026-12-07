"""Checkpoint sparse results and normalize pooled activations by token length."""
from math import isfinite,sqrt
import json
import logging
import os
from time import sleep

from ..backends import InferenceReadTimeout,InferenceUnavailable,post
from ..embed import DIALOGUE
from ..evidence import content_hash


class Client:
    def __init__(self):
        self.url = os.environ.get("LATENTSELF_READER_URL","http://127.0.0.1:8003").rstrip("/")

    def encode(self,texts,layers,**options):
        # Multi-million-character turns take minutes to upload and thousands of model chunks.
        timeout = max(600, sum(map(len,texts)) / 1000)
        return self.request("/encode",dict(texts=texts,layers=layers,**options),timeout=timeout)

    def request(self, path, payload, *, timeout=600):
        """Only replay read-only reader requests, before any SQLite write."""
        for attempt in range(6):
            try:
                return post(self.url+path,payload,timeout=timeout,retry_timeout=False)["results"]
            except InferenceReadTimeout:
                # The single-threaded reader continues computing after the client disconnects.
                raise
            except InferenceUnavailable as exc:
                if attempt == 5:
                    raise
                delay = 2 ** (attempt + 1)
                logging.getLogger(__name__).warning("reader %s: %s; retry %d/5 in %ds",
                                                    path, exc, attempt + 1, delay)
                sleep(delay)


def texts(con,kind):
    if kind=="turn_answer":
        query = f"""SELECT t.id,a.text FROM turn t JOIN answer a ON a.turn_id=t.id
                    WHERE t.kind IN {DIALOGUE} AND a.draft_idx=0"""
    elif kind=="turn_self":
        query = f"SELECT t.id,t.prompt FROM turn t WHERE t.kind IN {DIALOGUE}"
    else:
        raise ValueError("unknown unit kind")
    # Release the WAL read snapshot before yielding to a network request or checkpoint write.
    page = con.execute(query+" ORDER BY t.id LIMIT 128").fetchall()
    while page:
        for tid,text in page:
            if kind=="turn_self":
                captions = ["[图片] "+r[0] for r in con.execute("""SELECT caption FROM attachment WHERE turn_id=?
                    AND origin IS NOT 'generated' AND caption IS NOT NULL AND caption!='' ORDER BY pos""",(tid,))]
                text = "\n".join([text,*captions])
            yield tid,text
        page = con.execute(query+" AND t.id>? ORDER BY t.id LIMIT 128",(page[-1][0],)).fetchall()


def store_unit(con,run_id,uid,digest,data,*,baseline_source=None):
    n = int(data["n_tokens"])
    features = data["features"]
    if len(features)>128 or len({f for f,_,_ in features})!=len(features) or any(
        not isinstance(f,int) or f<0 or not isfinite(a) or a<=0 or not 0<p<n for f,a,p in features):
        raise ValueError("invalid sparse activations")
    if not isfinite(data["fvu"]):
        raise ValueError("invalid reconstruction error")
    with con:
        con.execute("DELETE FROM sae_act WHERE run_id=? AND unit_id=?",(run_id,uid))
        con.executemany("INSERT INTO sae_act VALUES (?,?,?,?,NULL,?)",[(run_id,uid,*row) for row in features])
        con.execute("INSERT OR REPLACE INTO sae_unit VALUES (?,?,?,?,?,?)",
                    (run_id,uid,n,data["n_chunks"],data["fvu"],digest))
        if baseline_source is not None:
            con.execute("INSERT OR REPLACE INTO baseline_unit VALUES (?,?,?)",(uid,baseline_source,n))


def pending_batches(con,run,stats,limit):
    """Keep long texts in their own request and cap replay work after a disconnect."""
    run_id = run["id"]
    batch = []
    chars = queued = 0
    for uid,text in texts(con,run["unit_kind"]):
        digest = content_hash(run_id,text)
        if con.execute("SELECT 1 FROM sae_unit WHERE run_id=? AND unit_id=? AND input_hash=?",(run_id,uid,digest)).fetchone():
            stats["skipped"] += 1
            continue
        if limit is not None and queued >= limit:
            stats["limited"] += 1
            continue
        if batch and (len(batch) == 16 or chars + len(text) > 32768):
            yield batch
            batch = []
            chars = 0
        batch.append((uid,text,digest))
        chars += len(text)
        queued += 1
    if batch:
        yield batch


def encode(con,client,run_id,*,limit=None,emit=print):
    run = con.execute("SELECT * FROM sae_run WHERE id=?",(run_id,)).fetchone()
    if not run:
        raise ValueError("register a selected reader run first")
    stats = dict(success=0,skipped=0,limited=0,failed=0,failures=[])
    formula = json.loads(run["notes"])["formula"]
    for batch in pending_batches(con,run,stats,limit):
        try:
            rows = client.encode([text for _,text,_ in batch],[run["layer"]],formula=formula)
        except OSError as exc:
            stats["interrupted"] = type(exc).__name__
            stats["reason"] = str(exc)
            break
        if len(rows) != len(batch):
            raise ValueError("reader batch size differs from the request")
        for (uid,_,digest),row in zip(batch,rows,strict=True):
            try:
                data = row[str(run["layer"])]
                if data["formula"]!=formula or any(data[k]!=run[k] for k in ("reader","sae_repo","precision")):
                    raise ValueError("reader configuration differs from the selected run")
                store_unit(con,run_id,uid,digest,data)
                stats["success"] += 1
            except (KeyError,ValueError,IndexError) as exc:
                stats["failed"] += 1
                stats["failures"].append(dict(unit=uid,error=str(exc)))
        emit(f'encoded {stats["success"]}, failed {stats["failed"]}')
    return stats


def standardize(con,run_id):
    """Compute population moments including implicit zeros, grouped by length decile."""
    with con:
        if not con.in_transaction:
            con.execute("BEGIN IMMEDIATE")
        con.execute("CREATE TEMP TABLE IF NOT EXISTS length_bucket(unit_id TEXT PRIMARY KEY,bucket INTEGER)")
        con.execute("DELETE FROM length_bucket")
        con.execute("""INSERT INTO length_bucket SELECT unit_id,ntile(10) OVER (ORDER BY n_tokens,unit_id)
            FROM sae_unit WHERE run_id=?""",(run_id,))
        counts = dict(con.execute("SELECT bucket,count(*) FROM length_bucket GROUP BY bucket"))
        moments = con.execute("""SELECT b.bucket,a.feature,sum(a.act),sum(a.act*a.act) FROM sae_act a
            JOIN length_bucket b USING(unit_id) WHERE run_id=? GROUP BY b.bucket,a.feature""",(run_id,))
        mean_scale = {}
        for bucket,feature,total,squares in moments:
            mean = total/counts[bucket]
            mean_scale[bucket,feature] = mean,sqrt(max(0,squares/counts[bucket]-mean**2))
        def updates():
            rows = con.execute("""SELECT a.rowid,b.bucket,a.feature,a.act FROM sae_act a
                JOIN length_bucket b USING(unit_id) WHERE run_id=?""",(run_id,))
            for key,bucket,feature,act in rows:
                mean,scale = mean_scale[bucket,feature]
                yield ((act-mean)/scale if scale else 0),key
        con.executemany("UPDATE sae_act SET act_z=? WHERE rowid=?",updates())
    return dict(buckets=len(counts),units=sum(counts.values()))
