"""Stream the public, ungated WildChat corpus on the inference server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import batched
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

from ..units import is_paste

DATASET = "allenai/WildChat-1M"


def sample(records,count=15000,seed=42):
    if count<1:
        raise ValueError("sample size must be positive")
    rng = random.Random(seed)
    found = []
    seen = set()
    duplicates = 0
    for item in records:
        user = next((m for m in item["conversation"] if m.get("role")=="user"),None)
        if not user or str(user.get("language","")).lower() not in ("chinese","zh","zh-cn","zh-tw"):
            continue
        text = user.get("content","")
        if not text.strip() or is_paste(text):
            continue
        uid = "wildchat:"+sha256(item["conversation_hash"].encode()).hexdigest()[:24]
        if uid in seen:
            duplicates += 1
            continue
        seen.add(uid)
        if len(found)<count:
            found.append((uid,text))
        else:
            index = rng.randrange(len(seen))
            if index<count:
                found[index] = (uid,text)
    if len(found)!=count:
        raise ValueError(f"only {len(found)} eligible baseline units for {count} requested")
    return sorted(found),len(seen),duplicates


def prepare(path,count,seed,revision=None):
    if sys.platform!="linux":
        raise ValueError("prepare the public corpus on the Linux inference host")
    from huggingface_hub import HfApi,HfFileSystem
    import pyarrow.parquet as pq
    api = HfApi()
    info = api.dataset_info(DATASET,revision=revision)
    if info.gated:
        raise ValueError("dataset requires owner acceptance")
    revision = info.sha
    fs = HfFileSystem()
    def records():
        files = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet"))
        for index,name in enumerate(files):
            with fs.open(f"datasets/{DATASET}@{revision}/{name}","rb") as handle:
                parquet = pq.ParquetFile(handle)
                for batch in parquet.iter_batches(batch_size=256,columns=["conversation_hash","conversation"]):
                    yield from batch.to_pylist()
            print(f"read shard {index+1}/{len(files)}",flush=True)
    rows,eligible,duplicates = sample(records(),count,seed)
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp)/"sample"
        with staged.open("x",encoding="utf-8") as out:
            os.fchmod(out.fileno(),0o600)
            for uid,text in rows:
                out.write(json.dumps(dict(id=uid,text=text,source=DATASET,revision=revision),ensure_ascii=False)+"\n")
        os.link(staged,path)
    return dict(eligible=eligible,duplicates=duplicates,sample=len(rows),source=DATASET,revision=revision,seed=seed,license="ODC-BY")


def import_activations(con,client,run_id):
    from .encode import standardize,store_unit
    run = con.execute("SELECT * FROM sae_run WHERE id=?",(run_id,)).fetchone()
    if not run or run["unit_kind"]!="baseline":
        raise ValueError("select a baseline run")
    listing = client.request("/baseline",{"list":True})
    if len({item["id"] for item in listing}) != len(listing):
        raise ValueError("duplicate public baseline IDs")
    saved = dict(con.execute("""SELECT u.unit_id,u.input_hash FROM sae_unit u JOIN baseline_unit b
        ON b.id=u.unit_id AND b.n_tokens=u.n_tokens WHERE u.run_id=?""",(run_id,)))
    pending = [item for item in listing if saved.get(item["id"]) != item["hash"]]
    skipped = len(listing)-len(pending)
    formula = json.loads(run["notes"])["formula"]
    def request(item):
        return client.request("/baseline",dict(id=item["id"],layer=run["layer"],formula=formula))
    success = 0
    # Keep the serial reader busy during SSH round trips. Only this thread writes SQLite.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for batch in batched(pending,32):
            for item,data in zip(batch,pool.map(request,batch),strict=True):
                if data["formula"]!=formula or any(data[k]!=run[k] for k in ("reader","sae_repo","precision")):
                    raise ValueError("baseline reader differs from selected run")
                store_unit(con,run_id,item["id"],item["hash"],data,baseline_source=item["source"])
                success += 1
            print(f"baseline {skipped+success}/{len(listing)}", flush=True)
    return dict(success=success,skipped=skipped,normalization=standardize(con,run_id))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path",type=Path)
    p.add_argument("--count",type=int,default=15000)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--revision")
    a = p.parse_args()
    print(json.dumps(prepare(a.path,a.count,a.seed,a.revision)))
