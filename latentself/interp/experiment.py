"""Resumable matched-reader experiments and aggregate model selection."""
from collections import defaultdict
from itertools import batched
import json
import random
from statistics import mean
from time import monotonic

from ..evidence import content_hash
from .encode import store_unit,texts
from .label import measure

MODELS = {
    "9b":("Qwen/Qwen3.5-9B-Base","Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50",65536,[8,12,16,20,24]),
    "27b":("Qwen/Qwen3.5-27B","Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50",81920,[16,24,32,40,48]),
}


def register(con,key,precision,layer,formula,kind,experiment_id=None):
    reader,repo,width,layers = MODELS[key]
    if layer not in layers or (key=="9b" and precision!="bf16") or (key=="27b" and precision not in ("bf16-offload","int8")):
        raise ValueError("unsupported model, layer or precision")
    prefix = f"exp-{experiment_id[:12]}-" if experiment_id else ""
    rid = f"{prefix}{key}-{precision}-L{layer}-{formula}-{kind}"
    with con:
        con.execute("""INSERT OR IGNORE INTO sae_run VALUES (?,?,?,?,?,50,?,?,CURRENT_TIMESTAMP,?)""",
                    (rid,reader,layer,repo,width,precision,kind,json.dumps(dict(formula=formula))))
    return rid


def layer_rank(row):
    return row["detect_score"], -row["fvu"], -row["layer"]


def select(metrics):
    if not metrics.get("9b/bf16"):
        raise ValueError("the default 9B condition is required")
    finalists = {}
    for condition, rows in metrics.items():
        if not rows or any(r["features_scored"] != 50 or r["detect_score"] is None for r in rows):
            raise ValueError("every layer requires 50 scored features")
        layers = MODELS[rows[0]["model"]][3]
        screen = [r for r in rows if r["sample"] == 1000]
        final = [r for r in rows if r["sample"] == 2000]
        expected = set(layers)
        if screen:
            if sorted(r["layer"] for r in screen) != layers[1:4]:
                raise ValueError("the 1,000-unit screen requires all three middle layers")
            expected = {max(screen, key=layer_rank)["layer"]}
        if (len(final) + len(screen) != len(rows) or
                sorted(r["layer"] for r in final) != sorted(expected)):
            raise ValueError("incomplete 2,000-unit confirmation")
        finalists[condition] = final
    base = max(finalists["9b/bf16"], key=layer_rank)
    choices = []
    offload = {r["layer"]:r for r in finalists.get("27b/bf16-offload", [])}
    for r in [*offload.values(), *finalists.get("27b/int8", [])]:
        reference = offload.get(r["layer"])
        if r["precision"]=="int8" and reference and r["fvu"]>1.1*reference["fvu"]:
            continue
        if r["detect_score"]>=base["detect_score"]+.05 and r["fvu"]<=base["fvu"] and r["full_hours"]<=24:
            choices.append(r)
    return max(choices,key=lambda r:(r["detect_score"],-r["fvu"],-r["full_hours"])) if choices else base


def encoding_time(client, rows, sample, layer, settings, seed):
    """Time the one-unit production request, retaining aggregate timing only."""
    groups = defaultdict(list)
    for _, text in sample:
        groups[len(text).bit_length()].append(text)
    rng = random.Random(seed)
    rates = {}
    measured = 0
    for bucket, group in sorted(groups.items()):
        seconds = chars = tokens = 0
        examples = rng.sample(group, min(3, len(group)))
        for text in examples:
            start = monotonic()
            reply = client.encode([text], [layer], formula=settings["formula"])[0][str(layer)]
            seconds += monotonic() - start
            if any(reply[k] != v for k,v in settings.items()):
                raise ValueError("reader configuration changed during production timing")
            chars += len(text)
            tokens += reply["n_tokens"]
        rates[bucket] = seconds / len(examples), tokens / len(examples), chars / len(examples)
        measured += len(examples)
    total_seconds = total_tokens = 0
    for _, text in rows:
        bucket = len(text).bit_length()
        nearest = min(rates, key=lambda b: abs(b-bucket))
        sec, tok, chars = rates[nearest]
        # Long outliers can exceed the sample maximum. Scale their chunk work by length.
        scale = len(text) / max(1,chars) if len(text) >= 1024 else 1
        total_seconds += sec * scale
        total_tokens += tok * scale
    return dict(timed_units=measured, full_hours=total_seconds/3600,
                hours_3m=total_seconds/3600 * 3_000_000/max(1,total_tokens))


def experiment(con,client,llm,key,precision,count=2000,seed=42,emit=print,stage="both",layers=None):
    reader,repo,width,available = MODELS[key]
    if layers is None:
        layers = available[1:4] if count == 1000 else available
    if not layers or len(set(layers)) != len(layers) or not set(layers) <= set(available):
        raise ValueError("invalid experiment layers")
    if count < 1:
        raise ValueError("count must be positive")
    rows = sorted(texts(con,"turn_self"))
    cohort = random.Random(seed).sample(rows,min(max(count,2000),len(rows)))
    sample = cohort[:count]
    if not sample:
        raise ValueError("no personal units")
    fingerprints = [(tid,content_hash(txt)) for tid,txt in cohort]
    cohort_key = content_hash(fingerprints)
    sample_key = content_hash(fingerprints[:count])
    usable_ids = {uid for uid, text in sample if text.strip()}
    metrics = []
    for layer in layers:
        prefix = f"sae_exp:{key}:{precision}:{layer}:{cohort_key}:"
        def run_units(units,formula,run_id):
            for batch in batched(units,8):
                results,pending = {},[]
                for uid,text in batch:
                    cache_key = prefix+formula+":"+uid
                    saved = con.execute("SELECT v FROM meta WHERE k=?",(cache_key,)).fetchone()
                    if saved:
                        results[uid] = json.loads(saved[0])
                        # The larger confirmation run can reuse the screen's inference.
                        if not con.execute("SELECT 1 FROM sae_unit WHERE run_id=? AND unit_id=?",
                                           (run_id,uid)).fetchone():
                            store_unit(con,run_id,uid,content_hash(text),results[uid])
                    else:
                        pending.append((uid,text,cache_key))
                if pending:
                    if stage=="score":
                        raise ValueError("the reader has not finished preparing this matched experiment")
                    start = monotonic()
                    replies = client.encode([text for _,text,_ in pending],[layer],formula=formula,experiment=True)
                    if len(replies)!=len(pending):
                        raise ValueError("reader batch size differs from the request")
                    seconds = (monotonic()-start)/len(pending)
                    for (uid,text,cache_key),reply in zip(pending,replies,strict=True):
                        data = reply[str(layer)]
                        if any(data[k]!=v for k,v in (("reader",reader),("sae_repo",repo),("precision",precision),("formula",formula))):
                            raise ValueError("reader settings differ from this experiment")
                        data["seconds"] = seconds
                        store_unit(con,run_id,uid,content_hash(text),data)
                        with con:
                            con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)",(cache_key,json.dumps(data,separators=(",",":"))))
                        results[uid] = data
                yield from (results[uid] for uid,_ in batch)
        errors = {}
        pilot_seconds = {}
        for formula in ("card","centered"):
            tmp_run = register(con,key,precision,layer,formula,"turn_self",sample_key)
            pilot = list(run_units(sample[:100],formula,tmp_run))
            errors[formula] = sum(r["sse"] for r in pilot)/max(1e-10,sum(r["variance"] for r in pilot))
            pilot_seconds[formula] = sum(r["seconds"] for r in pilot)
        chosen = min(errors,key=errors.get)
        if stage=="pilot":
            metrics.append(dict(model=key,precision=precision,layer=layer,formula=chosen,pilot_fvu=errors,
                                pilot_units=len(pilot),matched_units=len(sample),sample_hash=sample_key))
            emit(f"finished formula pilot for {key} {precision} layer {layer}")
            continue
        if (stage != "score" and len(sample) == 2000 and layer == layers[0]
                and len(layers) == len(available)):
            # Scale by both unit count (request overhead) and character count (chunk work).
            pilot_chars = sum(len(text) for _,text in sample[:100])
            scale = max(len(sample)/100, sum(len(text) for _,text in sample)/max(1,pilot_chars))
            extra_pilot = sum(pilot_seconds.values()) - pilot_seconds[chosen]
            forecast = len(layers) * (pilot_seconds[chosen]*scale + extra_pilot) / 3600
            emit(f"estimated five-layer reader time: {forecast:.2f} hours")
            if forecast > 8:
                raise ValueError(f"reader estimate {forecast:.2f} hours exceeds 8; use --count 1000 for the three-layer screen")
        rid = register(con,key,precision,layer,chosen,"turn_self",sample_key)
        active = set()
        total_tokens = ce_tokens = 0
        sse = var = loss = seconds = l0 = 0.
        for r in run_units(sample,chosen,rid):
            active.update(r["active_features"])
            n = max(0,r["n_tokens"]-1)
            total_tokens += n
            ce_tokens += r["ce_tokens"]
            sse += r["sse"]
            var += r["variance"]
            loss += (r["delta_ce"] or 0)*r["ce_tokens"]
            l0 += n*r["l0"]
            seconds += r["seconds"]
        # Only features with retained source turns and a disjoint test set can be scored.
        con.execute("CREATE TEMP TABLE IF NOT EXISTS experiment_excerpt_unit(id TEXT PRIMARY KEY)")
        with con:
            con.execute("DELETE FROM experiment_excerpt_unit")
            con.executemany("INSERT INTO experiment_excerpt_unit VALUES (?)", ((u,) for u in usable_ids))
        candidates = [r[0] for r in con.execute("""SELECT feature FROM sae_act
            JOIN experiment_excerpt_unit ON id=unit_id WHERE run_id=? AND act>0 GROUP BY feature
            HAVING count(*) BETWEEN 30 AND ? ORDER BY feature""",(rid,len(usable_ids)-20))]
        if len(candidates) < 50:
            raise ValueError(f"layer {layer} has only {len(candidates)} features with complete excerpt sets")
        selected = random.Random(seed+layer).sample(candidates,50)
        timing_key = f"sae_timing:{rid}:{content_hash([len(text) for _,text in rows])}"
        saved = con.execute("SELECT v FROM meta WHERE k=?", (timing_key,)).fetchone()
        if saved:
            timing = json.loads(saved[0])
        elif stage == "score":
            raise ValueError("finish production timing with the reader before scoring")
        else:
            timing = encoding_time(client, rows, sample, layer, dict(reader=reader, sae_repo=repo,
                                   precision=precision, formula=chosen), seed)
            with con:
                con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (timing_key,json.dumps(timing)))
        labels = measure(con,client,llm,rid,selected,seed,emit,stage,eligible_ids=usable_ids)
        scores = labels["scores"]
        result = dict(model=key,precision=precision,layer=layer,formula=chosen,pilot_fvu=errors,sample=len(sample),
                      fvu=sse/max(var,1e-10),delta_ce=loss/max(1,ce_tokens),dead_fraction=1-len(active)/width,
                      l0=l0/max(1,total_tokens),detect_score=mean(scores) if scores else None,
                      features_scored=len(scores),seconds=seconds,**timing,
                      sample_hash=sample_key,cohort_hash=cohort_key,eligible_features=len(candidates))
        with con:
            con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)",(f"sae_metric_v2:{key}:{precision}:{len(sample)}:{layer}",json.dumps(result)))
        metrics.append(result)
        emit(f"finished {key} {precision} layer {layer}")
    return metrics


def select_saved(con):
    groups = defaultdict(list)
    hashes = set()
    for row in con.execute("SELECT v FROM meta WHERE k GLOB 'sae_metric_v2:*' ORDER BY k"):
        item = json.loads(row[0])
        hashes.add(item["cohort_hash"])
        groups[item["model"]+"/"+item["precision"]].append(item)
    if len(hashes)!=1:
        raise ValueError("experiment sample hashes differ or no experiments have finished")
    best = select(groups)
    run = register(con,best["model"],best["precision"],best["layer"],best["formula"],"turn_self")
    with con:
        con.execute("INSERT OR REPLACE INTO meta VALUES ('sae_main_run',?)",(run,))
    return best,run,groups
