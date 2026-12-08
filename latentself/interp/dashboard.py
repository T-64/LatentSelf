"""Generate a self-contained, searchable index and evidence pages on the Mac."""
from collections import Counter
from html import escape
import json
from ..sources import conversation_url

from ..analysis.report import search_feature
from ..backends import post
from ..exports import export_markdown
from ..units import instant
from .encode import texts
from .label import PROBABILITY_METHOD

CUT = 0.15

STYLE = """
:root{color-scheme:light dark;--paper:#f7f9fa;--ink:#152229;--line:#c5d1d5;--accent:#066b67;--tint:#e0f0ec}
@media(prefers-color-scheme:dark){:root{--paper:#142125;--ink:#e4eeef;--line:#3a5257;--accent:#81d3c7;--tint:#234341}}
*{box-sizing:border-box}html{overflow-x:clip}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.65 system-ui,sans-serif}
main{max-width:990px;margin:auto;padding:clamp(20px,5vw,72px) max(20px,env(safe-area-inset-right)) 80px}
h1{font-size:clamp(30px,5vw,58px);line-height:1.14;margin:25px 0}h2{font-size:20px;border-top:2px solid var(--ink);padding-top:14px}
a{color:var(--accent);text-underline-offset:3px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:26px}
section,article{min-width:0}a.row,nav a{display:flex;gap:10px;align-items:center;justify-content:space-between;min-height:44px}
.row{border-bottom:1px solid var(--line);text-decoration:none}.num{font-variant-numeric:tabular-nums;color:var(--ink)}
input{width:100%;min-height:46px;padding:9px 14px;border:1px solid var(--line);border-radius:3px;background:var(--paper);color:var(--ink);font:inherit}
blockquote{margin:0 0 1rem;border-left:3px solid var(--accent);padding:.5rem 1rem;white-space:pre-wrap;overflow-wrap:anywhere}
mark{background:#81dbb8;color:#102c27}mark.peak{outline:2px solid #148665}
.charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}.bar{display:grid;grid-template-columns:8em 1fr 3em;gap:8px}
meter{width:100%;align-self:center;accent-color:var(--accent)}.meta{display:flex;gap:10px 30px;flex-wrap:wrap}.source{display:inline-flex;align-items:center;min-height:44px}
[hidden]{display:none!important}@media(max-width:660px){.grid,.charts{grid-template-columns:1fr;gap:4px}main{padding-top:22px}}
"""


def page(title,body):
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width, initial-scale=1, viewport-fit=cover"><title>'+escape(title)+
            '</title><style>'+STYLE+'</style><main>'+body+'</main></html>')


def highlight(text,offsets,acts,peak):
    if len(offsets)!=len(acts) or not 0<peak<len(acts) or acts[peak]!=max(acts):
        raise ValueError("recomputed token peak differs from the stored peak")
    # Several byte-level tokens can map to one character. Render each character once.
    values = {}
    first,last = offsets[peak]
    left,right = max(0,first-80),min(len(text),last+80)
    for (start,end),act in zip(offsets,acts):
        if act>0:
            for char in range(max(left,start),min(right,end)):
                values[char] = max(act,values.get(char,0))
    parts = []
    for i in range(left,right):
        char = escape(text[i])
        if i in values:
            css = ' class="peak"' if first<=i<last else ""
            char = f'<mark{css} title="{values[i]:.4g}">{char}</mark>'
        parts.append(char)
    return "".join(parts),left+len(text)-right


def bars(counts):
    peak = max(counts.values(),default=1) or 1
    return "".join(f'<div class="bar"><span>{escape(str(k))}</span><meter min="0" max="{peak}" value="{v}"></meter>'
                   f'<span class="num">{v}</span></div>' for k,v in counts.items())


def pct(value):
    return "未测量" if value is None else f"{value:.1%}"


def detection_scores(con,run):
    """Per-feature (score, method): the single-excerpt balanced accuracy when stored, else the batch score."""
    scores = {r["feature"]:(r["detect_score"],"整批") for r in con.execute(
        "SELECT feature,detect_score FROM feature WHERE run_id=? AND label IS NOT NULL",(run,))}
    for feature,truth,pred in con.execute("""SELECT feature,truth_bits,prediction_bits FROM feature_detection
            WHERE run_id=? AND evaluation=?""",(run,f"{PROBABILITY_METHOD}@{CUT}")):
        hits = {t:[] for t in "01"}
        for t,p in zip(truth,pred):
            hits[t].append(t==p)
        if hits["0"] and hits["1"]:
            scores[feature] = ((sum(hits["1"])/len(hits["1"])+sum(hits["0"])/len(hits["0"]))/2,"逐段")
    return scores


def build(con,client,run,out,limit=None):
    """Render the dashboard. With client=None it runs offline: plain excerpts, no decoder neighbours."""
    spec = con.execute("SELECT layer,notes FROM sae_run WHERE id=?",(run,)).fetchone()
    if not spec:
        raise ValueError("unknown SAE run")
    formula = json.loads(spec["notes"])["formula"]
    # Count non-paste activations once per feature; a correlated subquery here took minutes on the full table.
    features = [dict(r) for r in con.execute("""WITH n AS (SELECT a.feature,count(*) AS n FROM sae_act a
        JOIN turn t ON t.id=a.unit_id WHERE a.run_id=? AND t.is_paste=0 GROUP BY a.feature)
        SELECT f.* FROM feature f JOIN n USING(feature) WHERE f.run_id=? AND f.label IS NOT NULL AND n.n>=5
        ORDER BY f.enrich_z DESC,f.feature""",(run,run))]
    material = dict(texts(con,"turn_self"))
    scores = detection_scores(con,run)
    names = {r["feature"]:r["label"] for r in features[:limit]}
    # One pass instead of a self-join per feature (the join costs seconds on millions of activations).
    units_of,features_of = {},{}
    for unit,f in con.execute("SELECT unit_id,feature FROM sae_act WHERE run_id=?",(run,)):
        units_of.setdefault(f,[]).append(unit)
        features_of.setdefault(unit,[]).append(f)
    for row in features:
        row["detect_score"],row["detect_method"] = scores.get(row["feature"],(row["detect_score"],"整批"))
    folder = out/"features"
    urls = {}
    omitted_text = 0
    for row in features[:limit]:
        feature = row["feature"]
        hits = search_feature(con,run,feature)
        weeks = Counter((instant(h["ts"]).strftime("%G-W%V") if h["ts"] else "日期未知") for h in hits)
        maximum = hits[0]["act"]
        hist = Counter(min(9,int(10*h["act"]/maximum)) for h in hits)
        bins = {f"{maximum*i/10:.2g}–{maximum*(i+1)/10:.2g}":hist[i] for i in range(10)}
        score = row["detect_score"]
        title = escape(row["label"])
        body = '<nav><a href="index.html">← 特征索引</a></nav>'+f'<h1>{title}</h1><p>{escape(row["label_note"] or "")}</p>'
        body += (f'<p class="meta"><span>个人频率 {pct(row["freq_self"])}</span><span>基准频率 {pct(row["freq_base"])}</span>'
                 f'<span>检测分数 {pct(score)}（{row["detect_method"]}）</span></p><div class="charts"><section><h2>激活分布</h2>{bars(bins)}</section>'
                 f'<section><h2>每周出现次数</h2>{bars(dict(sorted(weeks.items())))}</section></div><h2>原文</h2>')
        for hit in hits[:20]:
            text = material[hit["turn_id"]]
            if client:
                reply = post(client.url+"/encode?per_token=1",dict(texts=[text],layers=[spec["layer"]],feature=feature,
                             formula=formula),timeout=600)["results"][0][str(spec["layer"])]
                marked,omitted = highlight(text,reply["offsets"],reply["token_acts"],hit["argmax_tok"])
            else:
                marked,omitted = escape(text[:400]),max(0,len(text)-400)
            omitted_text += omitted
            link = conversation_url(con,hit["conv_id"]) or ""
            body += f'<article><a class="source" href="{escape(link,quote=True)}">{escape(hit["ts"][:10])} · 出处</a><blockquote>{marked}</blockquote></article>'
        body += f'<p>展示 {min(20,len(hits))} / {len(hits)} 条激活样本</p>'
        together = Counter(other for unit in units_of[feature] for other in features_of[unit] if other!=feature)
        co = sorted(together.items(),key=lambda x:(-x[1],x[0]))[:10]
        near = post(client.url+"/neighbors",dict(layer=spec["layer"],feature=feature))["results"] if client else None
        for heading,neighbors in (("共同激活",co),("解码方向相似度",near)):
            if neighbors is None:
                continue
            body += f"<h2>{heading}</h2>"+", ".join(
                (f'<a href="{int(f)}.html">{escape(names[int(f)])}</a>' if int(f) in names else str(int(f)))+(f" ({n})" if isinstance(n,int) else f" ({n:.3g})")
                for f,n in neighbors)
        output = export_markdown(con,folder/f"{feature}.html",page(row["label"],body))
        urls[feature] = output.name
    rankings = (("特有程度","enrich_z",None),("名字可靠","enrich_z","reliable"),("个人频率","freq_self",None),
                ("难以命名","enrich_z","uncertain"))
    body = ('<h1>特征索引</h1><p>特有程度：在你的话里比在别人的话里多出现多少（z 分数）。名字可靠：用名字预测没见过的片段，'
            '检测分数 ≥ 80%。难以命名：检测分数 &lt; 65%，名字基本靠不住。</p>')+'<input type="search" id="filter" aria-label="搜索特征" placeholder="搜索特征名称"><div class="grid">'
    review = {}
    keep = {None:lambda score:True,"reliable":lambda score:score is not None and score>=.8,
            "uncertain":lambda score:score is not None and score<.65}
    for title,field,group in rankings:
        entries = sorted((r for r in features if r["feature"] in urls and keep[group](r["detect_score"])),
                         key=lambda r:-(r[field] or 0))
        review[title] = [str(folder/urls[r["feature"]]) for r in entries[:20 if group=="uncertain" else 30]]
        body += f"<section><h2>{title}</h2>"
        for r in entries:
            val = pct(r[field]) if field=="freq_self" else f'{r[field]:.2f}' if r[field] is not None else "未测量"
            body += f'<a class="row" href="{escape(urls[r["feature"]])}"><span>{escape(r["label"])}</span><span class="num">{val}</span></a>'
        body += "</section>"
    body += """</div><script>document.querySelector('#filter').addEventListener('input',e=>{
    const q=e.target.value.trim().toLowerCase();document.querySelectorAll('.row').forEach(row=>{
    row.hidden=!row.firstElementChild.textContent.toLowerCase().includes(q)})})</script>"""
    index = export_markdown(con,folder/"index.html",page("特征索引",body))
    return dict(index=str(index),pages=len(urls),omitted=len(features)-len(urls),omitted_sample_chars=omitted_text,review=review)
