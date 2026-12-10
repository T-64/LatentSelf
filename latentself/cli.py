"""lself — command line entry.

  lself ingest [--snapshot DIR]       import a Gemini Takeout snapshot (default: newest)
  lself stats                         what is in the database
  lself grep <text> [--answers] [--images] [-n N]
                                      keyword search, grouped by conversation
  lself show <conv_id> [--full]       a whole conversation in order
  lself open <attachment_id>          open an attachment file
"""
import argparse
import json
import subprocess
import sys
import textwrap
from pathlib import Path

from . import config
from .db import connect, connect_core
from .sources import conversation_url, turn_order

DIALOGUE_SQL = "('prompt','branch','link_import','live','canvas')"


def _con():
    return connect(config.DB_PATH)


def cmd_ingest(a):
    if a.source == "claude":
        from .ingest import claude
        from contextlib import closing
        with closing(connect_core(config.DB_PATH)) as con:
            print(json.dumps(claude.ingest(con, a.snapshot or config.DATA / "raw"), ensure_ascii=False, indent=2))
        return
    if a.source == "aistudio":
        from .ingest import aistudio
        from contextlib import closing
        if not a.snapshot:
            raise ValueError("AI Studio import needs --snapshot DIR")
        with closing(connect_core(config.DB_PATH)) as con:
            print(json.dumps(aistudio.ingest(con, a.snapshot), ensure_ascii=False, indent=2))
        return
    from .ingest import gemini
    snap = Path(a.snapshot).expanduser() if a.snapshot else config.latest_gemini_snapshot()
    stats = gemini.ingest(_con(), snap)
    print(f"snapshot {snap}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def cmd_stats(a):
    con = connect_core(config.DB_PATH)
    q = lambda s, *p: con.execute(s, p).fetchall()
    print("snapshot     ", dict(q("SELECT k, v FROM meta")))
    print("turns by kind", dict(q("SELECT kind, COUNT(*) FROM turn GROUP BY kind ORDER BY 2 DESC")))
    print("conversations", q("SELECT COUNT(*) FROM conversation")[0][0])
    print("attachments  ", dict(q("SELECT match, COUNT(*) FROM attachment GROUP BY match")))
    print("time range   ", tuple(q("SELECT MIN(NULLIF(ts,'')), MAX(NULLIF(ts,'')) FROM turn")[0]))


def _matching_turns(con, text, answers):
    from .search import matching_turns
    return matching_turns(con,text,answers)


def cmd_grep(a):
    con = connect_core(config.DB_PATH)
    ids = _matching_turns(con, a.text, a.answers)
    if not ids:
        print("no match")
        return
    con.execute("CREATE TEMP TABLE hit(turn_id TEXT PRIMARY KEY)")
    con.executemany("INSERT OR IGNORE INTO hit VALUES (?)", [(i,) for i in ids])
    img_filter = "AND EXISTS (SELECT 1 FROM attachment x WHERE x.turn_id=t.id)" if a.images else ""
    rows = con.execute(f"""
        SELECT tc.conv_id, c.first_ts, c.last_ts, c.n_turns, COUNT(*) AS hits,
               MIN(t.ts) AS hit_ts, group_concat(t.id) AS turn_ids
        FROM hit h JOIN turn t ON t.id=h.turn_id JOIN turn_conv tc ON tc.turn_id=t.id
        JOIN conversation c ON c.id=tc.conv_id
        WHERE 1=1 {img_filter}
        GROUP BY tc.conv_id ORDER BY hit_ts""").fetchall()
    print(f"{len(rows)} conversations, {len(ids)} matching turns\n")
    for r in rows[-a.n:] if a.n else rows:
        first = con.execute(f"SELECT prompt FROM turn t JOIN turn_conv tc ON tc.turn_id=t.id WHERE tc.conv_id=? AND t.kind IN ('prompt','branch','link_import','live') ORDER BY {turn_order(con,r['conv_id'])} LIMIT 1", (r["conv_id"],)).fetchone()
        print(f"■ {r['first_ts'][:10]} → {r['last_ts'][:10]}  {r['n_turns']}轮  {r['hits']}处命中  {r['conv_id']}")
        print(f"  开头: {_clip(first[0] if first else '', 70)}")
        for tid in r["turn_ids"].split(",")[:3]:
            t = con.execute("SELECT ts, prompt FROM turn WHERE id=?", (tid,)).fetchone()
            print(f"  · {t['ts'][:10]} {_clip(t['prompt'], 90)}")
            if a.images:
                for x in con.execute("SELECT id, orig_name, path FROM attachment WHERE turn_id=? ORDER BY pos", (tid,)):
                    print(f"      [{x['id']}] {x['orig_name'] or ''} → {x['path'] or '(file not found)'}")
        print(f"  {conversation_url(con,r['conv_id'])}\n")


def cmd_show(a):
    con = connect_core(config.DB_PATH)
    c = con.execute("SELECT * FROM conversation WHERE id=?", (a.conv_id,)).fetchone()
    if not c:
        sys.exit(f"unknown conversation {a.conv_id}")
    print(f"# {a.conv_id}  {c['first_ts'][:10]} → {c['last_ts'][:10]}  {c['n_turns']}轮")
    print(f"{conversation_url(con,a.conv_id)}\n")
    for t in con.execute(f"SELECT t.* FROM turn t JOIN turn_conv tc ON tc.turn_id=t.id WHERE tc.conv_id=? AND t.kind IN {DIALOGUE_SQL} ORDER BY {turn_order(con,a.conv_id)}", (a.conv_id,)):
        print(f"── {t['ts'][:16].replace('T', ' ')} UTC  [{t['kind']}]")
        print("Q:", t["prompt"] if a.full else _clip(t["prompt"], 400))
        for x in con.execute("SELECT id, orig_name, path FROM attachment WHERE turn_id=? ORDER BY pos", (t["id"],)):
            print(f"   📎 [{x['id']}] {x['orig_name'] or ''} → {x['path'] or '(file not found)'}")
        for ans in con.execute("SELECT draft_idx, text FROM answer WHERE turn_id=? ORDER BY draft_idx", (t["id"],)):
            label = "A:" if ans["draft_idx"] == 0 else f"A(草稿{ans['draft_idx'] + 1}):"
            body = ans["text"] if a.full else _clip(ans["text"], 300)
            print(label, textwrap.indent(body, "   ").lstrip())
        cv = con.execute("SELECT title, length(content) n FROM canvas WHERE turn_id=?", (t["id"],)).fetchone()
        if cv:
            print(f"   🖼 Canvas {cv['title'] or ''} ({cv['n'] or 0} chars)")
        print()


def cmd_open(a):
    con = connect_core(config.DB_PATH)
    r = con.execute("SELECT path FROM attachment WHERE id=?", (a.attachment_id,)).fetchone()
    if not r or not r["path"]:
        sys.exit("attachment not found on disk")
    subprocess.run(["open", r["path"]], check=False)


def _clip(s, n):
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def cmd_enrich(a):
    from .backends.llm import LocalLLM
    from .enrich import enrich
    result = enrich(connect_core(config.DB_PATH), LocalLLM(), do_images=a.images or not a.docs,
                    do_docs=a.docs or not a.images, limit=a.limit, retry_errors=a.retry_errors, source=a.source)
    print(json.dumps(result, ensure_ascii=False))
    if result["failed"] or result.get("interrupted"):
        sys.exit(1)


def cmd_embed(a):
    from .backends.embed import Embedder, TEXT, VL
    from .embed import index
    from .evaluation import default_backends
    from .search import effective_policy as read_policy
    con = _con()
    if a.model:
        jobs = [(Embedder(a.model),("turn","turn_self"))]
    elif read_policy(con).get("text_model")==TEXT:
        visual,text = default_backends()
        jobs = [(text,("turn","turn_self")),(visual,())]
    else:
        jobs = [(Embedder(VL),("turn","turn_self"))]
    failed = 0
    for backend,kinds in jobs:
        result = index(con,backend,limit=a.limit,kinds=kinds)
        print(json.dumps({"model":backend.model,**result},ensure_ascii=False))
        if result.get("interrupted"):
            sys.exit(1)
        failed += result["failed"]
    if failed:
        sys.exit(1)


def cmd_search(a):
    from .search import search
    if a.feature is not None:
        from .analysis.report import search_feature,selected
        con = _con()
        rows = search_feature(con,selected(con),a.feature)
        if a.json:
            print(json.dumps(dict(results=rows,count=len(rows)),ensure_ascii=False))
        else:
            for r in rows:
                print(f'{r["ts"]}  {r["act"]:.3f}  {r["prompt"]}\n{r["url"] or ""}')
        return
    if not a.query:
        raise ValueError("supply a search query or --feature")
    result = search(connect_core(config.DB_PATH),a.query,mode="strict" if a.strict else "fast",images_only=a.images,
                    answers=a.answers,terms=a.terms.split(",") if a.terms is not None else None,force_expand=a.expand,
                    since=a.since,until=a.until,sort=a.sort,cap=None if a.all or a.strict else a.limit)
    if a.json:
        print(json.dumps(result,ensure_ascii=False))
        return
    for notice in result["notices"]:
        print(notice)
    print(json.dumps(result["counts"],ensure_ascii=False))
    if result["counts"]["conversations_omitted"]:
        print(f"共 {result['counts']['candidates']} 个候选，显示前 {len(result['results'])} 个；--all 显示全部")
    for row in result["results"]:
        print(f"\n{row['first_ts'][:10]} → {row['last_ts'][:10]}  {row['n_turns']}轮  {row['hits']}处命中")
        print(row["first_prompt"])
        for hit in row["snippets"]:
            print(f"  {'+'.join(hit['routes'])} {hit['text']}")
        if row["omitted_snippets"]:
            print(f"  另有 {row['omitted_snippets']} 条命中")
        if a.images:
            print("\n".join(row["images"]))
        if "reason" in row:
            print(row["reason"])
        print(row["url"])


def cmd_eval(a):
    from contextlib import closing
    from . import evaluation as ev, stratified as review
    from .backends.llm import LocalLLM
    rows = ev.read_queries(a.queries)
    path = a.review_db or a.queries.parent / "stratified.sqlite3"
    if a.status:
        import sqlite3
        if not path.is_file():
            print(json.dumps({"available":False}))
            return
        with closing(sqlite3.connect(path.absolute().as_uri()+"?mode=ro",uri=True)) as db:
            print(json.dumps(review.status(db,rows),ensure_ascii=False,indent=2))
        return
    with closing(connect_core(config.DB_PATH)) as con, closing(review.open_review(path,a.queries.parent/"labels.sqlite3")) as db:
        if a.index_pool:
            backend = next(b for b in ev.default_backends() if b.model==a.index_pool)
            out = ev.index_pool(con,db,rows,backend,LocalLLM(),source=a.pool_source)
            print(json.dumps(out,ensure_ascii=False))
            if out["failed"] or out.get("interrupted"):
                sys.exit(1)
        elif a.prepare or a.extend_pool:
            if a.carry_review:
                review.carry_decisions(db,a.carry_review)
            if a.design=="v2":
                from .frame_v2 import candidate_frame_v2
                candidate_frame_v2(con,db,rows,progress=lambda r:print(json.dumps(r,ensure_ascii=False),flush=True))
            else:
                review.candidate_frame(con,db,rows,ev.default_backends(),progress=lambda r:print(json.dumps(r),flush=True))
            print(json.dumps(review.status(db,rows)["totals"]))
        elif a.label:
            print("已保存",review.label_batch(db,rows,a.batch))
        elif a.target_photo:
            number,file = a.target_photo
            review.set_photo(con,db,rows,int(number),file)
            print("已保存目标照片")
        elif a.photos or a.prepare_photo_review:
            from .photo_review import serve_photos
            serve_photos(con,db,rows)
        elif a.checklist:
            from .photo_review import checklist
            checklist(db,rows,a.checklist)
            print(a.checklist)
        elif a.fast_report or db.execute("SELECT v FROM review_meta WHERE k='design'").fetchone():
            from .frame_v2 import fast_report
            print(json.dumps(fast_report(db,rows),ensure_ascii=False,indent=2))
        else:
            from .stratified_metrics import report
            print(json.dumps(report(con,db,rows,score_only=a.score_reranker,persist=a.calibrate),ensure_ascii=False,indent=2))


def cmd_titles(a):
    from .backends.llm import LocalLLM
    from .titles import titles
    result = titles(_con(),LocalLLM(),a.limit)
    print(json.dumps(result,ensure_ascii=False))
    if result["failed"] or result.get("interrupted"):
        sys.exit(1)


def cmd_digest(a):
    from .backends.llm import LocalLLM
    from .digests import digests
    result = digests(_con(),LocalLLM(),config.OUT,a.level,a.period)
    print(json.dumps(result,ensure_ascii=False))
    if result["failed"] or result.get("interrupted"):
        sys.exit(1)


def cmd_taste(a):
    """Catalog the works the owner discussed, then recommend from it.

    --llm claude sends the owner's prompts to Anthropic through `claude -p` (Sonnet); --llm queue writes each
    request to <work>/queue/ for an outside worker and exits 3 while answers are missing; --llm codex uses OpenAI."""
    from .backends.llm import ClaudeLLM, CodexLLM, Pending, QueueLLM
    from .exports import export_markdown
    from . import taste
    work = config.DATA/"processed"/"latentself"/"taste"
    if a.action=="mark":
        if not a.title or not a.verdict:
            sys.exit("usage: lself taste mark TITLE {"+",".join(taste.VERDICTS)+"} [--note TEXT]")
        print(json.dumps(taste.mark(work,a.title,a.verdict,a.note or ""),ensure_ascii=False))
        return
    if a.action=="feedback":
        print(taste.feedback_text(taste.load_feedback(work)) or "no feedback yet")
        return
    con = _con()
    make = dict(claude=lambda m,e: ClaudeLLM(), queue=lambda m,e: QueueLLM(work/"queue"),
                codex=lambda m,e: CodexLLM(model=m,effort=e))[a.llm]
    try:
        catalog,stats = taste.build_catalog(con,make(a.reader,"high"),work,a.workers)
    except Pending as exc:
        print(json.dumps(dict(pending=str(exc),queue=str(work/"queue")),ensure_ascii=False))
        sys.exit(3)
    if stats.get("pending"):
        print(json.dumps(dict(pending=stats["pending"],queue=str(work/"queue"),**{k:v for k,v in stats.items() if k!="failures"}),ensure_ascii=False))
        sys.exit(3)
    if catalog is None:
        print(json.dumps(stats,ensure_ascii=False))
        sys.exit(1)
    path = export_markdown(con,config.OUT/"taste"/"作品集.md",taste.render_catalog(catalog))
    stats["catalog"] = str(path)
    if a.action=="recommend":
        background = Path(a.background).expanduser().read_text(encoding="utf-8") if a.background else ""
        try:
            text = taste.build_recs(catalog,make(a.writer,"high"),make(a.checker,"medium"),work,background,a.workers,a.n)
        except Pending as exc:
            print(json.dumps(dict(pending=str(exc),queue=str(work/"queue")),ensure_ascii=False))
            sys.exit(3)
        stats["recommendations"] = str(export_markdown(con,config.OUT/"taste"/"推荐.md",text))
    stats.pop("failures",None)
    print(json.dumps(stats,ensure_ascii=False))


def cmd_facts(a):
    from .backends.embed import Embedder,VL
    from .backends.llm import LocalLLM
    from .fact_merge import merge
    from .fact_review import verify,export_facts,review_sample
    from .facts import extract
    from .search import effective_policy as read_policy
    con = _con()
    if a.action=="extract":
        from .backends.llm import CodexLLM
        result = extract(con,CodexLLM() if a.codex else LocalLLM(),a.limit,workers=a.workers)
    elif a.action=="merge":
        backend = Embedder(read_policy(con).get("text_model",VL))
        result = merge(con,LocalLLM(),backend,a.vectors_only)
    elif a.action=="verify":
        result = verify(con,LocalLLM(),workers=a.workers)
    elif a.action=="slots":
        from .backends.llm import CodexLLM
        from .fact_slots import canonicalize,label,resolve
        llm = CodexLLM() if a.codex else LocalLLM()
        result = label(con,llm,workers=a.workers)
        if not result["failed"] and not result.get("interrupted"):
            result.update(canonical=canonicalize(con,llm))
            result.update(resolve(con))
    elif a.action=="export":
        result = export_facts(con,config.OUT)
    else:
        result = review_sample(con,config.OUT,a.seed,a.label)
    print(json.dumps(result,ensure_ascii=False))
    if result.get("failed") or result.get("interrupted"):
        sys.exit(1)


def cmd_analyze(a):
    from .analysis.report import reports
    result = reports(_con(),config.OUT,a.metric,a.preset)
    print(json.dumps(result,ensure_ascii=False))
    if result["unavailable"]:
        sys.exit(1)


def cmd_interp(a):
    from .interp.commands import dispatch
    result = dispatch(_con(),config.OUT,a)
    print(json.dumps(result,ensure_ascii=False))
    if isinstance(result,dict) and (result.get("failed") or result.get("interrupted")):
        sys.exit(1)


def cmd_features(a):
    from .analysis.report import selected
    from .interp.dashboard import build
    from .interp.encode import Client
    con = _con()
    client = None if a.offline else Client()
    print(json.dumps(build(con,client,selected(con),config.OUT,a.limit),ensure_ascii=False))


def cmd_catalog(a):
    import os
    from .catalog import aliases,import_catalog
    from .film_metadata import enrich,TMDB
    con = _con()
    if a.action=="import":
        source = os.environ.get("LATENTSELF_CATALOG_SRC")
        if not source:
            raise ValueError("set LATENTSELF_CATALOG_SRC to the catalog directory")
        from .tspdt_ids import server_index
        result = import_catalog(con,source,public_index=server_index() if a.public_ids_server else None)
    elif a.action=="enrich":
        result = enrich(con,TMDB(),a.limit)
    else:
        result = aliases(con)
    print(json.dumps(result,ensure_ascii=False))
    if result.get("failed"):
        sys.exit(1)


def cmd_rec(a):
    from .analysis.report import render,selected
    from .backends.embed import Embedder,VL
    from .backends.llm import LocalLLM
    from .exports import export_markdown
    from .film_state import detect,feedback,review
    from .interp.encode import Client
    from .rec_eval import backtest
    from .rec_output import recommend
    from .recommend import representations
    from .search import effective_policy as read_policy
    con = _con()
    if a.action=="detect-watched":
        result = review(con,config.OUT,input if a.label else None) if a.review or a.label else detect(con,LocalLLM(),a.limit)
    elif a.action=="feedback":
        result = feedback(con,a.item,a.preference)
    else:
        model = read_policy(con).get("text_model",VL)
        run = selected(con)
        if a.action=="encode":
            result = representations(con,Embedder(model),Client(),run,a.limit)
        elif a.action=="backtest":
            result = backtest(con,run,model)
            result["path"] = str(export_markdown(con,config.OUT/"analysis"/"P4-BACKTEST.md",
                                 "# 电影回测\n\n"+render(con,result)))
        else:
            result = recommend(con,LocalLLM(),run,model,config.OUT,a.n)
            if not a.json:
                if a.explain:
                    print(Path(result["path"]).read_text())
                else:
                    for row in result["items"]:
                        print(f'{row["rank"]}. {row["title"]}')
                print(f'{result["returned"]}/{result["requested"]} · {result["path"]}')
                return
    print(json.dumps(result,ensure_ascii=False))
    if result.get("failed") or result.get("interrupted"):
        sys.exit(1)


def cmd_topics(a):
    from .analysis.report import analyze
    from .backends.embed import VL
    from .backends.llm import LocalLLM
    from .search import effective_policy as read_policy
    from .topics import build,name_topics
    con = _con()
    if a.action=="build":
        result = build(con,read_policy(con).get("text_model",VL),server=a.compute=="server")
    elif a.action=="name":
        result = name_topics(con,LocalLLM())
    else:
        result = dict(timeline=analyze(con,"timeline"),clusters=analyze(con,"clusters"))
    print(json.dumps(result,ensure_ascii=False))


def cmd_units(a):
    from .units import units,review_paste
    con = _con()
    result = units(con,a.recompute_paste)
    if a.sample_paste or a.label:
        result["review"] = review_paste(con,config.OUT,a.sample_paste or 100,answer=input if a.label else None)
    print(json.dumps(result,ensure_ascii=False))


def cmd_write(a):
    from .read_api import Reader
    from .writing import write,writer
    backend = writer(a.llm)
    print(json.dumps(write(_con(),Reader(config.DB_PATH),backend,config.OUT,a.topic,a.resume),ensure_ascii=False))


def main(argv=None):
    p = argparse.ArgumentParser(prog="lself", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("rec",help="recommend films with traceable evidence and private feedback")
    s.add_argument("--n",type=int,default=20)
    s.add_argument("--json",action="store_true")
    s.add_argument("--explain",action="store_true")
    steps = s.add_subparsers(dest="action")
    det = steps.add_parser("detect-watched")
    det.add_argument("--review",action="store_true")
    det.add_argument("--label",action="store_true")
    det.add_argument("--limit",type=int)
    fb = steps.add_parser("feedback")
    fb.add_argument("item")
    fb.add_argument("preference",choices=("like","dislike","watched","wanted","dismiss"))
    steps.add_parser("backtest")
    steps.add_parser("encode").add_argument("--limit",type=int)
    s.set_defaults(f=cmd_rec)
    s = sub.add_parser("catalog",help="import films and enrich public metadata by identifier")
    s.add_argument("action",choices=("import","enrich","aliases"))
    s.add_argument("--public-ids-server",action="store_true",help="match public ranks to the server's TSPDT workbook index")
    s.add_argument("--limit",type=int)
    s.set_defaults(f=cmd_catalog)
    s = sub.add_parser("features",help="render the private static feature dashboard")
    s.add_argument("action",choices=("build-dashboard",))
    s.add_argument("--limit",type=int)
    s.add_argument("--offline",action="store_true",help="skip the GPU reader: plain excerpts, no token highlights")
    s.set_defaults(f=cmd_features)
    s = sub.add_parser("interp",help="compare readers and encode selected sparse features")
    steps = s.add_subparsers(dest="action",required=True)
    experiment = steps.add_parser("experiment")
    experiment.add_argument("--model",choices=("9b","27b"))
    experiment.add_argument("--precision",choices=("bf16","bf16-offload","int8"))
    experiment.add_argument("--count",type=int,default=2000)
    experiment.add_argument("--layers", type=int, nargs="+", help="reader layers for a screen or confirmation")
    experiment.add_argument("--select",action="store_true")
    encoder = steps.add_parser("encode")
    encoder.add_argument("--answers",action="store_true")
    encoder.add_argument("--limit",type=int)
    steps.add_parser("baseline")
    label = steps.add_parser("label")
    label.add_argument("--limit",type=int)
    for command,stages in ((label,("both","prepare","score")),(experiment,("both","pilot","prepare","score"))):
        command.add_argument("--stage",choices=stages,default="both",
                             help="separate reader inference from LLM labeling on a shared GPU")
    s.set_defaults(f=cmd_interp)
    s = sub.add_parser("topics",help="cluster, name and compare conversation topics")
    s.add_argument("action",choices=("build","name","report"))
    s.add_argument("--compute",choices=("server","local"),default="server",help="where to partition the anonymous neighbor graph")
    s.set_defaults(f=cmd_topics)
    s = sub.add_parser("analyze",help="write private calendar and interpretation reports")
    s.add_argument("metric",choices=("overview","timeline","diff","profile","unnamed","corr","clusters","all"))
    s.add_argument("preset",nargs="?")
    s.set_defaults(f=cmd_analyze)
    s = sub.add_parser("units",help="build chronological episodes and inspect paste classifications")
    s.add_argument("--recompute-paste",action="store_true")
    s.add_argument("--sample-paste",type=int)
    s.add_argument("--label",action="store_true")
    s.set_defaults(f=cmd_units)
    s = sub.add_parser("write",help="build a sourced timeline, edit the outline, then verify a draft")
    s.add_argument("topic")
    s.add_argument("--continue",dest="resume",action="store_true")
    s.add_argument("--llm",choices=("local","claude"),default="local")
    s.set_defaults(f=cmd_write)
    from .mcp_server import main as mcp_main
    sub.add_parser("mcp",help="serve local read-only tools over stdio").set_defaults(f=lambda _:mcp_main())
    s = sub.add_parser("web",help="open the local read-only web app (search, memory, features)")
    s.add_argument("--port",type=int,default=8770)
    s.add_argument("--run",default="9b-bf16-L24-card-turn_self",help="SAE run shown on the features page")
    s.set_defaults(f=lambda a:__import__("latentself.web.server",fromlist=["serve"]).serve(a.port,run=a.run))
    s = sub.add_parser("titles",help="summarize new or changed conversations")
    s.add_argument("--limit",type=int)
    s.set_defaults(f=cmd_titles)
    s = sub.add_parser("digest",help="build cited calendar digests and their dependencies")
    s.add_argument("--level",choices=("month","quarter","year"))
    s.add_argument("--period")
    s.set_defaults(f=cmd_digest)
    s = sub.add_parser("taste",help="catalog discussed works and recommend new ones (Sonnet by default)")
    s.add_argument("--llm",choices=("claude","queue","codex"),default="claude",help="claude: Sonnet via claude -p; queue: files for an outside worker; codex: OpenAI")
    s.add_argument("action",choices=("catalog","recommend","mark","feedback"))
    s.add_argument("title",nargs="?",help="mark: the work's title, as written in 推荐.md")
    s.add_argument("verdict",nargs="?",choices=("like","dislike","seen","want","skip"),help="mark: your verdict")
    s.add_argument("--note",help="mark: why, in a few words (the recommender reads it)")
    s.add_argument("--workers",type=int,default=16)
    s.add_argument("--n",type=int,default=20,help="recommendations per shelf")
    s.add_argument("--reader",default="gpt-6.2-astra")
    s.add_argument("--writer",default="gpt-6.2-astra")
    s.add_argument("--checker",default="gpt-6.2-sol",help="a different model from the writer")
    s.add_argument("--background",help="a text file with the owner's background for the taste profile")
    s.set_defaults(f=cmd_taste)
    s = sub.add_parser("facts",help="extract, reconcile and verify personal facts")
    steps = s.add_subparsers(dest="action",required=True)
    ex = steps.add_parser("extract")
    ex.add_argument("--limit",type=int)
    ex.add_argument("--workers",type=int,default=1,help="concurrent model requests")
    ex.add_argument("--codex",action="store_true",help="send conversations to OpenAI through codex exec instead of the local server")
    steps.add_parser("merge").add_argument("--vectors-only",action="store_true")
    steps.add_parser("verify").add_argument("--workers",type=int,default=1,help="concurrent model requests")
    sl = steps.add_parser("slots",help="label single-valued attribute slots, then end facts a later value replaced")
    sl.add_argument("--codex",action="store_true",help="label with Codex (sends fact texts to OpenAI)")
    sl.add_argument("--workers",type=int,default=1,help="concurrent model requests")
    steps.add_parser("export")
    review = steps.add_parser("review")
    review.add_argument("--seed",type=int,default=42)
    review.add_argument("--label",action="store_true")
    s.set_defaults(f=cmd_facts)
    s = sub.add_parser("search", help="retrieve conversations by keyword and meaning")
    s.add_argument("query",nargs="?")
    s.add_argument("--feature",type=int)
    for flag in ("strict","images","answers","json","expand","all"):
        s.add_argument("--"+flag,action="store_true")
    for flag in ("terms","since","until"):
        s.add_argument("--"+flag)
    s.add_argument("--sort",choices=["time","score"],help="default: score for fast, time for strict")
    s.add_argument("--limit",type=int,default=50,help="conversations to show (--all shows every candidate)")
    s.set_defaults(f=cmd_search)
    from .backends.embed import VL, TEXT
    s = sub.add_parser("eval",help="prepare private comparison pools, review labels or measure acceptance")
    s.add_argument("--queries",type=Path,default=config.DATA/"processed/latentself/eval/queries.yaml")
    group = s.add_mutually_exclusive_group()
    group.add_argument("--index-pool",choices=[VL,TEXT])
    s.add_argument("--pool-source",choices=("gemini","aistudio"),help="limit candidate-vector updates to one source")
    s.add_argument("--review-db",type=Path,help="private stratified review database")
    s.add_argument("--carry-review",type=Path,help="retain owner decisions when preparing a fresh frame")
    s.add_argument("--design",choices=("v1","v2"),default="v2",help="review frame design (v2: 2026-12 rank bands)")
    s.add_argument("--fast-report",action="store_true",help="design-weighted fast metrics without model calls")
    s.add_argument("--batch",type=int,default=30,help="maximum decisions in this session")
    group.add_argument("--photos",action="store_true",help="pick target images in the local browser")
    group.add_argument("--checklist",type=Path,help="write a private read-only HTML checklist to a new file")
    group.add_argument("--prepare",action="store_true")
    group.add_argument("--prepare-photo-review",action="store_true",help="open the local target-photo picker (alias for --photos)")
    group.add_argument("--label",action="store_true")
    group.add_argument("--status",action="store_true",help="show per-source strata, owner decisions and pending counts")
    group.add_argument("--target-photo",nargs=2,metavar=("QUERY_NUMBER","FILE"),
                       help="identify a known target photo by private query number and exact local path")
    group.add_argument("--calibrate",action="store_true")
    group.add_argument("--score-reranker",action="store_true",help="save measured reranker batches before loading the LLM")
    group.add_argument("--extend-pool",action="store_true")
    s.set_defaults(f=cmd_eval)
    s = sub.add_parser("embed", help="index new or changed model inputs")
    s.add_argument("--limit", type=int)
    s.add_argument("--model", choices=[VL,TEXT])
    s.set_defaults(f=cmd_embed)
    s = sub.add_parser("enrich", help="describe images and extract document text")
    s.add_argument("--images", action="store_true")
    s.add_argument("--docs", action="store_true")
    s.add_argument("--source", choices=("gemini","aistudio"))
    s.add_argument("--limit", type=int)
    s.add_argument("--retry-errors", action="store_true")
    s.set_defaults(f=cmd_enrich)
    s = sub.add_parser("ingest"); s.add_argument("--snapshot")
    s.add_argument("--source", choices=("gemini","aistudio","claude"), default="gemini")
    s.set_defaults(f=cmd_ingest)
    s = sub.add_parser("stats"); s.set_defaults(f=cmd_stats)
    s = sub.add_parser("grep"); s.add_argument("text"); s.add_argument("--answers", action="store_true", help="also search Gemini's answers")
    s.add_argument("--images", action="store_true", help="only turns with attachments"); s.add_argument("-n", type=int, default=0, help="show only the latest N")
    s.set_defaults(f=cmd_grep)
    s = sub.add_parser("show"); s.add_argument("conv_id"); s.add_argument("--full", action="store_true"); s.set_defaults(f=cmd_show)
    s = sub.add_parser("open"); s.add_argument("attachment_id"); s.set_defaults(f=cmd_open)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
