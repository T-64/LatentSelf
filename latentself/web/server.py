"""Local read-only web app: search, memory packs and SAE features in one page. Binds to loopback only."""
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlparse

from .. import config
from ..read_api import readonly
from ..sources import conversation_url, turn_order

HERE = Path(__file__).parent
STATIC = HERE/"static"  # built by `npm run build` in frontend/
TYPES = {".js":"text/javascript; charset=utf-8",".css":"text/css; charset=utf-8",".svg":"image/svg+xml",".png":"image/png",".woff2":"font/woff2",".json":"application/json"}
DEFAULT_RUN = "9b-bf16-L24-card-turn_self"
ANSWER_CAP = 12000
HTML_CAP = 60000
PAGE = 40


def summaries(con, ids):
    if not ids:
        return {}
    marks = ",".join("?"*len(ids))
    return {r["conv_id"]:dict(r) for r in con.execute(
        f"SELECT conv_id,title,summary,kinds FROM conv_summary WHERE conv_id IN ({marks})",list(ids))}


def kinds(value):
    try:
        return json.loads(value or "[]")
    except ValueError:
        return []


def overview(con):
    total = con.execute("SELECT count(*) n,min(first_ts) first,max(last_ts) last FROM conversation WHERE first_ts!=''").fetchone()
    turns = con.execute("SELECT count(*) n,sum(is_paste=0) own FROM turn").fetchone()
    months = [dict(m=r[0],n=r[1]) for r in con.execute(
        "SELECT substr(first_ts,1,7) m,count(*) FROM conversation WHERE first_ts!='' GROUP BY m ORDER BY m")]
    recent = [dict(r) for r in con.execute("""SELECT c.id conv_id,c.first_ts,c.last_ts,c.n_turns,c.source,s.title,s.summary,s.kinds
        FROM conversation c LEFT JOIN conv_summary s ON s.conv_id=c.id WHERE c.first_ts!=''
        ORDER BY c.last_ts DESC LIMIT 12""")]
    for r in recent:
        r["kinds"] = kinds(r["kinds"])
    themes = Counter(k for (v,) in con.execute("SELECT kinds FROM conv_summary") for k in kinds(v))
    digest = con.execute("SELECT period,body_md FROM digest ORDER BY period DESC LIMIT 1").fetchone()
    return dict(conversations=total["n"],first=total["first"],last=total["last"],turns=turns["n"],own_turns=turns["own"],
                months=months,recent=recent,themes=themes.most_common(12),digest=dict(digest) if digest else None)


def browse(con, kind):
    """Conversations the summarizer filed under one theme, newest first."""
    rows = [dict(r) for r in con.execute("""SELECT c.id conv_id,c.first_ts,c.last_ts,c.n_turns,s.title,s.summary,s.kinds
        FROM conv_summary s JOIN conversation c ON c.id=s.conv_id WHERE EXISTS (SELECT 1 FROM json_each(s.kinds) WHERE value=?)
        ORDER BY c.last_ts DESC""",(kind,))]
    for r in rows:
        r.update(kinds=kinds(r["kinds"]),snippets=[],hits=0)
    return dict(kind=kind,total=len(rows),results=rows[:PAGE*2])


def pack_excerpt(text, size=240):
    """Opening of a pack without its shared header: the first section after the usage note and background."""
    sections = re.split(r"\n(?=## )", text)
    body = next((x for x in sections[1:] if not x.startswith("## 通用背景")), sections[-1])
    lines = [l for l in body.splitlines() if l.strip() and not l.startswith(("#", ">"))]
    return tidy(" ".join(lines))[:size]


def tidy(text):
    """Drop citation markers and confidence stars that only make sense inside the pack."""
    text = re.sub(r"\[(?:i|A|C|c|PROFILE)[^\]]{0,60}\]|★+|\*\*", "", text)
    text = re.sub(r"[，,、]\s*(?=[，,；;）)])", "", text)
    text = re.sub(r"[（(][，,；; ]*[）)]", "", text)
    text = re.sub(r"(^|\s)- ", r"\1· ", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def memory_packs(root, query=None):
    """Topic packs (<root>/<topic>/MEMORY.md). With a query, only packs that mention it, best first."""
    packs = []
    for path in sorted(Path(root).glob("*/MEMORY.md")):
        topic = path.parent.name
        if topic.startswith("_"):
            continue
        text = path.read_text(errors="replace")
        if query:
            hits = text.count(query) + 20*(query in topic)
            if not hits:
                continue
        else:
            hits = 0
        at = text.find(query) if query else -1
        if query and query in topic:
            tail = text.rstrip()[-400:]
            excerpt = tail[tail.find("\n")+1:] if "\n" in tail else tail
        else:
            excerpt = text[max(0,at-60):at+180] if at>=0 else pack_excerpt(text)
        packs.append(dict(topic=topic,hits=hits,chars=len(text),excerpt=tidy(excerpt)))
    return sorted(packs,key=lambda p:(-p["hits"],p["topic"]))


def memory_pack(root, topic):
    names = {p.parent.name:p for p in Path(root).glob("*/MEMORY.md")}
    if topic not in names:
        raise KeyError(topic)
    return dict(topic=topic,text=names[topic].read_text(errors="replace"))


def literal_conversations(con, query, ids, *, own=False):
    """Conversations whose text contains the query verbatim (FTS phrase matching misses unsegmented Chinese)."""
    found = set()
    for start in range(0,len(ids),400):
        part = ids[start:start+400]
        marks = ",".join("?"*len(part))
        sql = f"""SELECT DISTINCT tc.conv_id FROM turn_conv tc JOIN turn t ON t.id=tc.turn_id
            WHERE tc.conv_id IN ({marks}) AND (""" + ("t.is_paste=0 AND instr(t.prompt,?)>0)" if own else
            "instr(t.prompt,?)>0 OR EXISTS (SELECT 1 FROM answer a WHERE a.turn_id=t.id AND instr(a.text,?)>0))")
        found.update(r[0] for r in con.execute(sql,[*part,query] if own else [*part,query,query]))
    return found


# Words that carry the question, not its topic. Two-character ones split anywhere; single characters only
# split where they cannot be part of a word (particles) or are trimmed from the ends of a chunk.
STOP_SPLIT = sorted("""怎么样 怎么办 怎么 如何 为什么 为啥 什么样 什么 哪些 哪个 哪里 是否 是不是 应该 可以 能不能 能否 有没有
    有什么 关于 一下 一些 还是 或者 以及 我的 我们 你们 他们 自己 这个 那个 这些 那些 就是 但是 因为 所以 如果 的话
    之前 之后 时候 的 了 吗 呢 吧 啊 呀 嘛""".split(),key=len,reverse=True)
STOP_EDGE = set("我你他她它这那和与跟及在要想会能是有对把被给让就都也还又很太更最学去做用看买找说问")


def split_terms(query, con=None):
    """Topic words of a question, for when the whole phrase is too specific: 怎么学德语 → 德语.
    With a database, candidates the user has never typed (at least twice) are dropped, so a wrongly trimmed
    word such as 习方法 (from 学习方法) does not survive."""
    if con is not None:
        from ..search import matching_turns
        typed = lambda t: len(matching_turns(con,t)[:2]) >= 2
    else:
        typed = lambda t: False
    candidates = []
    for chunk in re.split(r"[\s,，。.!！?？、;；:：/|\"'“”‘’()（）]+",query):
        if not chunk:
            continue
        if not re.search(r"[\u3400-\u9fff]",chunk):
            if len(chunk) >= 2:
                candidates.append(chunk)
            continue
        for word in STOP_SPLIT:
            chunk = chunk.replace(word," ")
        for raw in chunk.split():
            part = raw
            while part and part[0] in STOP_EDGE:
                part = part[1:]
            while part and part[-1] in STOP_EDGE:
                part = part[:-1]
            # Trim only when the untrimmed chunk is not something the user actually wrote.
            for piece in (raw,) if part == raw or typed(raw) else (raw,part):
                if len(piece) >= 2:
                    candidates.append(piece)
                    if len(piece) >= 3:
                        candidates += [x for x in (piece[:2],piece[-2:]) if x[0] not in STOP_EDGE and x[-1] not in STOP_EDGE]
    terms = [t for t in dict.fromkeys(candidates) if t != query]
    if con is not None:
        terms = [t for t in terms if typed(t)]
    return terms[:8]


def search_page(con, query, *, own=False, sort="score", since=None, retrieve=None):
    from ..search import search
    retrieve = retrieve or search
    result = retrieve(con,query,since=since,own_only=own,sort="score")
    split = []
    if len(result["results"]) < 12 and (terms := split_terms(query,con)):
        wider = retrieve(con,query,since=since,own_only=own,sort="score",terms=terms)
        if len(wider["results"]) > len(result["results"]):
            result, split = wider, terms
    rows = result["results"]
    words = [query,*split]
    meta = summaries(con,[r["conv_id"] for r in rows])
    turn_ids = [s["turn_id"] for r in rows for s in r["snippets"]]
    pasted = set()
    for start in range(0,len(turn_ids),500):
        part = turn_ids[start:start+500]
        pasted.update(r[0] for r in con.execute(
            f"SELECT id FROM turn WHERE is_paste=1 AND id IN ({','.join('?'*len(part))})",part))
    for r in rows:
        m = meta.get(r["conv_id"],{})
        r.update(title=m.get("title") or r["first_prompt"][:40],summary=m.get("summary") or "",kinds=kinds(m.get("kinds")))
        for s in r["snippets"]:
            s["pasted"] = s["turn_id"] in pasted
        # Fused rank scores sit near 1/60 per route; a title or summary mention is worth roughly one route.
        bonus = 0.03*any(w in r["title"] for w in words) + 0.015*any(w in r["summary"] for w in words)
        if r["snippets"] and all(s["pasted"] for s in r["snippets"]):
            bonus -= r["score"]/2
        r["rank"] = r["score"]+bonus
    said = set()
    for w in [query,*[t for t in split if len(t)>=2]][:6]:
        said |= literal_conversations(con,w,[r["conv_id"] for r in rows if r["conv_id"] not in said],own=own)
    for r in rows:
        r["literal"] = r["conv_id"] in said or any(w in r["title"] or w in r["summary"] for w in words)
    if sort=="time":
        # Newest-first over everything would surface weak vector neighbours; keep conversations that say the words.
        literal = [r for r in rows if r["literal"]]
        rows = literal or sorted(rows,key=lambda r:-r["rank"])[:PAGE]
        rows.sort(key=lambda r:(r["last_ts"],r["conv_id"]),reverse=True)
    else:
        rows.sort(key=lambda r:-r["rank"])
    for r in rows:
        r.pop("first_prompt",None)
        r.pop("images",None)
    return dict(query=query,notices=result["notices"],total=len(rows),results=rows[:PAGE],split=split)


def conversation(con, cid):
    head = con.execute("SELECT id,source,first_ts,last_ts,n_turns FROM conversation WHERE id=?",(cid,)).fetchone()
    if not head:
        raise KeyError(cid)
    meta = summaries(con,[cid]).get(cid,{})
    turns = []
    for t in con.execute(f"""SELECT t.id,t.ts,t.kind,t.prompt,t.is_paste FROM turn t JOIN turn_conv tc ON tc.turn_id=t.id
            WHERE tc.conv_id=? ORDER BY {turn_order(con,cid)}""",(cid,)):
        row = con.execute("SELECT html,text FROM answer WHERE turn_id=? ORDER BY draft_idx LIMIT 1",(t["id"],)).fetchone()
        # The stored plain text drops some inline spans; the page sanitizes and renders the HTML instead.
        html = (row["html"] or "") if row else ""
        answer = (row["text"] or "") if row else ""
        files = [a[0] for a in con.execute("SELECT coalesce(orig_name,caption,'附件') FROM attachment WHERE turn_id=? ORDER BY pos",(t["id"],))]
        turns.append(dict(id=t["id"],ts=t["ts"],prompt=t["prompt"],pasted=bool(t["is_paste"]),files=files,
                          answer=answer[:ANSWER_CAP],answer_omitted=max(0,len(answer)-ANSWER_CAP),
                          html=html if len(html)<=HTML_CAP else ""))
    return dict(dict(head),title=meta.get("title"),summary=meta.get("summary"),kinds=kinds(meta.get("kinds")),
                url=conversation_url(con,cid),turns=turns)


class Features:
    """Feature list and detail pages. Co-activation needs one pass over millions of rows, so it loads once, lazily."""
    def __init__(self, db_path, run, sky=None):
        self.db_path, self.run, self.sky = db_path, run, sky
        self.lock = threading.Lock()
        self.place_lock = threading.Lock()
        self._together = None
        self._listing = None
        self._places = None

    def places(self):
        """Where each feature sits on the star map; None until the map exists."""
        if self.sky is None or self.sky.get() is None:
            return None
        with self.place_lock:
            if self._places is None:
                from .sky import feature_stars
                con = readonly(self.db_path)
                try:
                    self._places = feature_stars(con,self.run,self.sky.get())
                finally:
                    con.close()
            return self._places

    def listing(self, con):
        if self._listing is None:
            self._listing = self._list(con)
        places = self.places() or {}
        rows = [dict(r,**{k:v for k,v in places.get(r["feature"],{}).items() if k!="stars"}) for r in self._listing["features"]]
        return dict(self._listing,features=rows,placed=bool(places))

    def _list(self, con):
        from ..interp.dashboard import detection_scores
        scores = detection_scores(con,self.run)
        rows = [dict(r) for r in con.execute("""WITH n AS (SELECT a.feature,count(*) AS n FROM sae_act a
            JOIN turn t ON t.id=a.unit_id WHERE a.run_id=? AND t.is_paste=0 GROUP BY a.feature)
            SELECT f.feature,f.label,f.label_note,f.enrich_z,f.freq_self,f.freq_base,n.n FROM feature f JOIN n USING(feature)
            WHERE f.run_id=? AND f.label IS NOT NULL AND n.n>=5 ORDER BY f.enrich_z DESC""",(self.run,self.run))]
        for r in rows:
            r["score"],r["method"] = scores.get(r["feature"],(None,None))
        return dict(run=self.run,features=rows)

    def together(self):
        with self.lock:
            if self._together is None:
                con = readonly(self.db_path)
                units_of,features_of = {},{}
                for unit,f in con.execute("SELECT unit_id,feature FROM sae_act WHERE run_id=?",(self.run,)):
                    units_of.setdefault(f,[]).append(unit)
                    features_of.setdefault(unit,[]).append(f)
                con.close()
                self._together = (units_of,features_of)
            return self._together

    def detail(self, con, feature):
        from ..analysis.report import search_feature
        row = con.execute("SELECT feature,label,label_note,enrich_z,freq_self,freq_base FROM feature WHERE run_id=? AND feature=?",
                          (self.run,feature)).fetchone()
        if not row:
            raise KeyError(feature)
        hits = search_feature(con,self.run,feature)
        own = [h for h in hits if h["prompt"]]
        months = Counter((h["ts"] or "")[:7] or "未知" for h in hits)
        units_of,features_of = self.together()
        co = Counter(o for u in units_of.get(feature,[]) for o in features_of[u] if o!=feature).most_common(10)
        labels = dict(con.execute(f"SELECT feature,label FROM feature WHERE run_id=? AND feature IN ({','.join('?'*len(co)) or 'NULL'})",
                                  [self.run,*[f for f,_ in co]]))
        place = (self.places() or {}).get(feature,{})
        return dict(dict(row),n=len(hits),months=sorted(months.items()),stars=place.get("stars",[]),
                    samples=[dict(text=h["prompt"][:500],omitted=max(0,len(h["prompt"])-500),ts=h["ts"],act=h["act"],
                                  conv_id=h["conv_id"],url=h["url"]) for h in own[:16]],
                    together=[dict(feature=f,label=labels.get(f),n=n) for f,n in co])


def recommendations(work):
    """The latest checked recommendations, the owner's verdicts, and each cited work's own words from the catalog."""
    from .. import taste
    work = Path(work)
    latest = work/"recs-latest.json"
    if not latest.is_file():
        return dict(empty=True)
    data = json.loads(latest.read_text(encoding="utf-8"))
    catalog_file = work/"catalog.json"
    catalog = json.loads(catalog_file.read_text(encoding="utf-8")) if catalog_file.is_file() else {}
    met = {}
    for domain,group in catalog.items():
        for e in group["items"]:
            for name in (e["title"],e.get("original_title") or ""):
                if taste.norm(name):
                    met.setdefault(taste.norm(name),dict(title=e["title"],domain=taste.DOMAINS.get(domain,domain),
                        status=taste.STATUS.get(e["status"],e["status"]),quotes=e["quotes"][:2],
                        impressions=e["impressions"][:280],sources=e["sources"][:2]))
    verdicts = {taste.norm(f["title"]):f for f in taste.load_feedback(work)}
    for shelf in data["shelves"]:
        for r in shelf["kept"]:
            r["met"] = [met[taste.norm(t)] for t in r.get("evidence",[]) if taste.norm(t) in met]
            r["feedback"] = verdicts.get(taste.norm(r["title"]))
    data["verdicts"] = taste.VERDICTS
    data["counts"] = {taste.DOMAINS.get(d,d):len(g["items"]) for d,g in catalog.items()}
    return data


def make_handler(db_path, memory_root, features, sky=None, explainer=None, taste_work=None):

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, kind="application/json; charset=utf-8", cache="no-store"):
            try:
                self.send_response(code)
                self.send_header("Content-Type",kind)
                self.send_header("Content-Length",str(len(body)))
                self.send_header("Cache-Control",cache)
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page dropped a stale request (typing a new search aborts the old one)

        def local(self):
            # Refuse DNS-rebinding requests: a page on another site may resolve its own name to 127.0.0.1.
            host = (self.headers.get("Host") or "").rsplit(":",1)[0]
            return host in ("127.0.0.1","localhost")

        def do_POST(self):
            """The one write: the owner's verdict on a recommendation, saved next to the recommender's cache."""
            origin = urlparse(self.headers.get("Origin") or "")
            if (not self.local() or origin.hostname not in ("127.0.0.1","localhost")
                    or not (self.headers.get("Content-Type") or "").startswith("application/json")):
                return self.send(403,b'{"error":"forbidden"}')
            if urlparse(self.path).path!="/api/recs/feedback" or taste_work is None:
                return self.send(404,b'{"error":"not found"}')
            from .. import taste
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if not 0<size<=4096:
                    raise ValueError("body too large")
                body = json.loads(self.rfile.read(size))
                title,verdict,note = str(body["title"]).strip(),str(body["verdict"]),str(body.get("note") or "")[:300]
                if not 0<len(title)<=200:
                    raise ValueError("invalid title")
                saved = taste.mark(taste_work,title,verdict,note)
            except (KeyError,TypeError,ValueError) as e:
                return self.send(400,json.dumps({"error":str(e)},ensure_ascii=False).encode())
            self.send(200,json.dumps(saved,ensure_ascii=False).encode())

        def do_GET(self):
            if not self.local():
                return self.send(403,b'{"error":"forbidden host"}')
            url = urlparse(self.path)
            q = {k:v[-1] for k,v in parse_qs(url.query).items()}
            if url.path in ("/","/index.html"):
                index = STATIC/"index.html"
                if not index.is_file():
                    return self.send(503,b"frontend not built: run npm install && npm run build in frontend/","text/plain; charset=utf-8")
                return self.send(200,index.read_bytes(),"text/html; charset=utf-8")
            if url.path.startswith("/assets/"):
                # Built files only: resolve inside static/assets and refuse anything that escapes it.
                root = (STATIC/"assets").resolve()
                f = (root/url.path[len("/assets/"):]).resolve()
                if not f.is_relative_to(root) or not f.is_file() or f.suffix not in TYPES:
                    return self.send(404,b'{"error":"not found"}')
                return self.send(200,f.read_bytes(),TYPES[f.suffix],cache="public, max-age=31536000, immutable")
            if url.path=="/api/recs":
                # Reads the recommender's files only; the database stays closed.
                data = recommendations(taste_work) if taste_work else dict(empty=True)
                return self.send(200,json.dumps(data,ensure_ascii=False).encode())
            con = readonly(db_path)
            try:
                if url.path=="/api/overview":
                    data = overview(con)
                elif url.path=="/api/sky":
                    from .sky import stars
                    positions = sky.get() if sky else None
                    data = dict(stars=stars(con,positions)) if positions else dict(pending=True,error=sky.error if sky else "no map")
                elif url.path=="/api/search":
                    query = q.get("q","").strip()
                    if not query:
                        raise ValueError("empty query")
                    data = search_page(con,query,own=q.get("own")=="1",sort=q.get("sort","score"),since=q.get("since") or None)
                    data["memory"] = memory_packs(memory_root,query)[:4]
                elif url.path=="/api/peek":
                    from .explain import peek
                    query = q.get("q","").strip()
                    if not query:
                        raise ValueError("empty query")
                    data = peek(con,query,memory_root,features)
                elif url.path in ("/api/explain","/api/explain/sample"):
                    if explainer is None or (sky and sky.get() is None):
                        data = dict(pending=True)
                    else:
                        data = explainer.page(con) if url.path=="/api/explain" else explainer.sample(con)
                elif url.path=="/api/explain/search":
                    from .explain import search_trace
                    query = q.get("q","").strip()
                    if not query:
                        raise ValueError("empty query")
                    data = search_trace(con,query)
                elif url.path=="/api/browse":
                    data = browse(con,q.get("kind",""))
                elif url.path=="/api/conversation":
                    data = conversation(con,q.get("id",""))
                elif url.path=="/api/memory":
                    data = memory_pack(memory_root,q["topic"]) if q.get("topic") else dict(packs=memory_packs(memory_root))
                elif url.path=="/api/features":
                    data = features.listing(con)
                elif url.path=="/api/feature":
                    data = features.detail(con,int(q.get("id","-1")))
                else:
                    return self.send(404,b'{"error":"not found"}')
            except KeyError as e:
                return self.send(404,json.dumps({"error":f"not found: {e}"},ensure_ascii=False).encode())
            except ValueError as e:
                return self.send(400,json.dumps({"error":str(e)},ensure_ascii=False).encode())
            finally:
                con.close()
            self.send(200,json.dumps(data,ensure_ascii=False).encode())

    return Handler


def serve(port=8770, *, db_path=None, memory_root=None, run=DEFAULT_RUN):
    db_path = db_path or config.DB_PATH
    memory_root = memory_root or config.MEMORY
    from .sky import Sky
    sky = Sky(db_path,Path(db_path).parent/"web")
    features = Features(db_path,run,sky)
    from .explain import Explainer
    explainer = Explainer(db_path,sky,features,memory_root)

    def warm():
        sky.load()
        features.places()
        features.together()
    threading.Thread(target=warm,daemon=True).start()
    taste_work = Path(db_path).parent/"taste"
    server = ThreadingHTTPServer(("127.0.0.1",port),make_handler(db_path,memory_root,features,sky,explainer,taste_work))
    print(f"LatentSelf → http://127.0.0.1:{port}",flush=True)
    server.serve_forever()
