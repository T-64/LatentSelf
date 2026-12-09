import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { create } from "zustand"
import Markdown from "react-markdown"
import remarkGfm from "remark-gfm"
import remarkCjkFriendly from "remark-cjk-friendly"
import { Area, AreaChart, CartesianGrid, XAxis, YAxis } from "recharts"
import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, ExternalLink, X } from "lucide-react"
import { toast } from "sonner"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { useConversation, useFeature, useFeatures, useOverview, usePack, type Turn } from "@/lib/api"
import { dot, kindName, num, pad, span, srcOf, wordsRe } from "@/lib/format"
import { Hl } from "@/lib/hl"
import { go, route, useRoute } from "@/lib/route"
import { markText, setSafeHTML } from "@/lib/sanitize"
import { fit, useMap, useResults, useSky, wordsFor, type Star } from "@/store"

/** Packs and the digest open without a route of their own, as on the old page. */
type Side = { kind: "pack"; topic: string; q?: string | null } | { kind: "digest" } | null
export const useSide = create<{ side: Side }>(() => ({ side: null }))
export const openPack = (topic: string, q?: string | null) => useSide.setState({ side: { kind: "pack", topic, q } })
export const openDigest = () => useSide.setState({ side: { kind: "digest" } })

export type Target = { kind: "conv"; id: string; q: string | null } | { kind: "feature"; id: number } | Exclude<Side, null> | null
export function useTarget(): Target {
  const r = useRoute()
  const side = useSide((s) => s.side)
  if (r.path.startsWith("/c/")) return { kind: "conv", id: decodeURIComponent(r.path.slice(3)), q: r.params.get("q") }
  if (r.path === "/features" && r.params.get("f")) return { kind: "feature", id: +r.params.get("f")! }
  return side
}

let cameFromApp = false
addEventListener("hashchange", () => { cameFromApp = true })
export function closeReader() {
  const r = route()
  if (useSide.getState().side) useSide.setState({ side: null })
  if (r.path.startsWith("/c/")) { if (cameFromApp && history.length > 1) history.back(); else go("/") }
  else if (r.params.has("f")) { const p = Object.fromEntries(r.params); delete p.f; go(r.path, p, { replace: true }) }
  useMap.setState({ focus: -1 })
}

export function stepResult(d: number) {
  const r = route(), id = decodeURIComponent(r.path.slice(3)), { ids } = useResults.getState(), i = ids.indexOf(id), next = ids[i + d]
  if (i < 0 || !next) return toast(d > 0 ? "已经是最后一条" : "已经是第一条", { duration: 1400 })
  const q = r.params.get("q")
  go("/c/" + encodeURIComponent(next), q ? { q } : null, { replace: true })
}

/** Header strip + scrolling body. The container (resizable panel or mobile drawer) is the caller's. */
export function Reader({ target }: { target: Exclude<Target, null> }) {
  const body = useRef<HTMLDivElement>(null)
  const [head, setHead] = useState<React.ReactNode>(null)
  const [url, setUrl] = useState<string | null>(null)
  const key = JSON.stringify(target)
  useLayoutEffect(() => { body.current?.scrollTo(0, 0); setUrl(null) }, [key])
  return (
    <div className="paper flex h-full min-h-0 flex-col bg-background text-foreground">
      <div className="flex shrink-0 items-center gap-3 border-b border-border px-6 py-3 font-mono text-[11px] tracking-[.12em] text-muted-foreground">
        <div className="flex min-w-0 flex-1 items-center gap-2 truncate">{head}</div>
        {target.kind === "conv" && <ResultNav id={target.id} />}
        {url && <a href={url} target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1 text-seal hover:underline">原对话 <ExternalLink className="size-3" /></a>}
        <Button variant="ghost" size="icon-sm" aria-label="关闭" onClick={closeReader}><X /></Button>
      </div>
      <div ref={body} className="relative min-h-0 flex-1 overflow-x-hidden overflow-y-auto overscroll-contain px-[clamp(20px,3vw,44px)] pt-7 pb-24" key={key}>
        {target.kind === "conv" && <ConvBody id={target.id} q={target.q} setHead={setHead} setUrl={setUrl} scroller={body} />}
        {target.kind === "feature" && <FeatureBody id={target.id} setHead={setHead} />}
        {target.kind === "pack" && <PackBody topic={target.topic} q={target.q} setHead={setHead} />}
        {target.kind === "digest" && <DigestBody setHead={setHead} />}
      </div>
    </div>
  )
}

function ResultNav({ id }: { id: string }) {
  const ids = useResults((s) => s.ids), i = ids.indexOf(id)
  if (i < 0) return null
  return (
    <span className="flex items-center gap-1">
      <Button variant="ghost" size="icon-xs" disabled={!i} onClick={() => stepResult(-1)} aria-label="上一条 (k)" title="上一条 (k)"><ChevronLeft /></Button>
      <span className="tabular-nums">{i + 1} / {ids.length}</span>
      <Button variant="ghost" size="icon-xs" disabled={i >= ids.length - 1} onClick={() => stepResult(1)} aria-label="下一条 (j)" title="下一条 (j)"><ChevronRight /></Button>
    </span>
  )
}

const Loading = ({ tall = 220 }) => <div className="space-y-4"><Skeleton className="h-11 w-4/5 bg-muted" /><Skeleton className="h-5 w-3/5 bg-muted" /><Skeleton className="bg-muted" style={{ height: tall }} /></div>
const Failed = ({ title, error }: { title: string; error: unknown }) => <div className="py-16 text-center font-serif text-muted-foreground"><b className="mb-2 block text-lg font-normal text-foreground">{title}</b>{String((error as Error)?.message ?? error)}</div>
const Dot = ({ c }: { c: string }) => <i className="inline-block size-2 shrink-0 rounded-full" style={{ background: c }} />
const H1 = ({ children }: { children: React.ReactNode }) => <h1 className="mb-3 font-serif text-[clamp(24px,2.2vw,30px)] leading-snug font-medium text-foreground">{children}</h1>
const Lede = ({ children }: { children: React.ReactNode }) => <p className="mb-5 font-serif text-[15.5px] leading-relaxed text-muted-foreground">{children}</p>
const H5 = ({ children }: { children: React.ReactNode }) => <h5 className="mt-9 mb-3 font-mono text-[10.5px] tracking-[.22em] text-muted-foreground uppercase">{children}</h5>

function starHead(s: Star | undefined, id: string) {
  return s ? <><Dot c={s.col} /><span className="truncate">{s.cat} · {kindName(s.kind)} · {srcOf(id)}</span></> : <span>{srcOf(id)} 对话</span>
}

/* ---------- a conversation ---------- */
function ConvBody({ id, q, setHead, setUrl, scroller }: { id: string; q: string | null; setHead: (n: React.ReactNode) => void; setUrl: (u: string | null) => void; scroller: React.RefObject<HTMLDivElement | null> }) {
  const star = useSky((s) => s.byId.get(id))
  const c = useConversation(id)
  const words = useMemo(() => wordsFor(q), [q])
  useEffect(() => { setHead(starHead(star, id)) }, [star, id, setHead])
  useEffect(() => { setUrl(c.data?.url ?? null) }, [c.data, setUrl])
  useEffect(() => {
    if (!star) return
    useMap.setState({ focus: star.i })
    const m = useMap.getState()
    if (!m.emph || !m.emph.has(star.i)) fit([[star.x, star.y]], 2.6)
    return () => useMap.setState({ focus: -1 })
  }, [star])
  const hits = useMemo(() => c.data && words ? c.data.turns.map((t, i) => words.some((w) => t.prompt.includes(w) || t.answer.includes(w)) ? i : -1).filter((i) => i >= 0) : [], [c.data, words])
  const [at, setAt] = useState(-1)
  const turnEls = useRef<(HTMLDivElement | null)[]>([])
  const stepHit = (d: number) => {
    if (!hits.length) return
    const n = (at + d + hits.length) % hits.length; setAt(n)
    const el = turnEls.current[hits[n]]
    if (el && scroller.current) scroller.current.scrollTo({ top: el.offsetTop - 64, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" })
  }
  useEffect(() => { setAt(-1); if (hits.length) { const t = setTimeout(() => (hits[0] === 0 ? setAt(0) : stepHit(1)), 160); return () => clearTimeout(t) } }, [hits]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if (/INPUT|TEXTAREA/.test((e.target as HTMLElement).tagName) || e.metaKey || e.ctrlKey || e.altKey) return
      if (e.key === "n" || e.key === "N") { e.preventDefault(); stepHit(e.key === "n" ? 1 : -1) }
    }
    addEventListener("keydown", on); return () => removeEventListener("keydown", on)
  })
  if (c.isPending) return <Loading />
  if (c.isError) return <Failed title="打不开" error={c.error} />
  const conv = c.data
  return (
    <article className="fade-in">
      {words && hits.length > 0 && (
        <div className="sticky -top-7 z-10 -mx-2 mb-5 flex items-center gap-2 rounded-lg border border-border bg-card/95 px-3 py-2 font-mono text-[11.5px] text-muted-foreground shadow-sm backdrop-blur">
          <span className="truncate">{words.slice(0, 3).map((w) => `「${w}」`).join("")} 出现在 {hits.length} 轮 · <b className="text-foreground tabular-nums">{at < 0 ? "—" : at + 1}</b> / {hits.length}</span>
          <span className="flex-1" />
          <Button variant="ghost" size="icon-xs" onClick={() => stepHit(-1)} title="上一处 (N)" aria-label="上一处"><ArrowUp /></Button>
          <Button variant="ghost" size="icon-xs" onClick={() => stepHit(1)} title="下一处 (n)" aria-label="下一处"><ArrowDown /></Button>
        </div>
      )}
      <H1><Hl text={conv.title || "（无标题）"} words={words} /></H1>
      {conv.summary && <Lede>{conv.summary}</Lede>}
      <div className="mb-8 flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-muted-foreground">
        <span>{span(conv.first_ts, conv.last_ts)}</span><span>{conv.turns.length} 轮</span>{conv.kinds.map((k) => <span key={k}>#{k}</span>)}
      </div>
      {conv.turns.map((t, i) => <TurnView key={t.id} t={t} words={words} hit={hits.includes(i)} cur={hits[at] === i} ref={(el) => { turnEls.current[i] = el }} />)}
    </article>
  )
}

function TurnView({ t, words, hit, cur, ref }: { t: Turn; words: string[] | null; hit: boolean; cur: boolean; ref: React.Ref<HTMLDivElement> }) {
  const long = t.answer.length > 1400
  const [open, setOpen] = useState(!long)
  return (
    <div ref={ref} className={`relative mb-8 border-l-2 pl-5 transition-colors ${cur ? "border-seal" : hit ? "border-seal/35" : "border-transparent"}`}>
      <div className="mb-1.5 flex justify-between font-mono text-[10.5px] tracking-[.14em] text-muted-foreground"><span>{t.pasted ? "你粘贴的" : "你"}</span><span>{dot(t.ts)} {t.ts?.slice(11, 16)}</span></div>
      <div className={`font-serif text-[16px] leading-[1.85] whitespace-pre-wrap text-foreground ${t.pasted ? "text-muted-foreground" : ""}`}>
        {t.pasted && t.prompt.length > 600
          ? <details><summary className="cursor-pointer font-mono text-[11.5px]">粘贴的内容 · {num(t.prompt.length)} 字</summary><Hl text={t.prompt} words={words} /></details>
          : t.prompt ? <Hl text={t.prompt} words={words} /> : <span className="opacity-50">（无文字）</span>}
      </div>
      {t.files.length > 0 && <div className="mt-2 font-mono text-[11px] text-muted-foreground">附件 · {t.files.join(" · ")}</div>}
      {(t.answer || t.html) && <div className="relative mt-4 rounded-xl bg-card px-5 py-1 ring-1 ring-border">
        <div className={open ? "" : "max-h-[340px] overflow-hidden [mask-image:linear-gradient(#000_70%,transparent)]"}>
          {t.html ? <SafeHTML html={t.html} words={words} /> : <Md text={t.answer} words={words} />}
          {t.answer_omitted > 0 && !t.html && <p className="pb-3 font-serif text-sm opacity-60">（后面还有 {num(t.answer_omitted)} 字，见原对话）</p>}
        </div>
        {!open && <Button variant="link" className="mb-2 px-0 text-seal" onClick={() => setOpen(true)}>展开全文 <ArrowDown /></Button>}
      </div>}
    </div>
  )
}

function SafeHTML({ html, words }: { html: string; words: string[] | null }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const el = ref.current; if (!el) return
    let live = true
    setSafeHTML(el, html).then(() => { if (live) markText(el, wordsRe(words)) })
    return () => { live = false }
  }, [html, words])
  return <div ref={ref} className="prose-paper" />
}

/** Markdown with highlighted words: react-markdown renders it; marks are added to text nodes afterwards. */
function Md({ text, words }: { text: string; words?: string[] | null }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => { if (ref.current) markText(ref.current, wordsRe(words)) }, [text, words])
  return <div ref={ref} className="prose-paper"><Markdown remarkPlugins={[remarkGfm, remarkCjkFriendly]} components={{
    a: ({ href, children }) => <a href={/^https?:/.test(href || "") ? href : undefined} target="_blank" rel="noopener noreferrer">{children}</a>,
    h2: ({ children }) => <h2 id={"h-" + String(children).slice(0, 24)}>{children}</h2>,
  }}>{text}</Markdown></div>
}

/* ---------- a feature (constellation) ---------- */
function mst(pts: Star[]) {
  if (pts.length < 2) return []
  const inT = new Set([0]), edges: [Star, Star][] = []
  while (inT.size < pts.length) {
    let best: [number, number] = [0, 0], bd = 1e9
    for (const i of inT) for (let j = 0; j < pts.length; j++) { if (inT.has(j)) continue; const d = Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y); if (d < bd) { bd = d; best = [i, j] } }
    inT.add(best[1]); edges.push([pts[best[0]], pts[best[1]]])
  }
  return edges
}
const curveConfig = { n: { label: "亮起次数", color: "var(--seal)" } } satisfies ChartConfig

function FeatureBody({ id, setHead }: { id: number; setHead: (n: React.ReactNode) => void }) {
  const f = useFeature(id)
  const list = useFeatures()
  const byId = useSky((s) => s.byId)
  const meta = list.data?.features.find((x) => x.feature === id)
  useEffect(() => { setHead(<span className="text-seal">星座 F-{pad(id, 5)}</span>) }, [id, setHead])
  useEffect(() => {
    if (!f.data) return
    const stars = f.data.stars.map(([cid]) => byId.get(cid)).filter((s): s is Star => !!s).slice(0, 18)
    const sel = useMap.getState().feats.find((x) => x.feature === id) ?? null
    useMap.setState({ selFeat: sel, featHover: -1, emph: new Set(stars.map((s) => s.i)), labels: new Map(), edges: mst(stars) })
    if (stars.length) fit(stars.map((s) => [s.x, s.y]), 5)
    return () => useMap.setState({ selFeat: null, edges: [], emph: null })
  }, [f.data, byId, id])
  if (f.isPending) return <Loading tall={150} />
  if (f.isError) return <Failed title="找不到这个星座" error={f.error} />
  const d = f.data
  const months = d.months.filter(([m]) => /^\d{4}-\d{2}$/.test(m)).map(([m, n]) => ({ m: m.replace("-", "."), n }))
  return (
    <article className="fade-in">
      <H1>{d.label}</H1>
      <Lede>{d.label_note}</Lede>
      <div className="grid grid-cols-2 gap-px overflow-hidden rounded-xl bg-border ring-1 ring-border sm:grid-cols-4">
        {[[meta?.score == null ? "—" : Math.round(meta.score * 100) + "%", "名字的检测分数"], [d.enrich_z.toFixed(1), "特有程度 z"], [(d.freq_self * 100).toFixed(2) + "%", "你的话里"], [(d.freq_base * 100).toFixed(2) + "%", "别人的话里"]].map(([v, t]) =>
          <div key={t} className="bg-card px-4 py-3"><b className="num block text-2xl font-normal text-foreground">{v}</b><span className="text-[12px] text-muted-foreground">{t}</span></div>)}
      </div>
      <H5>光变曲线 · 一共亮起 {num(d.n)} 次</H5>
      {months.length > 0 && <ChartContainer config={curveConfig} className="aspect-auto h-40 w-full">
        <AreaChart data={months} margin={{ left: 0, right: 8, top: 8, bottom: 0 }}>
          <CartesianGrid vertical={false} strokeDasharray="2 4" />
          <XAxis dataKey="m" tickLine={false} axisLine={false} tickMargin={8} minTickGap={28} className="font-mono" />
          <YAxis width={40} tickLine={false} axisLine={false} allowDecimals={false} className="font-mono" />
          <ChartTooltip cursor={false} content={<ChartTooltipContent indicator="line" />} />
          <Area dataKey="n" type="monotone" stroke="var(--color-n)" fill="var(--color-n)" fillOpacity={.1} strokeWidth={1.3} dot={{ r: 2.4, fill: "var(--background)", strokeWidth: 1.2 }} isAnimationActive={false} />
        </AreaChart>
      </ChartContainer>}
      <H5>亮得最强的原话</H5>
      {d.samples.map((s, i) => (
        <div key={i} className="border-b border-border py-3.5 font-serif text-[15px] leading-[1.8]">
          <div className="mb-1 flex items-center justify-between font-mono text-[10.5px] text-muted-foreground">
            <span className="flex items-center gap-2">{dot(s.ts)}<i className="h-0.5 rounded bg-seal/70" style={{ width: Math.min(80, s.act * 6) }} /></span>
            {s.conv_id && <button className="text-seal hover:underline" onClick={() => go("/c/" + encodeURIComponent(s.conv_id!))}>看这段对话 →</button>}
          </div>
          {s.text}{s.omitted ? "…" : ""}
        </div>
      ))}
      {d.together.length > 0 && <>
        <H5>相邻的星座 · 常一起亮</H5>
        <div className="flex flex-wrap gap-2">{d.together.map((t) => (
          <Button key={t.feature} variant="outline" size="sm" className="rounded-full font-serif" onClick={() => go("/features", { ...Object.fromEntries(route().params), f: t.feature })}>
            {t.label || "#" + t.feature}<small className="font-mono text-[10px] text-muted-foreground">{num(t.n)}</small>
          </Button>))}</div>
      </>}
    </article>
  )
}

/* ---------- a memory pack ---------- */
function PackBody({ topic, q, setHead }: { topic: string; q?: string | null; setHead: (n: React.ReactNode) => void }) {
  const p = usePack(topic)
  const ref = useRef<HTMLDivElement>(null)
  const words = useMemo(() => wordsFor(q), [q])
  useEffect(() => { setHead(<span>星表记录 · AI 整理，可能有误</span>) }, [setHead])
  const heads = useMemo(() => [...(p.data?.text ?? "").matchAll(/^## (.+)$/gm)].map((m) => m[1]), [p.data])
  useEffect(() => { if (p.data && q) setTimeout(() => ref.current?.querySelector("mark")?.scrollIntoView({ block: "center", behavior: "smooth" }), 150) }, [p.data, q])
  if (p.isPending) return <Loading tall={300} />
  if (p.isError) return <Failed title="读不出这份记录" error={p.error} />
  return (
    <article ref={ref} className="fade-in">
      {heads.length > 2 && <div className="mb-4 flex flex-wrap gap-1.5">{heads.map((h) => (
        <Button key={h} variant="outline" size="xs" className="rounded-full font-serif" onClick={() => document.getElementById("h-" + h.slice(0, 24))?.scrollIntoView({ behavior: "smooth" })}>{h.slice(0, 16)}</Button>))}</div>}
      <Md text={p.data.text} words={words} />
    </article>
  )
}

function DigestBody({ setHead }: { setHead: (n: React.ReactNode) => void }) {
  const o = useOverview()
  const dg = o.data?.digest
  useEffect(() => { setHead(<span>观测报告 · {dg?.period}</span>) }, [dg, setHead])
  if (!dg) return <Loading />
  return <article className="fade-in"><H1>{dg.period} 回顾</H1><Lede>AI 按季度写的汇总，可能有误。</Lede><Md text={dg.body_md.replace(/\s*\[c:[^\]]+\]/g, "")} /></article>
}
