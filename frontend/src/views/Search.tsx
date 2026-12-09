import { useEffect, useMemo, useRef, useState } from "react"
import { RotateCw } from "lucide-react"
import { toast } from "sonner"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Toggle } from "@/components/ui/toggle"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { Empty, Panel, Rows, Sec } from "@/components/Panel"
import { SearchBox } from "@/components/SearchBox"
import { openPack } from "@/components/Reader"
import { useBrowse, useSearch, type Result } from "@/lib/api"
import { kc, kindName, num, pad, span } from "@/lib/format"
import { Hl } from "@/lib/hl"
import { remember } from "@/lib/recent"
import { go, type Route } from "@/lib/route"
import { fit, pulse, useMap, useResults, useSky, type Star } from "@/store"
import { cn } from "@/lib/utils"

const iso = (days: number) => new Date(Date.now() + days * 864e5).toISOString().slice(0, 10)
const pill = "h-7 rounded-full border-hair2 bg-transparent px-3 font-serif text-[13px] text-soft hover:bg-accent hover:text-ink data-[pressed]:border-amber/60 data-[pressed]:bg-amber/10 data-[pressed]:text-amber"

/** Light the result stars, number the first 30, frame them, and remember the order for j/k in the reader. */
function useShowResults(rows: Result[] | undefined, q: string, { trail = false, fitTo }: { trail?: boolean; fitTo?: Star[] } = {}) {
  const byId = useSky((s) => s.byId)
  useEffect(() => {
    if (!rows || !byId.size) return
    const placed = rows.map((r, i) => [byId.get(r.conv_id), pad(i + 1)] as const).filter((p): p is [Star, string] => !!p[0]).slice(0, 60)
    const months = new Map<string, number>()
    placed.forEach(([s]) => months.set(s.first.slice(0, 7), (months.get(s.first.slice(0, 7)) ?? 0) + 1))
    useMap.setState({
      emph: new Set((fitTo ?? placed.map(([s]) => s)).map((s) => s.i)), labels: new Map(placed.slice(0, 30).map(([s, no]) => [s.i, no])),
      path: trail ? placed.map(([s]) => s).toSorted((a, b) => a.tl - b.tl) : [], matchMonths: months,
    })
    pulse(placed.map(([s]) => s.i))
    useResults.setState({ ids: rows.map((r) => r.conv_id), q })
    const target = fitTo ?? placed.slice(0, 14).map(([s]) => s)
    if (target.length) fit(target.map((s) => [s.x, s.y]), fitTo ? 1.4 : 4)
    return () => useMap.setState({ emph: null, labels: new Map(), path: [], matchMonths: null })
  }, [rows, byId, q, trail, fitTo])
}

function ResultList({ rows, words }: { rows: Result[]; words: string[] | null }) {
  const byId = useSky((s) => s.byId)
  const [kind, setKind] = useState<string | null>(null)
  const [sel, setSel] = useState(-1)
  const refs = useRef<(HTMLButtonElement | null)[]>([])
  const kinds = useMemo(() => [...Map.groupBy(rows, (r) => byId.get(r.conv_id)?.kind ?? "其他")].map(([k, a]) => [k, a.length] as const)
    .sort((a, b) => Number(a[0] === "其他") - Number(b[0] === "其他") || b[1] - a[1]), [rows, byId])
  const shown = kind ? rows.filter((r) => (byId.get(r.conv_id)?.kind ?? "其他") === kind) : rows
  useEffect(() => { setKind(null); setSel(-1) }, [rows])
  useEffect(() => {
    if (!kind) return
    const keep = shown.map((r) => byId.get(r.conv_id)).filter((s): s is Star => !!s)
    useMap.setState({ emph: new Set(keep.map((s) => s.i)) }); pulse(keep.slice(0, 40).map((s) => s.i))
    if (keep.length) fit(keep.slice(0, 20).map((s) => [s.x, s.y]), 4)
  }, [kind]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if (/INPUT|TEXTAREA/.test((e.target as HTMLElement).tagName) || e.metaKey || e.ctrlKey || e.altKey || location.hash.startsWith("#/c/")) return
      const d = e.key === "j" || e.key === "ArrowDown" ? 1 : e.key === "k" || e.key === "ArrowUp" ? -1 : 0
      if (d) {
        e.preventDefault()
        const n = Math.max(0, Math.min(shown.length - 1, sel + d)); setSel(n)
        refs.current[n]?.scrollIntoView({ block: "nearest", behavior: "smooth" })
        const s = byId.get(shown[n]?.conv_id); useMap.setState({ hover: s ? s.i : -1 })
      } else if (e.key === "Enter" && sel >= 0) refs.current[sel]?.click()
    }
    addEventListener("keydown", on); return () => removeEventListener("keydown", on)
  })
  if (!rows.length) return <Empty title="这片天空里没有找到">换个说法，或关掉「只看我说的话」</Empty>
  const q = words?.[0]
  return <>
    {kinds.length > 1 && <ToggleGroup value={kind ? [kind] : []} onValueChange={(v) => setKind(v[0] ?? null)} className="flex-wrap gap-1.5 px-1 pb-2" spacing={1}>
      {kinds.map(([k, n]) => <ToggleGroupItem key={k} value={k} variant="outline" className={cn(pill, "h-6 gap-1.5 px-2.5 text-[12px]", kind && kind !== k && "opacity-45")}>
        <i className="size-1.5 rounded-full" style={{ background: kc(k) }} />{kindName(k)}<small className="font-mono text-[10px] text-dim">{n}</small>
      </ToggleGroupItem>)}
    </ToggleGroup>}
    {shown.map((r, i) => {
      const s = byId.get(r.conv_id), no = rows.indexOf(r), snip = r.snippets?.[0]
      return (
        <button key={r.conv_id} ref={(el) => { refs.current[i] = el }} onClick={() => go("/c/" + encodeURIComponent(r.conv_id), q ? { q } : null)}
          onPointerEnter={() => s && useMap.setState({ hover: s.i })} onPointerLeave={() => useMap.setState({ hover: -1 })}
          style={{ animationDelay: `${Math.min(i, 14) * 35}ms` }}
          className={cn("rise group grid w-full grid-cols-[30px_1fr] gap-3 rounded-xl px-3 py-3 text-left transition-colors hover:bg-accent", sel === i && "bg-accent ring-1 ring-amber/40")}>
          <span className={cn("pt-0.5 font-mono text-[11px] text-amber", (!s || no >= 60) && "text-dim/50")}>{s && no < 60 ? pad(no + 1) : "··"}</span>
          <div className="min-w-0">
            <span className="flex items-center gap-2 font-mono text-[10.5px] text-dim"><i className="size-1.5 rounded-full" style={{ background: kc(s?.kind) }} />{span(r.first_ts, r.last_ts)} · {r.n_turns} 轮</span>
            <b className="mt-0.5 block font-serif text-[15.5px] leading-snug font-normal text-ink"><Hl text={r.title || "（无标题）"} words={words} /></b>
            <p className="mt-1 line-clamp-2 text-[13px] leading-relaxed text-dim">
              {snip ? <><span className={cn("mr-1.5 rounded px-1 py-px font-mono text-[10px]", snip.pasted ? "bg-[#8aa7d8]/15 text-[#8aa7d8]" : "bg-amber/12 text-amber")}>{snip.pasted ? "粘贴" : "你"}</span><Hl text={snip.text} words={words} /></> : <Hl text={r.summary} words={words} />}
            </p>
          </div>
        </button>
      )
    })}
  </>
}

export function SearchView({ route }: { route: Route }) {
  const p = route.params, q = p.get("q") || "", own = p.get("own") === "1", sort = p.get("sort") || "score", since = p.get("since") || ""
  const nav = (o: Record<string, string>) => go("/search", { q, own: own ? "1" : "0", sort, since, ...o })
  const ranges: [string, string][] = [["", "全部"], [iso(-365), "近一年"], [iso(-90), "近三月"]]
  const cur = ranges.find((r) => r[0] === since) ? since : ""
  const res = useSearch({ q, own, sort, since })
  const [secs, setSecs] = useState(0)
  useEffect(() => { document.title = q + " · LatentSelf"; remember(q) }, [q])
  useEffect(() => {
    if (!res.isFetching) return
    const t0 = performance.now(), id = setInterval(() => setSecs((performance.now() - t0) / 1000), 100)
    return () => clearInterval(id)
  }, [res.isFetching])
  useEffect(() => { if (res.isError) toast.error("搜索没有完成：" + (res.error as Error).message) }, [res.isError, res.error])
  const d = res.data
  useEffect(() => { if (d?.split?.length) useResults.getState().split.set(q, d.split) }, [d, q])
  const words = useMemo(() => [q, ...(d?.split ?? [])], [q, d])
  useShowResults(d?.results, q, { trail: sort === "time" })
  const offline = d?.notices.some((n) => n.includes("向量服务不可用"))
  const notes = d?.notices.filter((n) => !n.startsWith("仅关键词检索") && !n.includes("向量服务不可用")) ?? []

  return (
    <Panel eyebrow="观测日志 · Observation" title={<q className="before:content-['「'] after:content-['」']">{q}</q>}
      sub={d ? <>{sort === "time" ? <><b className="font-normal text-soft">{num(d.total)}</b> 段对话说到它，最近的在前；虚线按时间连起来</> : <><b className="font-normal text-soft">{num(d.total)}</b> 段相关对话{d.total > d.results.length && `，列出前 ${d.results.length} 段`}</>} · {secs.toFixed(1)} 秒
        {offline && <Tooltip><TooltipTrigger render={<Badge variant="outline" className="ml-2 h-5 border-amber/40 font-mono text-[10px] text-amber" />}>仅关键词</TooltipTrigger>
          <TooltipContent className="max-w-60">语义检索的服务没有连上：意思相近但用词不同的对话可能漏掉。</TooltipContent></Tooltip>}</> : res.isFetching ? `扫描中 · ${secs.toFixed(1)} 秒` : "正在对准…"}
      tools={<>
        <div className="mt-2"><SearchBox initial={q} onSubmit={(v) => nav({ q: v })} /></div>
        <div className="mt-3 flex flex-wrap items-center gap-1.5">
          <Toggle variant="outline" className={pill} pressed={own} onPressedChange={() => nav({ own: own ? "0" : "1" })}>只看我说的话</Toggle>
          <ToggleGroup value={[sort]} onValueChange={(v) => v[0] && nav({ sort: v[0] })} spacing={1} className="gap-1.5">
            {[["score", "相关"], ["time", "最新"]].map(([v, t]) => <ToggleGroupItem key={v} value={v} variant="outline" className={pill}>{t}</ToggleGroupItem>)}
          </ToggleGroup>
          <ToggleGroup value={[cur]} onValueChange={(v) => v.length && nav({ since: v[0] })} spacing={1} className="gap-1.5">
            {ranges.map(([v, t]) => <ToggleGroupItem key={t} value={v} variant="outline" className={pill}>{t}</ToggleGroupItem>)}
          </ToggleGroup>
        </div>
      </>}>
      {res.isPending ? <><div className="flex items-center gap-2 px-3 pt-1 font-mono text-[11px] text-dim"><i className="size-1.5 animate-pulse rounded-full bg-amber" />扫描星图 · 关键词 · 拆词 · 融合排序</div><Rows /></>
        : res.isError ? <Empty title="观测失败">{(res.error as Error).message}<br /><Button variant="outline" size="sm" className="mt-4 rounded-full" onClick={() => res.refetch()}><RotateCw />再试一次</Button></Empty>
        : <>
          {d!.split?.length > 0 && <p className="px-3 pb-2 text-[12.5px] leading-relaxed text-dim">整句太具体，又按这些词找了一遍：{d!.split.map((t) =>
            <button key={t} className="mx-0.5 rounded-full border border-hair2 px-2 py-px font-serif text-soft hover:border-amber hover:text-amber" onClick={() => nav({ q: t })}>{t}</button>)}</p>}
          {notes.map((n) => <p key={n} className="px-3 pb-2 font-mono text-[11px] leading-relaxed text-dim">{n}</p>)}
          <ResultList rows={d!.results} words={words} />
          {d!.memory.length > 0 && <><Sec>星表里的相关记录</Sec>{d!.memory.map((m) => (
            <button key={m.topic} onClick={() => openPack(m.topic, q)} className="block w-full rounded-xl border border-hair px-4 py-3 text-left transition-colors hover:border-amber/50 hover:bg-accent [&+&]:mt-2">
              <b className="font-serif text-[15px] font-normal text-ink">{m.topic}</b>
              <small className="ml-2 font-mono text-[10.5px] text-dim">{m.hits >= 20 ? "主题匹配" : `提到 ${m.hits} 次`} · {num(m.chars)} 字 · AI 整理</small>
              <p className="mt-1 line-clamp-2 text-[12.5px] leading-relaxed text-dim"><Hl text={m.excerpt.replace(/[#>*|]/g, " ")} words={words} /></p>
            </button>))}</>}
        </>}
    </Panel>
  )
}

export function BrowseView({ route }: { route: Route }) {
  const k = route.params.get("k") || ""
  const stars = useSky((s) => s.stars)
  const all = useMemo(() => stars.filter((s) => s.kind === k), [stars, k])
  const res = useBrowse(k)
  useEffect(() => { document.title = kindName(k) + " · LatentSelf" }, [k])
  useShowResults(res.data?.results, "", { fitTo: all })
  useEffect(() => { if (res.data) useMap.setState({ labels: new Map() }) }, [res.data])
  return (
    <Panel eyebrow="光谱型 · Spectral class" title={<span className="flex items-center gap-3.5"><i className="size-2.5 rounded-full" style={{ background: kc(k), boxShadow: `0 0 12px ${kc(k)}` }} />{kindName(k)}</span>}
      sub={res.data ? <><b className="font-normal text-soft">{num(res.data.total)}</b> 段对话被归到这一类，最近的在前</> : "读取中…"}>
      {res.isPending ? <Rows /> : res.isError ? <Empty title="读不出来">{(res.error as Error).message}</Empty> : <ResultList rows={res.data.results} words={null} />}
    </Panel>
  )
}
