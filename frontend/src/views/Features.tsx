import { useEffect, useMemo, useState } from "react"
import { Input } from "@/components/ui/input"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Empty, Panel, Rows, Sec } from "@/components/Panel"
import { useFeatures, useMemory } from "@/lib/api"
import { num, pad } from "@/lib/format"
import { go, type Route } from "@/lib/route"
import { fitAll, useMap, type PlacedFeature } from "@/store"
import { openPack } from "@/components/Reader"
import { motion } from "motion/react"
import { cn } from "@/lib/utils"

const pill = "h-7 rounded-full border-hair2 bg-transparent px-3 font-serif text-[13px] text-soft hover:bg-accent hover:text-ink data-[pressed]:border-amber/60 data-[pressed]:bg-amber/10 data-[pressed]:text-amber"
const MODES = [["z", "最有你的特色"], ["ok", "名字靠谱"], ["freq", "最常出现"], ["bad", "难以命名"]] as const

export function FeaturesView({ route }: { route: Route }) {
  const mode = route.params.get("m") || "z", open = route.params.has("f")
  const f = useFeatures()
  const [filter, setFilter] = useState("")
  useEffect(() => { document.title = "星座 · LatentSelf" }, [])
  useEffect(() => {
    if (!f.data) return
    useMap.setState({ feats: f.data.features.filter((x): x is PlacedFeature => x.x != null), showFeats: true, dimGoal: .2 })
    return () => useMap.setState({ feats: [], showFeats: false, dimGoal: 0, featHover: -1 })
  }, [f.data])
  useEffect(() => { if (f.data && !open) fitAll(false) }, [f.data, open])
  const list = useMemo(() => {
    const all = f.data?.features ?? []
    const pick = { z: () => true, ok: (x: typeof all[0]) => (x.score ?? 0) >= .8, freq: () => true, bad: (x: typeof all[0]) => x.score != null && x.score < .65 }[mode] ?? (() => true)
    return all.filter(pick).toSorted(mode === "freq" ? (a, b) => b.freq_self - a.freq_self : (a, b) => b.enrich_z - a.enrich_z)
  }, [f.data, mode])
  const q = filter.trim().toLowerCase()
  const shown = list.filter((x) => !q || x.label.toLowerCase().includes(q) || (x.label_note || "").toLowerCase().includes(q))
  return (
    <Panel eyebrow="星座 · Constellations" title="你说话时亮起的东西"
      sub={`一个语言模型读了你打的每一句话，它内部有些"特征"在你的话里亮得比别人多。每个特征是一个星座，连着它亮得最强的那些对话；金色十字是它在星图上的重心。竖条表示名字靠不靠谱：拿名字去猜没见过的句子，猜中越多越亮。`}
      tools={<div className="mt-3 flex flex-wrap items-center gap-1.5">
        <ToggleGroup value={[mode]} onValueChange={(v) => v[0] && go("/features", { m: v[0] })} spacing={1} className="flex-wrap gap-1.5">
          {MODES.map(([v, t]) => <ToggleGroupItem key={v} value={v} variant="outline" className={pill}>{t}</ToggleGroupItem>)}
        </ToggleGroup>
        <Input type="search" value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="筛选…" aria-label="筛选特征"
          className="h-7 w-28 rounded-full border-hair2 bg-transparent font-serif text-[13px] focus-visible:w-40 md:transition-[width]" />
      </div>}>
      {f.isPending ? <Rows n={6} /> : f.isError ? <Empty title="读不出星座">{(f.error as Error).message}</Empty> : <>
        <Sec>{shown.length} / {list.length} 个星座{f.data.placed ? "" : " · 星图还在计算"}</Sec>
        {shown.slice(0, 300).map((x) => {
          const s = x.score, lit = s == null ? 0 : Math.max(0, Math.min(5, Math.round((s - .5) * 10)))
          return (
            <button key={x.feature} onClick={() => go("/features", { m: mode, f: x.feature })}
              onPointerEnter={() => useMap.setState({ featHover: x.feature })} onPointerLeave={() => useMap.setState({ featHover: -1 })}
              className={cn("grid w-full grid-cols-[1fr_auto] gap-x-3 gap-y-0.5 rounded-xl px-3 py-2.5 text-left transition-colors hover:bg-accent", +route.params.get("f")! === x.feature && "bg-accent ring-1 ring-amber/40")}>
              <b className="truncate font-serif text-[15px] font-normal text-ink">{x.label}</b>
              <span className="flex items-center gap-1.5 font-mono text-[10.5px] text-dim">
                <i className="flex items-end gap-px" aria-hidden>{[0, 1, 2, 3, 4].map((k) => <u key={k} className={cn("w-[3px] rounded-[1px] bg-hair2", k < lit && "bg-amber")} style={{ height: 4 + k * 2 }} />)}</i>
                {s == null ? "未测" : Math.round(s * 100) + "%"}
              </span>
              <span className="col-span-2 line-clamp-1 text-[12.5px] text-dim">{x.label_note}</span>
            </button>
          )
        })}
      </>}
    </Panel>
  )
}

const roman = (n: number) => ["", "I", "II", "III", "IV", "V", "VI"][n] || String(n)

/** III. memory packs as catalogue plates over a dimmed sky. */
export function MemoryView() {
  const m = useMemory()
  useEffect(() => { document.title = "星表 · LatentSelf"; useMap.setState({ dimGoal: .72 }); return () => useMap.setState({ dimGoal: 0 }) }, [])
  const max = Math.max(1, ...(m.data?.packs.map((p) => p.chars) ?? []))
  return (
    <div className="pointer-events-auto fixed inset-0 top-[72px] z-10 overflow-y-auto overscroll-contain px-[clamp(16px,5vw,72px)] pb-24">
      <header className="mx-auto max-w-6xl pt-[clamp(20px,5vh,56px)] pb-8">
        <div className="eyebrow">星表 · Catalogue</div>
        <h2 className="mt-2 font-serif text-[clamp(30px,3.4vw,46px)] font-normal text-ink">AI 整理的记忆</h2>
        <p className="mt-3 max-w-[36em] font-serif text-[15px] leading-[1.9] text-soft">从对话里压缩出来的主题记录，像旧天文台的星表：方便查，但是二手的，可能抄错。关键事实以原对话和原始文件为准。</p>
      </header>
      <div className="mx-auto grid max-w-6xl grid-cols-[repeat(auto-fill,minmax(250px,1fr))] gap-4">
        {m.isPending && Array.from({ length: 8 }, (_, i) => <div key={i} className="h-48 animate-pulse rounded-2xl bg-muted" />)}
        {m.data?.packs.map((p, i) => (
          <motion.button key={p.topic} onClick={() => openPack(p.topic)} initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * .04, duration: .6, ease: [.2, .8, .2, 1] }}
            whileHover={{ y: -3 }} className="paper flex flex-col rounded-2xl bg-background p-5 text-left text-foreground shadow-[0_18px_50px_rgba(0,0,0,.4)] ring-1 ring-border">
            <span className="flex justify-between font-mono text-[10px] tracking-[.14em] text-muted-foreground"><span>星表 {roman(Math.floor(i / 10) + 1)}-{pad(i % 10 + 1)}</span><span>{num(p.chars)} 字</span></span>
            <b className="mt-3 font-serif text-[20px] leading-snug font-medium">{p.topic}</b>
            <p className="mt-2 line-clamp-4 flex-1 font-serif text-[13.5px] leading-[1.8] text-muted-foreground">{p.excerpt.replace(/^#.*\n/, "").replace(/[#>*|`]/g, " ").replace(/^\s*-\s*/gm, "").trim()}</p>
            <span className="mt-4 h-0.5 overflow-hidden rounded bg-border"><i className="block h-full bg-seal" style={{ width: `${Math.max(4, p.chars / max * 100)}%` }} /></span>
          </motion.button>
        ))}
      </div>
    </div>
  )
}
