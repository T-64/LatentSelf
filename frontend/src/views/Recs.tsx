import { useEffect, useState } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import Markdown from "react-markdown"
import remarkGfm from "remark-gfm"
import remarkCjkFriendly from "remark-cjk-friendly"
import * as M from "motion/react-m"
import { toast } from "sonner"
import { Bookmark, Check, Eye, Quote, ThumbsDown, ThumbsUp, X } from "lucide-react"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { getJSON } from "@/lib/api"
import { go, useRoute } from "@/lib/route"
import { useMap } from "@/store"
import { cn } from "@/lib/utils"

type Met = { title: string; domain: string; status: string; quotes: string[]; impressions: string; sources: string[] }
type Verdict = "like" | "dislike" | "seen" | "want" | "skip"
type Rec = {
  title: string; original_title: string | null; creator: string; year: number | null; why: string; evidence: string[]
  caveat: string; tier: "safe" | "stretch" | "wild"; language: string; corrections: string[]; met: Met[]
  feedback: { verdict: Verdict; note: string; date: string } | null
}
type Shelf = { name: string; kept: Rec[]; dropped: (Rec & { dropped: string })[] }
type Recs = { empty?: boolean; date: string; model: string; profile: string; shelves: Shelf[]; counts: Record<string, number> }

const TIERS = [["safe", "稳妥", "和你已经喜欢的作品机制相近"], ["stretch", "拓展", "沿着你的线索往外走一步"], ["wild", "冒险", "意料之外，但有理由"]] as const
const ACTIONS: [Verdict, string, typeof ThumbsUp][] = [["like", "看了，喜欢", ThumbsUp], ["dislike", "看了，不喜欢", ThumbsDown], ["seen", "看过", Eye], ["want", "想看", Bookmark], ["skip", "不想看", X]]
const short = (name: string) => name.replace(/（.*$/, "")

function useRecs() {
  return useQuery({ queryKey: ["recs"], staleTime: 30_000, queryFn: () => getJSON<Recs>("/api/recs") })
}

function useMark() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async (body: { title: string; verdict: Verdict; note?: string }) => {
      const r = await fetch("/api/recs/feedback", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
      const j = await r.json().catch(() => ({}))
      if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`)
      return j
    },
    onSuccess: (_, v) => { qc.invalidateQueries({ queryKey: ["recs"] }); toast(`已记下：${v.title}`, { description: "下一轮推荐会读到这条反馈", duration: 2200 }) },
    onError: (e) => toast.error("没存上：" + (e as Error).message),
  })
}

/** A work the owner already met, with his own words: the link between his history and the recommendation. */
function MetWork({ m }: { m: Met }) {
  const quote = m.quotes[0]
  return (
    <li className="rounded-lg bg-[#e9e1d0]/70 px-3 py-2">
      <span className="flex flex-wrap items-baseline gap-x-2 text-[12.5px]">
        <b className="font-serif font-medium">{m.title}</b>
        <span className="font-mono text-[10.5px] text-muted-foreground">{m.domain} · {m.status}</span>
      </span>
      {quote ? (
        <button onClick={() => go("/search", { q: quote.slice(0, 24), own: 1 })} title="在对话里找这句话"
          className="mt-1 flex w-full gap-1.5 text-left font-serif text-[13px] leading-[1.7] text-[#5b5446] hover:text-foreground">
          <Quote className="mt-1 size-3 shrink-0 text-seal" aria-hidden />“{quote}”
        </button>
      ) : <p className="mt-1 line-clamp-2 font-serif text-[13px] leading-[1.7] text-[#5b5446]">{m.impressions}</p>}
    </li>
  )
}

function Card({ r, i }: { r: Rec; i: number }) {
  const mark = useMark()
  const current = r.feedback?.verdict
  const [note, setNote] = useState(r.feedback?.note ?? "")
  const [noting, setNoting] = useState(false)
  const send = (verdict: Verdict, withNote = note) => mark.mutate({ title: r.title, verdict, note: withNote })
  const meta = [r.creator, r.year, r.language].filter(Boolean).join(" · ")
  return (
    <M.article initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: Math.min(i, 8) * .035, duration: .5, ease: [.2, .8, .2, 1] }}
      className={cn("paper flex flex-col rounded-2xl bg-background p-5 text-foreground shadow-[0_18px_50px_rgba(0,0,0,.4)] ring-1 ring-border", current === "skip" && "opacity-60")}>
      <header>
        <h3 className="font-serif text-[20px] leading-snug font-medium text-balance">{r.title}</h3>
        {r.original_title && r.original_title !== r.title && <p className="font-display text-[13.5px] text-muted-foreground italic">{r.original_title}</p>}
        <p className="mt-1 font-mono text-[11px] tracking-wide text-muted-foreground">{meta}</p>
      </header>
      <p className="mt-3 font-serif text-[14.5px] leading-[1.85]">{r.why}</p>
      {r.met.length > 0 && <>
        <p className="mt-4 font-mono text-[10px] tracking-[.18em] text-muted-foreground">因为你说过</p>
        <ul className="mt-1.5 space-y-1.5">{r.met.slice(0, 3).map((m) => <MetWork key={m.title} m={m} />)}</ul>
      </>}
      <p className="mt-3 font-serif text-[13px] leading-[1.75] text-muted-foreground"><span className="text-seal">可能不合口味 · </span>{r.caveat}</p>
      {r.corrections.length > 0 && <p className="mt-1 font-mono text-[10.5px] text-muted-foreground">核对修正：{r.corrections.join("；")}</p>}
      <div className="mt-auto pt-4">
        <div className="flex flex-wrap gap-1" role="group" aria-label={`对《${r.title}》的反馈`}>
          {ACTIONS.map(([v, label, Icon]) => (
            <button key={v} onClick={() => { send(v); if (v === "dislike" || v === "skip") setNoting(true) }} disabled={mark.isPending}
              aria-pressed={current === v}
              className={cn("inline-flex h-7 items-center gap-1 rounded-full border border-border px-2.5 text-[12px] transition-colors hover:border-foreground/40",
                current === v && "border-seal bg-seal text-[#f6f0e3] hover:border-seal")}>
              {current === v ? <Check className="size-3" aria-hidden /> : <Icon className="size-3" aria-hidden />}{label}
            </button>
          ))}
        </div>
        {(noting || r.feedback?.note) && current && (
          <form className="mt-2 flex gap-1.5" onSubmit={(e) => { e.preventDefault(); send(current, note.trim()); setNoting(false) }}>
            <input value={note} onChange={(e) => setNote(e.target.value)} maxLength={300} placeholder="一句话说说原因（推荐会读）"
              className="h-7 min-w-0 flex-1 rounded-md border border-border bg-transparent px-2 font-serif text-[13px] outline-none focus-visible:ring-2 focus-visible:ring-seal/40" />
            <button className="h-7 rounded-md bg-foreground px-2.5 text-[12px] text-background">存</button>
          </form>
        )}
      </div>
    </M.article>
  )
}

/** V. recommendations per shelf, checked by a second model, each tied to the owner's own words. */
export function RecsView() {
  const recs = useRecs()
  const route = useRoute()
  const shelves = recs.data?.shelves ?? []
  const active = Math.min(Number(route.params.get("s") ?? 0) || 0, Math.max(0, shelves.length - 1))
  const shelf = shelves[active]
  useEffect(() => { document.title = "推荐 · LatentSelf"; useMap.setState({ dimGoal: .78 }); return () => useMap.setState({ dimGoal: 0 }) }, [])
  const marked = shelves.reduce((n, s) => n + s.kept.filter((r) => r.feedback).length, 0)
  const total = shelves.reduce((n, s) => n + s.kept.length, 0)
  const met = Object.values(recs.data?.counts ?? {}).reduce((a, b) => a + b, 0)

  return (
    <div className="pointer-events-auto fixed inset-0 top-[72px] z-10 overflow-y-auto overscroll-contain px-[clamp(16px,5vw,72px)] pb-24">
      <header className="mx-auto max-w-6xl pt-[clamp(20px,5vh,56px)] pb-6">
        <div className="eyebrow">推荐 · Recommendations</div>
        <h2 className="mt-2 font-serif text-[clamp(30px,3.4vw,46px)] font-normal text-ink">接下来看什么</h2>
        <p className="mt-3 max-w-[40em] font-serif text-[15px] leading-[1.9] text-soft">
          先从你写给 AI 的原话里整理出你接触过的{met ? ` ${met.toLocaleString()} 部` : ""}作品，写成一份品味画像，再按类别推荐你还没碰过的。
          每一条都由第二个模型核对过是否真实存在，并点名它和你说过的哪部作品相连。点「喜欢」「不想看」，下一轮推荐会读到。
        </p>
        {recs.data && !recs.data.empty && <p className="mt-3 font-mono text-[11px] tracking-wide text-dim">{recs.data.date} · {total} 部 · 已反馈 {marked}</p>}
      </header>

      {recs.isPending && <div className="mx-auto grid max-w-6xl grid-cols-[repeat(auto-fill,minmax(300px,1fr))] gap-4">{Array.from({ length: 6 }, (_, i) => <div key={i} className="h-72 animate-pulse rounded-2xl bg-muted" />)}</div>}
      {recs.isError && <p className="mx-auto max-w-6xl font-serif text-soft">读不到推荐：{(recs.error as Error).message}</p>}
      {recs.data?.empty && (
        <div className="mx-auto max-w-6xl rounded-2xl border border-hair2 p-6 font-serif text-soft">
          还没有推荐。在终端里运行 <code className="font-mono text-ink">lself taste recommend</code>，生成后刷新这一页。
        </div>
      )}

      {shelf && <>
        <Tabs value={active} onValueChange={(v) => go("/recs", { s: v === 0 ? null : Number(v) }, { replace: true })} className="mx-auto max-w-6xl">
          <TabsList variant="line" className="h-auto w-full justify-start gap-x-5 gap-y-1 overflow-x-auto border-b border-hair pb-2 [scrollbar-width:none]">
            {shelves.map((s, i) => (
              <TabsTrigger key={s.name} value={i} className="flex-none px-0 font-serif text-[15px] text-dim! hover:text-soft! data-active:text-ink! after:bg-amber!">
                {short(s.name)}<span className="font-mono text-[10px] text-dim">{s.kept.length}</span>
              </TabsTrigger>
            ))}
          </TabsList>
        </Tabs>

        <div className="mx-auto max-w-6xl">
          {TIERS.map(([tier, label, hint]) => {
            const group = shelf.kept.filter((r) => r.tier === tier)
            if (!group.length) return null
            return (
              <section key={shelf.name + tier} className="mt-8">
                <h3 className="flex items-baseline gap-3 font-serif text-[19px] text-ink">{label}<span className="text-[13px] text-dim">{hint}</span></h3>
                <div className="mt-3 grid grid-cols-[repeat(auto-fill,minmax(min(100%,320px),1fr))] gap-4">
                  {group.map((r, i) => <Card key={r.title} r={r} i={i} />)}
                </div>
              </section>
            )
          })}
          {shelf.dropped.length > 0 && (
            <details className="mt-8 font-serif text-[13.5px] text-dim">
              <summary className="cursor-pointer hover:text-soft">核对时剔除了 {shelf.dropped.length} 部</summary>
              <ul className="mt-2 space-y-1">{shelf.dropped.map((d) => <li key={d.title}>{d.title}（{d.creator}）：{d.dropped}</li>)}</ul>
            </details>
          )}
          <details className="paper mt-10 rounded-2xl bg-background p-6 text-foreground ring-1 ring-border">
            <summary className="cursor-pointer font-serif text-[17px]">推荐依据的品味画像 <span className="text-[13px] text-muted-foreground">（AI 整理，可能有错）</span></summary>
            <div className="prose-paper mt-3"><Markdown remarkPlugins={[remarkGfm, remarkCjkFriendly]}>{recs.data!.profile}</Markdown></div>
          </details>
        </div>
      </>}
    </div>
  )
}
