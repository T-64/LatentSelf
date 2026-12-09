import { useEffect, useRef, useState } from "react"
import { animate, motion, useMotionValue, useTransform } from "motion/react"
import { RotateCcw } from "lucide-react"
import { Button } from "@/components/ui/button"
import { SearchBox } from "@/components/SearchBox"
import { openDigest } from "@/components/Reader"
import { play } from "@/components/TimeBar"
import { useOverview, type Peek } from "@/lib/api"
import { dot, kindName, num } from "@/lib/format"
import { go } from "@/lib/route"
import { fitAll, pulse, useMap, useSky } from "@/store"

const rise = (delay: number) => ({ initial: { opacity: 0, y: 14 }, animate: { opacity: 1, y: 0 }, transition: { duration: .9, delay, ease: [.2, .8, .2, 1] as const } })
let introDone = false

function CountUp({ n }: { n: number }) {
  const v = useMotionValue(0)
  const text = useTransform(v, (x) => num(Math.round(x)))
  useEffect(() => { const c = animate(v, n, { duration: 2, ease: [.2, .8, .2, 1] }); return () => c.stop() }, [n, v])
  return <motion.span>{text}</motion.span>
}

export function Hero() {
  const { ready, stars, byId } = useSky()
  const o = useOverview()
  const [peek, setPeek] = useState<Peek | null>(null)
  const find = (q: string) => go("/search", { q, own: "0", sort: "score", since: "" })
  useEffect(() => {
    if (!ready) return
    fitAll(false)
    if (!introDone) { introDone = true; play(5200) }
  }, [ready])
  const onPeek = (d: Peek | null | undefined) => {
    setPeek(d ?? null)
    if (!d) { useMap.setState({ emph: null }); return }
    const set = new Set(d.ids.map((i) => byId.get(i)?.i).filter((i): i is number => i != null))
    useMap.setState({ emph: set.size ? set : null }); pulse([...set].slice(0, 80))
  }
  const d = o.data
  return (
    <section className="pointer-events-auto flex h-full flex-col justify-center gap-0 pr-4 max-md:justify-end max-md:pb-2">
      <motion.div {...rise(.1)} className="eyebrow mb-4 leading-relaxed max-md:hidden">
        一份私人星图{d && <> · {dot(d.first).slice(0, 7)} — {dot(d.last).slice(0, 7)} · <b className="font-normal text-soft">{num(d.own_turns)}</b> 句你亲手打的字</>}
      </motion.div>
      <motion.h1 {...rise(.25)} className="flex items-baseline gap-4 leading-none">
        <span className="num text-[clamp(56px,8.4vw,128px)] font-normal tracking-tight text-ink [text-shadow:0_0_40px_rgba(243,194,107,.18)]">{ready ? <CountUp n={stars.length} /> : "—"}</span>
        <span className="font-serif text-[clamp(18px,1.6vw,24px)] text-soft">颗星</span>
      </motion.h1>
      <motion.p {...rise(.45)} className="mt-5 max-w-[30em] font-serif max-md:mt-2 max-md:text-[14px] max-md:leading-[1.8] text-[clamp(15px,1.15vw,17px)] leading-[1.9] text-soft">
        每一颗，是你和 AI 的<em className="text-amber not-italic">一次对话</em>。离得近的星，说的是相近的事；越亮，聊得越久。
      </motion.p>
      <motion.div {...rise(.6)} className="relative z-20 mt-7 max-w-[30rem] max-md:mt-3">
        <SearchBox big id="q" onSubmit={find} onPeek={onPeek} />
        <p aria-live="polite" className="mt-2.5 min-h-5 font-mono text-[11.5px] text-dim">
          {peek && (peek.n
            ? <><b className="font-normal text-amber">{num(peek.n)}</b> 段对话提到 {peek.words[0] === peek.query ? `「${peek.query}」` : peek.words.map((w) => `「${w}」`).join("")}{peek.words[0] === peek.query ? "" : "（拆开找的）"} · 回车展开观测</>
            : "还没有对话直接提到它 · 回车试试完整检索")}
        </p>
      </motion.div>
      {d && <motion.div {...rise(.8)} className="mt-4 max-w-[30rem] max-md:hidden">
        <div className="eyebrow mb-1.5">最近点亮</div>
        {d.recent.slice(0, 3).map((r) => {
          const s = byId.get(r.conv_id)
          return (
            <button key={r.conv_id} onClick={() => go("/c/" + encodeURIComponent(r.conv_id))}
              onPointerEnter={() => s && useMap.setState({ hover: s.i })} onPointerLeave={() => useMap.setState({ hover: -1 })}
              className="group flex w-full items-baseline gap-3 py-1.5 text-left font-serif text-[14.5px] text-soft transition-colors hover:text-ink">
              <time className="shrink-0 font-mono text-[10.5px] text-dim">{dot(r.last_ts)}</time>
              <span className="truncate underline-offset-4 group-hover:underline">{r.title || "（无标题）"}</span>
            </button>
          )
        })}
      </motion.div>}
      <motion.div {...rise(.95)} className="mt-4 flex flex-wrap gap-2 max-md:mt-0">
        {d?.digest && <Button variant="outline" size="sm" className="rounded-full border-hair2 bg-transparent text-soft hover:text-amber" onClick={openDigest}>{d.digest.period} 观测报告 →</Button>}
        <Button variant="ghost" size="sm" className="rounded-full text-dim hover:text-amber" onClick={() => play()}>重放这片星空 <RotateCcw /></Button>
      </motion.div>
    </section>
  )
}

/** Spectral classes: hover lights a theme, click lists it. */
export function Legend() {
  const stars = useSky((s) => s.stars)
  const ref = useRef<HTMLDivElement>(null)
  const by = [...Map.groupBy(stars, (s) => s.kind)].map(([k, a]) => [k, a.length, a[0].col] as const)
    .sort((a, b) => Number(a[0] === "其他") - Number(b[0] === "其他") || b[1] - a[1])
  if (!by.length) return null
  return (
    <motion.nav ref={ref} aria-label="主题" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 1.2, duration: .8 }}
      className="pointer-events-auto absolute top-1/2 right-6 flex -translate-y-1/2 flex-col items-end gap-0.5 max-lg:hidden">
      <h6 className="eyebrow mb-2">光谱型 · 主题</h6>
      {by.map(([k, n, c]) => (
        <button key={k} onClick={() => go("/browse", { k })}
          onPointerEnter={() => useMap.setState({ emph: new Set(stars.filter((s) => s.kind === k).map((s) => s.i)) })}
          onPointerLeave={() => useMap.setState({ emph: null })}
          className="group flex items-center gap-2.5 py-1 font-serif text-[13.5px] text-soft transition-colors hover:text-ink">
          {kindName(k)}<small className="font-mono text-[10px] text-dim tabular-nums">{n}</small>
          <i className="size-2 rounded-full transition-transform group-hover:scale-150" style={{ background: c, boxShadow: `0 0 10px ${c}` }} />
        </button>
      ))}
    </motion.nav>
  )
}
