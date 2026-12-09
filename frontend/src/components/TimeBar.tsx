import { useEffect, useRef, useState } from "react"
import { Play } from "lucide-react"
import { Button } from "@/components/ui/button"
import { useMap, useSky } from "@/store"
import { reducedMotion } from "@/lib/format"

const FM = '"SF Mono",Menlo,monospace'
let playing = 0

/** Replay the sky forming: stars appear in the order the conversations started. */
export function play(ms = 4200) {
  const { months, tLast, ready } = useSky.getState()
  if (!ready || reducedMotion() || !months.length) { useMap.setState({ tMax: Infinity }); return }
  const id = ++playing, t0 = months[0].t - 20 * 864e5, t1 = tLast + 30 * 864e5, start = performance.now()
  const tick = (now: number) => {
    if (id !== playing) return
    const f = Math.min(1, (now - start) / ms), e = f < .5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2
    useMap.setState({ tMax: f >= 1 ? Infinity : t0 + e * (t1 - t0) })
    if (f < 1) requestAnimationFrame(tick)
  }
  requestAnimationFrame(tick)
}

export function TimeBar({ hidden }: { hidden?: boolean }) {
  const months = useSky((s) => s.months)
  const tMax = useMap((s) => s.tMax)
  const matches = useMap((s) => s.matchMonths)
  const box = useRef<HTMLDivElement>(null)
  const [w, setW] = useState(600)
  const [hov, setHov] = useState<{ x: number; text: string } | null>(null)
  useEffect(() => {
    if (!box.current) return
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width))
    ro.observe(box.current)
    return () => ro.disconnect()
  }, [months.length])
  if (!months.length) return null
  const h = 78, top = 18, bot = h - 18
  const t0 = months[0].t, t1 = Date.parse(months.at(-1)!.m + "-01") + 31 * 864e5
  const xt = (t: number) => (t - t0) / (t1 - t0) * w, max = Math.max(...months.map((m) => m.n))
  const pts = months.map((m) => [xt(m.t + 15 * 864e5), bot - m.n / max * (bot - top)])
  let line = `M${pts[0][0]} ${pts[0][1]}`
  for (let i = 1; i < pts.length; i++) { const [x0, y0] = pts[i - 1], [x1, y1] = pts[i], cx = (x0 + x1) / 2; line += ` C${cx} ${y0} ${cx} ${y1} ${x1} ${y1}` }
  const area = `M0 ${bot} L${pts[0][0]} ${pts[0][1]} ${line.slice(line.indexOf("C"))} L${w} ${bot} Z`
  const years = [...new Set(months.map((m) => m.m.slice(0, 4)))]
  const tm = tMax === Infinity ? t1 : tMax, hx = Math.min(w, Math.max(0, xt(tm)))
  const mm = matches?.size ? Math.max(...matches.values()) : 0

  const at = (px: number) => { const r = box.current!.getBoundingClientRect(); return Math.max(0, Math.min(1, (px - r.left) / r.width)) }
  const scrub = (px: number) => { const f = at(px); useMap.setState({ tMax: f >= .99 ? Infinity : t0 + f * (t1 - t0) }) }

  return (
    <footer className={`fixed inset-x-0 bottom-0 z-[6] flex items-end gap-5 px-[clamp(16px,3vw,40px)] pb-[max(18px,env(safe-area-inset-bottom))] transition-opacity duration-500 ${hidden ? "pointer-events-none opacity-0" : ""}`}>
      <Button variant="outline" size="icon" aria-label="重放星空的形成" onClick={() => play()}
        className="mb-4 size-9 shrink-0 rounded-full border-hair2 bg-transparent text-ink hover:border-amber hover:text-amber">
        <Play className="size-3.5 fill-current" />
      </Button>
      <div ref={box} className="relative h-[78px] flex-1 cursor-ew-resize touch-none select-none"
        onPointerDown={(e) => { playing++; e.currentTarget.setPointerCapture(e.pointerId); scrub(e.clientX) }}
        onPointerMove={(e) => {
          if (e.buttons) scrub(e.clientX)
          const t = t0 + at(e.clientX) * (t1 - t0), m = months.filter((m) => m.t <= t).at(-1)
          if (m) { const hit = matches?.get(m.m); setHov({ x: e.clientX - box.current!.getBoundingClientRect().left, text: `${m.m.replace("-", ".")} · ${m.n} 段${hit ? ` · 命中 ${hit}` : ""}` }) }
        }}
        onPointerLeave={() => setHov(null)} onDoubleClick={() => useMap.setState({ tMax: Infinity })}>
        <span className="eyebrow pointer-events-none absolute -top-1 left-0 tracking-[.18em] normal-case">光变曲线 · 每月新开的对话 · 拖动回到过去</span>
        {hov && <span className="pointer-events-none absolute -top-6 -translate-x-1/2 rounded-md border border-hair bg-night/90 px-2 py-0.5 font-mono text-[10px] whitespace-nowrap text-ink" style={{ left: hov.x }}>{hov.text}</span>}
        <svg viewBox={`0 0 ${w} ${h}`} className="absolute inset-0 size-full overflow-visible" aria-hidden>
          <defs>
            <linearGradient id="lg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#f3c26b" stopOpacity=".3" /><stop offset="1" stopColor="#f3c26b" stopOpacity="0" /></linearGradient>
            <clipPath id="cp"><rect x="0" y="0" width={hx} height={h} /></clipPath>
          </defs>
          <path d={area} fill="rgba(236,230,214,.035)" /><path d={line} fill="none" stroke="rgba(236,230,214,.18)" />
          <g clipPath="url(#cp)"><path d={area} fill="url(#lg)" /><path d={line} fill="none" stroke="#f3c26b" strokeWidth="1.2" opacity={mm ? .3 : .9} /></g>
          {mm > 0 && months.map((m) => {
            const n = matches!.get(m.m); if (!n) return null
            const x = xt(m.t), bw = Math.max(2, xt(m.t + 26 * 864e5) - x), hh = 4 + n / mm * (bot - top - 6)
            return <rect key={m.m} x={x + 1} y={bot - hh} width={bw - 2} height={hh} fill="#f3c26b" opacity=".85" rx="1" />
          })}
          {months.map((m) => { const jan = m.m.endsWith("-01"); return <line key={m.m} x1={xt(m.t)} x2={xt(m.t)} y1={bot + 3} y2={bot + (jan ? 9 : 6)} stroke={`rgba(236,230,214,${jan ? .5 : .2})`} /> })}
          {years.map((y) => <text key={y} x={Math.max(0, xt(Math.max(Date.parse(y + "-01-01"), t0))) + 3} y={bot + 17} fill="#8a8576" fontSize="9.5" fontFamily={FM} letterSpacing="1.5">{y}</text>)}
          {tMax < Infinity && <>
            <line x1={hx} x2={hx} y1={top - 6} y2={bot} stroke="#fff" /><circle cx={hx} cy={top - 6} r="3" fill="#fff" />
            <text x={Math.min(hx + 7, w - 56)} y={top - 3} fill="#ece6d6" fontSize="10" fontFamily={FM}>{new Date(tm).toISOString().slice(0, 7).replace("-", ".")}</text>
          </>}
        </svg>
      </div>
    </footer>
  )
}
