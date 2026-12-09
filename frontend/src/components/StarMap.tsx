import { useEffect, useRef, useState } from "react"
import { select } from "d3-selection"
import "d3-transition"
import { zoom as d3zoom, zoomIdentity, type ZoomBehavior, type ZoomTransform } from "d3-zoom"
import { fit, useMap, useSky, type Star, type PlacedFeature } from "@/store"
import { go, route } from "@/lib/route"
import { kindName, pad, reducedMotion, span } from "@/lib/format"

const FS = '"Songti SC","Noto Serif SC","Source Han Serif SC",serif'
const FM = '"SF Mono",Menlo,monospace'
const easeOut = (t: number) => 1 - Math.pow(1 - t, 3)

function hexA(h: string, a: number) { const n = parseInt(h.slice(1), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})` }
const sprites = new Map<string, HTMLCanvasElement>()
function sprite(col: string) {
  let c = sprites.get(col)
  if (c) return c
  c = document.createElement("canvas"); c.width = c.height = 64
  const g = c.getContext("2d")!, r = g.createRadialGradient(32, 32, 0, 32, 32, 32)
  r.addColorStop(0, "rgba(255,255,255,1)"); r.addColorStop(.1, hexA(col, .95)); r.addColorStop(.26, hexA(col, .3))
  r.addColorStop(.6, hexA(col, .06)); r.addColorStop(1, hexA(col, 0))
  g.fillStyle = r; g.fillRect(0, 0, 64, 64); sprites.set(col, c)
  return c
}

type Tip = { x: number; y: number; star?: Star; feat?: PlacedFeature } | null

/** The whole sky. Pan, wheel/pinch zoom and double-click zoom come from d3-zoom; drawing is our own (no library draws this). */
export function StarMap() {
  const ref = useRef<HTMLCanvasElement>(null)
  const cursor = useRef<HTMLDivElement>(null)
  const [tip, setTip] = useState<Tip>(null)

  useEffect(() => {
    const C = ref.current!, X = C.getContext("2d")!
    let W = 0, H = 0, DPR = 1, BG: CanvasGradient | null = null
    let T: ZoomTransform = zoomIdentity
    let dust: { x: number; y: number; d: number; a: number; r: number }[] = []
    let dim = 0, edgeT = 0, lastEdges: unknown = null, lastFit = 0, mouse = { x: -1, y: -1, in: false }, dragging = false
    const base = () => Math.min(W, H) * .46
    const sx = (x: number) => x * base() * T.k + T.x, sy = (y: number) => y * base() * T.k + T.y
    const cur = { x: -99, y: -99 }
    const fine = matchMedia("(pointer:fine)").matches && !reducedMotion()

    const zoom: ZoomBehavior<HTMLCanvasElement, unknown> = d3zoom<HTMLCanvasElement, unknown>()
      .scaleExtent([.45, 28]).clickDistance(4)
      .on("start", (e) => { if (e.sourceEvent?.type === "mousedown" || e.sourceEvent?.type === "touchstart") dragging = true })
      .on("zoom", (e) => { T = e.transform; if (dragging) { setTip(null); C.style.cursor = "grabbing" } })
      .on("end", () => { dragging = false; C.style.cursor = "" })
    const sel = select(C).call(zoom)

    function viewRect() {
      const v = useMap.getState().view
      const m = innerWidth <= 760
      return v ?? { l: 24, r: W - 24, t: 90, b: H - (m ? 110 : 140) }
    }
    function doFit(points: [number, number][], maxK: number, snap: boolean) {
      const v = viewRect()
      let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9
      if (points.length > 40 && maxK < 1.4) {
        // A big set: frame its dense part and let a few far-flung stars fall outside.
        const xs = points.map((p) => p[0]).sort((a, b) => a - b), ys = points.map((p) => p[1]).sort((a, b) => a - b)
        const q = (f: number) => Math.floor((points.length - 1) * f)
        x0 = xs[q(.08)]; x1 = xs[q(.92)]; y0 = ys[q(.08)]; y1 = ys[q(.92)]
      } else for (const [x, y] of points) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y) }
      if (!points.length) { x0 = y0 = -1; x1 = y1 = 1 }
      const bw = Math.max(x1 - x0, .16), bh = Math.max(y1 - y0, .16)
      const k = Math.min(maxK, Math.max(.5, Math.min((v.r - v.l) / (bw * base()), (v.b - v.t) / (bh * base())) * .84))
      const t = zoomIdentity.translate((v.l + v.r) / 2 - (x0 + x1) / 2 * base() * k, (v.t + v.b) / 2 - (y0 + y1) / 2 * base() * k).scale(k)
      if (snap || reducedMotion()) sel.interrupt().call(zoom.transform, t)
      else sel.transition().duration(1100).call(zoom.transform, t)
    }
    function resize() {
      DPR = Math.min(2, devicePixelRatio || 1); W = innerWidth; H = innerHeight
      C.width = Math.round(W * DPR); C.height = Math.round(H * DPR)
      BG = X.createRadialGradient(W * .55, H * .42, 0, W * .55, H * .42, Math.max(W, H) * .8)
      BG.addColorStop(0, "#0c1122"); BG.addColorStop(.45, "#080a14"); BG.addColorStop(1, "#040509")
      dust = Array.from({ length: Math.round(W * H / 1600) }, () => ({ x: Math.random() * W, y: Math.random() * H, d: .08 + Math.random() * .32, a: .08 + Math.random() * .32, r: Math.random() < .04 ? 1.1 : .55 }))
      const f = useMap.getState().fitReq
      if (f) doFit(f.points, f.maxK, true)
    }
    resize()
    addEventListener("resize", resize)

    function pick(px: number, py: number) {
      const sky = useSky.getState(), m = useMap.getState()
      if (!sky.ready) return
      if (m.showFeats && !m.selFeat) {
        let best: PlacedFeature | null = null, bd = 10
        for (const f of m.feats) { const d = Math.hypot(sx(f.x) - px, sy(f.y) - py); if (d < bd) { bd = d; best = f } }
        if (best) { if (m.featHover !== best.feature) useMap.setState({ featHover: best.feature, hover: -1 }); setTip({ x: px, y: py, feat: best }); C.style.cursor = "pointer"; return }
        if (m.featHover !== -1) useMap.setState({ featHover: -1 })
      }
      let best = -1, bd = Math.max(9, 7 * Math.pow(T.k, .3))
      for (const s of sky.stars) {
        if (m.tMax < Infinity && s.t > m.tMax) continue
        if (m.emph && !m.emph.has(s.i)) continue
        const d = Math.hypot(sx(s.x) - px, sy(s.y) - py); if (d < bd) { bd = d; best = s.i }
      }
      if (m.hover !== best) useMap.setState({ hover: best })
      C.style.cursor = best >= 0 ? "pointer" : ""
      setTip(best >= 0 ? { x: px, y: py, star: sky.stars[best] } : null)
    }
    const onMove = (e: PointerEvent) => { mouse = { x: e.clientX, y: e.clientY, in: true }; if (!dragging) pick(e.clientX, e.clientY) }
    const onLeave = () => { mouse.in = false; useMap.setState({ hover: -1, featHover: -1 }); setTip(null) }
    const onClick = (e: MouseEvent) => {
      pick(e.clientX, e.clientY)
      const m = useMap.getState(), sky = useSky.getState()
      if (m.featHover >= 0 && m.showFeats && !m.selFeat) return go("/features", { ...Object.fromEntries(route().params), f: m.featHover })
      if (m.hover >= 0) { const q = route().params.get("q"); go("/c/" + encodeURIComponent(sky.stars[m.hover].id), q ? { q } : null) }
    }
    C.addEventListener("pointermove", onMove); C.addEventListener("pointerleave", onLeave); C.addEventListener("click", onClick)

    let raf = 0, last = 0
    const frame = (now: number) => {
      raf = requestAnimationFrame(frame)
      const dt = Math.min(.05, (now - last) / 1000 || 0); last = now
      if (document.hidden) return
      const m = useMap.getState(), sky = useSky.getState()
      if (m.fitReq && m.fitReq.n !== lastFit) { lastFit = m.fitReq.n; doFit(m.fitReq.points, m.fitReq.maxK, m.fitReq.snap) }
      if (m.edges !== lastEdges) { lastEdges = m.edges; edgeT = 0 }
      dim += (m.dimGoal - dim) * (1 - Math.pow(.004, dt))
      if (m.edges.length && edgeT < 1) edgeT = Math.min(1, edgeT + dt * .6)
      draw(now / 1000, m, sky)
      if (fine && cursor.current) {
        let tx = mouse.x, ty = mouse.y, lock = false
        if (m.hover >= 0 && sky.stars[m.hover]) { const s = sky.stars[m.hover]; tx = sx(s.x); ty = sy(s.y); lock = true }
        const k = cur.x < 0 ? 1 : .3; cur.x += (tx - cur.x) * k; cur.y += (ty - cur.y) * k
        const el = cursor.current
        el.style.translate = `${cur.x.toFixed(1)}px ${cur.y.toFixed(1)}px`
        el.dataset.on = String(mouse.in && !dragging); el.dataset.lock = String(lock)
      }
    }
    raf = requestAnimationFrame(frame)

    function spaced(text: string, x: number, y: number, gap: number) {
      const chars = [...text], w = chars.reduce((a, c) => a + X.measureText(c).width, 0) + gap * (chars.length - 1)
      let cx = x - w / 2; X.textAlign = "left"
      for (const c of chars) { X.fillText(c, cx, y); cx += X.measureText(c).width + gap }
    }
    function draw(time: number, m: ReturnType<typeof useMap.getState>, sky: ReturnType<typeof useSky.getState>) {
      const REDUCED = reducedMotion()
      X.setTransform(DPR, 0, 0, DPR, 0, 0); X.globalCompositeOperation = "source-over"; X.globalAlpha = 1
      X.fillStyle = BG || "#05060a"; X.fillRect(0, 0, W, H)
      X.fillStyle = "#dcd6c8"
      for (const d of dust) {
        let x = (d.x + T.x * d.d) % W, y = (d.y + T.y * d.d) % H; if (x < 0) x += W; if (y < 0) y += H
        X.globalAlpha = d.a * (1 - dim * .6); X.fillRect(x, y, d.r, d.r)
      }
      if (!sky.ready) return
      const sc = T.k * base(), hasEmph = !!m.emph, dimF = 1 - dim
      X.globalCompositeOperation = "lighter"
      for (const r of sky.regions) {
        const x = sx(r.x), y = sy(r.y), rad = Math.max(40, r.spread * sc * 2.1)
        const g = X.createRadialGradient(x, y, 0, x, y, rad), a = (hasEmph ? .03 : .07) * dimF
        g.addColorStop(0, hexA(r.col, a)); g.addColorStop(.5, hexA(r.col, a * .4)); g.addColorStop(1, hexA(r.col, 0))
        X.globalAlpha = 1; X.fillStyle = g; X.fillRect(x - rad, y - rad, rad * 2, rad * 2)
      }
      X.globalCompositeOperation = "source-over"
      if (m.path.length > 1) {
        X.globalAlpha = dimF; X.setLineDash([2, 5]); X.lineWidth = 1; X.strokeStyle = "rgba(243,194,107,.45)"; X.beginPath()
        m.path.forEach((s, i) => (i ? X.lineTo(sx(s.x), sy(s.y)) : X.moveTo(sx(s.x), sy(s.y)))); X.stroke(); X.setLineDash([])
      }
      if (m.edges.length) {
        const e = m.edges, shown = e.length * easeOut(REDUCED ? 1 : edgeT)
        X.globalAlpha = 1; X.lineWidth = 1; X.strokeStyle = "rgba(243,194,107,.8)"; X.shadowColor = "rgba(243,194,107,.9)"; X.shadowBlur = 8
        for (let i = 0; i < Math.ceil(shown); i++) {
          const [a, b] = e[i], f = Math.min(1, shown - i), ax = sx(a.x), ay = sy(a.y)
          X.beginPath(); X.moveTo(ax, ay); X.lineTo(ax + (sx(b.x) - ax) * f, ay + (sy(b.y) - ay) * f); X.stroke()
        }
        X.shadowBlur = 0
      }
      X.globalCompositeOperation = "lighter"
      const zoomR = Math.pow(T.k, .42), growth = 30 * 864e5
      for (const s of sky.stars) {
        let a = 1
        if (m.tMax < Infinity) { if (s.t > m.tMax) continue; a = Math.min(1, (m.tMax - s.t) / growth * .9 + .1) }
        const x = sx(s.x), y = sy(s.y); if (x < -30 || y < -30 || x > W + 30 || y > H + 30) continue
        const on = hasEmph && m.emph!.has(s.i)
        let alpha = (s.kind === "其他" ? .5 : .88) * a, size = s.r * zoomR * 6.5
        if (!REDUCED) alpha *= .8 + .2 * Math.sin(time * s.sp + s.ph)
        if (hasEmph) { if (on) { alpha = Math.min(1, alpha * 1.3 + .25); size *= 1.55 } else alpha *= .13 }
        alpha *= dimF * (m.showFeats && !on ? .55 : 1)
        if (alpha < .01) continue
        X.globalAlpha = alpha; X.drawImage(sprite(s.col), x - size / 2, y - size / 2, size, size)
        if (size > 9) { X.fillStyle = "#fff"; X.fillRect(x - .6, y - .6, 1.2, 1.2) }
      }
      X.globalCompositeOperation = "source-over"
      if (!m.showFeats) {
        X.textBaseline = "middle"; const taken: number[][] = []
        for (const r of sky.regions.slice(0, 9)) {
          const fs = Math.max(13, Math.min(24, 11 + r.spread * sc * .08)), gap = fs * .42
          X.font = `300 ${fs}px ${FS}`
          const w = [...r.kind].reduce((a, c) => a + X.measureText(c).width + gap, 0), x = sx(r.x), y = sy(r.y) - r.spread * sc * .95 - 8
          if (taken.some((t) => Math.abs(t[0] - x) < (t[2] + w) / 2 + 10 && Math.abs(t[1] - y) < fs + 6)) continue
          taken.push([x, y, w])
          X.globalAlpha = (hasEmph ? .18 : .78) * dimF; X.fillStyle = r.col; X.shadowColor = "#05060a"; X.shadowBlur = 6; spaced(r.kind, x, y, gap); X.shadowBlur = 0
        }
      }
      if (!hasEmph && m.tMax === Infinity && !m.showFeats && !REDUCED) {
        X.strokeStyle = "rgba(243,194,107,.8)"; X.lineWidth = 1
        for (const s of sky.stars) { if (!s.nova) continue; const ph = (time * .35 + s.ph) % 1; X.globalAlpha = (1 - ph) * (1 - ph) * .55 * dimF; X.beginPath(); X.arc(sx(s.x), sy(s.y), 3 + ph * 20, 0, 6.283); X.stroke() }
      }
      if (m.pulse && !REDUCED) {
        let live = false; X.strokeStyle = "#f3c26b"; X.lineWidth = 1
        for (const [i, r] of m.pulse) {
          const ph = time - m.pulseT - r * .045; if (ph > 1.2) continue; live = true; if (ph < 0) continue
          const s = sky.stars[i]; if (!s) continue
          X.globalAlpha = Math.pow(1 - ph / 1.2, 2) * .8 * dimF; X.beginPath(); X.arc(sx(s.x), sy(s.y), 2 + easeOut(ph / 1.2) * 28, 0, 6.283); X.stroke()
        }
        if (!live) useMap.setState({ pulse: null })
      }
      if (m.showFeats && m.feats.length) {
        X.globalCompositeOperation = "lighter"; X.fillStyle = "#f3c26b"
        for (const f of m.feats) {
          const x = sx(f.x), y = sy(f.y); if (x < -10 || y < -10 || x > W + 10 || y > H + 10) continue
          const on = m.selFeat === f || m.featHover === f.feature
          X.globalAlpha = on ? 1 : (m.selFeat ? .1 : .45) * dimF
          const z = (on ? 7 : 2.2) * Math.pow(T.k, .3)
          X.fillRect(x - z / 2, y - .45, z, .9); X.fillRect(x - .45, y - z / 2, .9, z)
        }
        X.globalCompositeOperation = "source-over"
        const boxes: number[][] = [], max = m.selFeat ? 1 : Math.round(8 + T.k * 12); let n = 0
        X.font = `12.5px ${FS}`; X.textAlign = "left"; X.textBaseline = "middle"
        const order = m.selFeat ? [m.selFeat] : m.feats.toSorted((a, b) => b.enrich_z - a.enrich_z)
        for (const f of order) {
          if (n >= max) break; const x = sx(f.x) + 8, y = sy(f.y); if (x < 0 || y < 24 || x > W - 60 || y > H - 24) continue
          const t = f.label.length > 16 ? f.label.slice(0, 15) + "…" : f.label, w = X.measureText(t).width
          if (boxes.some((b) => x < b[2] + 6 && x + w > b[0] - 6 && y - 9 < b[3] && y + 9 > b[1])) continue
          boxes.push([x, y - 9, x + w, y + 9]); n++
          X.globalAlpha = m.selFeat ? 1 : .8 * (1 - dim * .5); X.fillStyle = m.selFeat ? "#ffe6b0" : "#e8d2a2"; X.fillText(t, x, y)
        }
      }
      X.textAlign = "left"; X.textBaseline = "middle"; X.font = `9.5px ${FM}`
      const used: number[][] = []
      for (const [i, label] of m.labels) {
        const s = sky.stars[i]; if (!s || (m.tMax < Infinity && s.t > m.tMax)) continue; const x = sx(s.x), y = sy(s.y)
        X.globalAlpha = .8 * dimF; X.strokeStyle = "#f3c26b"; X.lineWidth = .8; X.beginPath(); X.arc(x, y, 7.5, 0, 6.283); X.stroke()
        if (used.some(([ux, uy]) => Math.abs(ux - x) < 18 && Math.abs(uy - y) < 12)) continue
        used.push([x, y]); X.globalAlpha = .95 * dimF; X.fillStyle = "#f3c26b"; X.fillText(label, x + 10, y - 10)
      }
      for (const i of new Set([m.hover, m.focus])) {
        if (i < 0 || !sky.stars[i]) continue
        const s = sky.stars[i], x = sx(s.x), y = sy(s.y), rr = 12 + (REDUCED ? 0 : Math.sin(time * 3) * 1.5)
        X.globalAlpha = 1; X.strokeStyle = "#fff"; X.lineWidth = 1; X.beginPath(); X.arc(x, y, rr, 0, 6.283); X.stroke()
        X.beginPath(); for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { X.moveTo(x + dx * (rr + 4), y + dy * (rr + 4)); X.lineTo(x + dx * (rr + 10), y + dy * (rr + 10)) } X.stroke()
      }
      X.globalAlpha = 1
    }

    return () => {
      cancelAnimationFrame(raf); removeEventListener("resize", resize); sel.on(".zoom", null)
      C.removeEventListener("pointermove", onMove); C.removeEventListener("pointerleave", onLeave); C.removeEventListener("click", onClick)
    }
  }, [])

  return (
    <>
      <canvas ref={ref} className="fixed inset-0 z-0 size-full touch-none [@media(pointer:fine)]:cursor-none"
        role="img" aria-label="星图：每颗星是一段对话，离得近的说的是相近的事" />
      <div ref={cursor} aria-hidden data-on="false" data-lock="false"
        className="pointer-events-none fixed top-0 left-0 z-[8] -mt-[15px] -ml-[15px] size-[30px] rounded-full border border-ink/50 opacity-0 transition-[width,height,margin,border-color,opacity] duration-300 data-[on=true]:opacity-100 data-[lock=true]:-mt-[22px] data-[lock=true]:-ml-[22px] data-[lock=true]:size-[44px] data-[lock=true]:border-amber after:absolute after:top-1/2 after:left-1/2 after:-m-[1.5px] after:size-[3px] after:rounded-full after:bg-ink [@media(pointer:coarse)]:hidden" />
      <SkyTip tip={tip} />
    </>
  )
}

function SkyTip({ tip }: { tip: Tip }) {
  const ref = useRef<HTMLDivElement>(null)
  const [pos, setPos] = useState({ x: 0, y: 0 })
  useEffect(() => {
    if (!tip || !ref.current) return
    const w = ref.current.offsetWidth, h = ref.current.offsetHeight
    let x = tip.x + 18, y = tip.y + 14
    if (x + w > innerWidth - 12) x = tip.x - w - 18
    if (y + h > innerHeight - 12) y = tip.y - h - 14
    setPos({ x: Math.max(8, x), y: Math.max(8, y) })
  }, [tip])
  const s = tip?.star, f = tip?.feat
  return (
    <div ref={ref} role="tooltip" style={{ translate: `${pos.x}px ${pos.y}px` }}
      className={`glass pointer-events-none fixed top-0 left-0 z-30 max-w-72 rounded-xl border border-hair2 px-3.5 py-2.5 shadow-2xl transition-opacity duration-150 ${tip ? "opacity-100" : "opacity-0"}`}>
      {s && <>
        <div className="mb-1 flex items-center gap-2 font-mono text-[10px] tracking-[.14em] text-dim"><i className="size-1.5 rounded-full" style={{ background: s.col, boxShadow: `0 0 8px ${s.col}` }} />{s.cat} · {kindName(s.kind)}</div>
        <b className="block font-serif text-[15px] leading-snug font-normal text-ink">{s.title || "（无标题）"}</b>
        <small className="mt-1 block font-mono text-[10.5px] text-dim">{span(s.first, s.last)} · {s.n} 轮</small>
      </>}
      {f && <>
        <div className="mb-1 font-mono text-[10px] tracking-[.14em] text-amber">星座 F-{pad(f.feature, 5)}</div>
        <b className="block font-serif text-[15px] leading-snug font-normal text-ink">{f.label}</b>
        <small className="mt-1 block text-[12px] text-dim">{(f.label_note || "").slice(0, 70)}</small>
      </>}
    </div>
  )
}

/** Fit helper for views: frame a set of stars. */
export const frame = (stars: Star[], maxK = 4) => { if (stars.length) fit(stars.map((s) => [s.x, s.y]), maxK) }
