import { lazy, Suspense, useEffect, useLayoutEffect, useRef, useState } from "react"
import * as m from "motion/react-m"
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable"
import { Drawer, DrawerContent, DrawerTitle } from "@/components/ui/drawer"
import { StarMap } from "@/components/StarMap"
import { TimeBar } from "@/components/TimeBar"
import { closeReader, stepResult, useSide, useTarget } from "@/lib/reader"
// The reader brings Markdown, the sanitizer and charts; it loads the first time something is opened.
const Reader = lazy(() => import("@/components/Reader"))
import { Hero, Legend } from "@/views/Home"
import { BrowseView, SearchView } from "@/views/Search"
import { FeaturesView, MemoryView } from "@/views/Features"
// The explainer brings the chart and t-SNE code; load it only when someone opens it.
const HowView = lazy(() => import("@/views/How").then((m) => ({ default: m.HowView })))
// Recommendations bring Markdown for the taste profile; load them on first visit.
const RecsView = lazy(() => import("@/views/Recs").then((m) => ({ default: m.RecsView })))
import { useSky as useSkyQuery } from "@/lib/api"
import { go, useRoute, type Route } from "@/lib/route"
import { fitAll, resetMap, useMap, useSky } from "@/store"
import { cn } from "@/lib/utils"

const TABS = [["/", "sky", "I", "星空"], ["/features", "features", "II", "星座"], ["/memory", "memory", "III", "星表"], ["/recs", "recs", "IV", "推荐"], ["/how", "how", "V", "原理"]] as const
const tabOf = (p: string) => (p === "/features" ? "features" : p === "/memory" ? "memory" : p === "/recs" ? "recs" : p === "/how" ? "how" : "sky")

function useMobile() {
  const [m, setM] = useState(() => matchMedia("(max-width: 760px)").matches)
  useEffect(() => { const q = matchMedia("(max-width: 760px)"), on = () => setM(q.matches); q.addEventListener("change", on); return () => q.removeEventListener("change", on) }, [])
  return m
}

function Masthead({ tab }: { tab: string }) {
  return (
    <header className="pointer-events-none fixed inset-x-0 top-0 z-20 flex h-[72px] items-center justify-between bg-gradient-to-b from-night/85 to-transparent px-[clamp(16px,3vw,40px)]">
      <a href="#/" className="pointer-events-auto flex items-baseline gap-3">
        <b className="font-display text-[22px] font-normal tracking-wide text-ink">LatentSelf</b>
        <small className="font-serif text-[12px] tracking-[.3em] text-dim max-sm:hidden">潜我星图</small>
      </a>
      <nav className="pointer-events-auto relative flex gap-[clamp(10px,2vw,28px)]" aria-label="视图">
        {TABS.map(([href, id, n, t]) => (
          <a key={id} href={"#" + href} aria-current={tab === id ? "page" : undefined}
            className={cn("relative flex items-baseline gap-1.5 py-2 font-serif text-[14.5px] transition-colors", tab === id ? "text-ink" : "text-dim hover:text-soft")}>
            <i className="font-display text-[11px] text-dim not-italic max-sm:hidden">{n}</i>{t}
            {tab === id && <m.span layoutId="navdot" className="absolute -bottom-0.5 left-1/2 size-1 -translate-x-1/2 rounded-full bg-amber shadow-[0_0_8px_var(--amber)]" transition={{ type: "spring", stiffness: 420, damping: 34 }} />}
          </a>
        ))}
      </nav>
    </header>
  )
}

/** Covers the page until the sky is placed. Full-page views (星表, 推荐, 原理) don't need the map, so they show at once. */
function Boot({ skip }: { skip: boolean }) {
  const loaded = useSky((s) => s.ready)
  const ready = loaded || skip
  const q = useSkyQuery()
  const load = useSky((s) => s.load)
  const [slow, setSlow] = useState(false)
  useEffect(() => { if (q.data?.stars && !loaded) load(q.data.stars) }, [q.data, loaded, load])
  useEffect(() => { const t = setTimeout(() => setSlow(true), 4000); return () => clearTimeout(t) }, [])
  return (
    <div aria-hidden={ready} className={cn("fixed inset-0 z-50 grid place-items-center bg-night transition-opacity duration-1000", ready && "pointer-events-none opacity-0")}>
      <div className="text-center"><b className="font-display text-3xl font-normal text-ink">LatentSelf</b>
        <p className="mt-3 font-mono text-[11px] tracking-[.2em] text-dim">{q.isError ? "连不上本机服务：" + (q.error as Error).message : slow ? "第一次要计算每颗星的位置，大约半分钟" : "正在校准星图"}</p>
        <i className="mx-auto mt-5 block h-px w-24 animate-pulse bg-amber/60" /></div>
    </div>
  )
}

/** Measures the transparent middle panel, so fits frame stars inside what is actually visible. */
function SkyWindow({ timebar, insetR = 0, mobile }: { timebar: boolean; insetR?: number; mobile: boolean }) {
  const ref = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const el = ref.current; if (!el) return
    let last = 0, t = 0
    const measure = () => {
      const r = el.getBoundingClientRect()
      const v = { l: r.left + 24, r: r.right - 24 - insetR, t: r.top + 16, b: r.bottom - (timebar ? (mobile ? 96 : 120) : 20) }
      if (v.r - v.l < 160) { v.l = 24; v.r = innerWidth - 24 }
      if (v.b - v.t < 120) { v.t = 80; v.b = Math.max(v.b, 200) }
      useMap.setState({ view: v })
      // While a panel is being dragged, re-frame at most every 120 ms.
      const now = performance.now(); clearTimeout(t)
      const refit = () => { const f = useMap.getState().fitReq; if (f) useMap.setState({ fitReq: { ...f, snap: true, n: f.n + 1 } }) }
      if (now - last > 120) { last = now; refit() } else t = window.setTimeout(refit, 140)
    }
    const ro = new ResizeObserver(measure); ro.observe(el); measure()
    return () => { ro.disconnect(); clearTimeout(t) }
  }, [timebar, insetR, mobile])
  return <div ref={ref} className="pointer-events-none size-full" />
}

function ListView({ route }: { route: Route }) {
  if (route.path === "/search") return <SearchView route={route} />
  if (route.path === "/browse") return <BrowseView route={route} />
  if (route.path === "/features") return <FeaturesView route={route} />
  return <Hero />
}

export default function App() {
  const r = useRoute()
  const target = useTarget()
  const mobile = useMobile()
  // A conversation opens over whatever view was showing; on a cold load it opens over the home sky.
  const [base, setBase] = useState<Route>(() => (r.path.startsWith("/c/") ? { path: "/", params: new URLSearchParams() } : r))
  useEffect(() => { if (!r.path.startsWith("/c/")) setBase(r) }, [r])
  const baseKey = base.path + "?" + [...base.params].filter(([k]) => k !== "f").map((p) => p.join("=")).join("&")
  // Layout effect: runs before the new view's own effects, so a view can set the sky up after the reset.
  useLayoutEffect(() => { resetMap(); useSide.setState({ side: null }) }, [baseKey])
  const tab = tabOf(base.path)
  const full = base.path === "/memory" || base.path === "/how" || base.path === "/recs"
  const home = !["/search", "/browse", "/features", "/memory", "/how", "/recs"].includes(base.path)
  useEffect(() => { if (home) document.title = "LatentSelf · 潜我星图" }, [home])

  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      if (e.key === "Escape" && target) return closeReader()
      if (/INPUT|TEXTAREA|SELECT/.test((e.target as HTMLElement).tagName) || e.metaKey || e.ctrlKey || e.altKey) return
      if (e.key === "/") { e.preventDefault(); const i = document.querySelector<HTMLInputElement>("[cmdk-input]"); if (i) i.focus(); else go("/") }
      if (target?.kind === "conv" && (e.key === "j" || e.key === "k")) { e.preventDefault(); stepResult(e.key === "j" ? 1 : -1) }
    }
    addEventListener("keydown", on); return () => removeEventListener("keydown", on)
  }, [target])
  useEffect(() => { if (!target && base.path === "/features") fitAll(false) }, [target, base.path])

  const list = !full && <ListView route={base} />
  return (
    <>
      <StarMap />
      <div aria-hidden className="pointer-events-none fixed inset-0 z-[1] bg-[radial-gradient(ellipse_at_center,transparent_55%,rgba(0,0,0,.55))]" />
      <Masthead tab={tab} />
      <TimeBar hidden={full || (mobile && !!target)} />
      {base.path === "/memory" && <MemoryView />}
      {base.path === "/how" && <Suspense><HowView /></Suspense>}
      {base.path === "/recs" && <Suspense><RecsView /></Suspense>}

      {!mobile ? (
        <ResizablePanelGroup orientation="horizontal" className="pointer-events-none fixed! inset-0 top-[72px] z-10 h-auto!">
          {list && <>
            <ResizablePanel id="list" defaultSize={home ? "36%" : 400} minSize={home ? "28%" : 320} maxSize={home ? "46%" : 620} className="pointer-events-none">
              <div className={cn("h-full pl-[clamp(16px,3vw,40px)]", home ? "pb-[130px]" : "pt-2 pb-[118px]")}>{list}</div>
            </ResizablePanel>
            {!home && <ResizableHandle className="pointer-events-auto mx-1 w-px bg-transparent after:w-3 hover:bg-amber/40 data-[separator=active]:bg-amber" />}
          </>}
          <ResizablePanel id="sky" minSize={160} className="relative">
            <SkyWindow timebar={!full} insetR={home && innerWidth >= 1024 ? 190 : 0} mobile={false} />
            {home && <Legend />}
          </ResizablePanel>
          {target && <>
            <ResizableHandle withHandle className="pointer-events-auto w-px bg-transparent after:w-3 [&>div]:bg-hair2 hover:[&>div]:bg-amber" />
            <ResizablePanel id="reader" defaultSize="46%" minSize={380} maxSize="72%" className="pointer-events-auto">
              <m.div className="h-full overflow-hidden rounded-tl-2xl shadow-[-20px_0_60px_rgba(0,0,0,.5)]" initial={{ x: 40, opacity: 0 }} animate={{ x: 0, opacity: 1 }} transition={{ duration: .45, ease: [.2, .8, .2, 1] }}>
                <Suspense fallback={<div className="paper h-full bg-background" />}><Reader target={target} /></Suspense>
              </m.div>
            </ResizablePanel>
          </>}
        </ResizablePanelGroup>
      ) : (
        <>
          <div className={cn("pointer-events-none fixed inset-x-0 top-[72px] z-[5]", !list ? "bottom-0" : home ? "bottom-[60dvh]" : "bottom-[54dvh]")}><SkyWindow timebar={!full && !list} mobile /></div>
          {list && <div className={cn("pointer-events-none fixed inset-x-0 bottom-0 z-10 px-3", home ? "top-[40dvh] pb-[100px]" : "top-[46dvh] pb-[112px]")}>
            {list}
          </div>}
          <Drawer open={!!target} onOpenChange={(o) => !o && closeReader()} swipeDirection="down">
            <DrawerContent className="paper h-[92dvh] overflow-hidden border-0 bg-background p-0">
              <DrawerTitle className="sr-only">阅读</DrawerTitle>
              {target && <Suspense fallback={<div className="paper h-full bg-background" />}><Reader target={target} /></Suspense>}
            </DrawerContent>
          </Drawer>
        </>
      )}
      <Boot skip={full} />
    </>
  )
}
