import { create } from "zustand"
import type { Feature, StarRow } from "./lib/api"
import { kc, pad } from "./lib/format"

export type Star = {
  i: number; id: string; x: number; y: number; first: string; last: string; n: number; kind: string; title: string
  t: number; tl: number; r: number; ph: number; sp: number; col: string; cat: string; nova: boolean
}
export type Region = { kind: string; n: number; x: number; y: number; spread: number; col: string }
export type Month = { m: string; n: number; t: number }
export type View = { l: number; r: number; t: number; b: number }
export type PlacedFeature = Feature & { x: number; y: number }

type SkyState = { ready: boolean; stars: Star[]; byId: Map<string, Star>; regions: Region[]; months: Month[]; tLast: number }

export const useSky = create<SkyState & { load: (rows: StarRow[]) => void }>((set) => ({
  ready: false, stars: [], byId: new Map(), regions: [], months: [], tLast: 0,
  load(rows) {
    const stars: Star[] = rows.map(([id, x, y, first, last, n, kind, title], i) => ({
      i, id, x, y, first, last, n, kind, title, t: Date.parse(first), tl: Date.parse(last),
      r: .75 + Math.log2(1 + n) * .5, ph: Math.random() * 6.28, sp: .6 + Math.random() * 1.6, col: kc(kind),
      cat: "LS-" + pad(i + 1, 4), nova: false,
    }))
    const tLast = Math.max(...stars.map((s) => s.tl))
    stars.forEach((s) => (s.nova = s.tl >= tLast - 6 * 864e5))
    const by = Map.groupBy(stars, (s) => s.kind)
    const regions = [...by].filter(([k, a]) => k !== "其他" && a.length >= 12).map(([kind, a]) => {
      const med = (f: (s: Star) => number) => a.map(f).toSorted((p, q) => p - q)[a.length >> 1]
      const x = med((s) => s.x), y = med((s) => s.y)
      const near = a.map((s) => Math.hypot(s.x - x, s.y - y)).toSorted((p, q) => p - q)
      return { kind, n: a.length, x, y, spread: near[Math.floor(near.length * .6)] || .1, col: kc(kind) }
    }).toSorted((p, q) => q.n - p.n)
    const months = [...Map.groupBy(stars, (s) => s.first.slice(0, 7))].toSorted((a, b) => a[0].localeCompare(b[0]))
      .map(([m, a]) => ({ m, n: a.length, t: Date.parse(m + "-01") }))
    set({ ready: true, stars, byId: new Map(stars.map((s) => [s.id, s])), regions, months, tLast })
  },
}))

/** What the sky shows right now. The canvas reads this every frame with getState(), so updates don't re-render React. */
type MapState = {
  emph: Set<number> | null; labels: Map<number, string>; path: Star[]; edges: [Star, Star][]; edgeT: number
  focus: number; hover: number; featHover: number; showFeats: boolean; feats: PlacedFeature[]; selFeat: PlacedFeature | null
  dimGoal: number; tMax: number; pulse: [number, number][] | null; pulseT: number
  view: View | null; fitReq: { points: [number, number][]; maxK: number; snap: boolean; n: number } | null
  matchMonths: Map<string, number> | null
}
const blank = (): Omit<MapState, "view" | "fitReq" | "tMax"> => ({
  emph: null, labels: new Map(), path: [], edges: [], edgeT: 0, focus: -1, hover: -1, featHover: -1, showFeats: false,
  feats: [], selFeat: null, dimGoal: 0, pulse: null, pulseT: 0, matchMonths: null,
})
export const useMap = create<MapState>(() => ({ ...blank(), tMax: Infinity, view: null, fitReq: null }))
export const resetMap = () => useMap.setState(blank())
export const fit = (points: [number, number][], maxK = 6, snap = false) =>
  useMap.setState((s) => ({ fitReq: { points, maxK, snap, n: (s.fitReq?.n ?? 0) + 1 } }))
export const fitAll = (snap = false) => fit(useSky.getState().stars.map((s) => [s.x, s.y]), 1.4, snap)
export const pulse = (idx: number[]) => useMap.setState({ pulse: idx.map((i, r) => [i, r]), pulseT: performance.now() / 1000 })

/** The result list the reader steps through with j/k, and the words each query was split into. */
type Results = { ids: string[]; q: string; split: Map<string, string[]> }
export const useResults = create<Results>(() => ({ ids: [], q: "", split: new Map() }))
export const wordsFor = (q?: string | null) => (q ? [q, ...(useResults.getState().split.get(q) ?? [])] : null)
