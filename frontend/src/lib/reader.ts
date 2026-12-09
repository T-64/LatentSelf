import { create } from "zustand"
import { toast } from "sonner"
import { go, route, useRoute } from "@/lib/route"
import { useMap, useResults } from "@/store"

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
