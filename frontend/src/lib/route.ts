import { useSyncExternalStore } from "react"

/** Hash routes (#/search?q=…) so the page works from a plain static file server with no rewrites. */
export type Route = { path: string; params: URLSearchParams }

const read = (): Route => {
  const [path, qs] = (location.hash.slice(1) || "/").split("?")
  return { path: path || "/", params: new URLSearchParams(qs || "") }
}
let current = read()
let key = location.hash
const subscribe = (cb: () => void) => {
  const on = () => { if (location.hash !== key) { key = location.hash; current = read() } cb() }
  addEventListener("hashchange", on)
  return () => removeEventListener("hashchange", on)
}
export const useRoute = () => useSyncExternalStore(subscribe, () => current)
export const route = () => current

export function go(path: string, params?: Record<string, string | number | null | undefined> | null, { replace = false } = {}) {
  const clean = Object.fromEntries(Object.entries(params ?? {}).filter(([, v]) => v != null).map(([k, v]) => [k, String(v)]))
  const qs = new URLSearchParams(clean).toString()
  const hash = "#" + path + (qs ? "?" + qs : "")
  if (replace) { history.replaceState(null, "", hash); dispatchEvent(new HashChangeEvent("hashchange")) }
  else location.hash = hash
}
