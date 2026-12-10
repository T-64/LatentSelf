export const num = (n?: number | null) => Number(n || 0).toLocaleString("en-US")
export const pad = (n: number | string, w = 2) => String(n).padStart(w, "0")
export const dot = (ts?: string | null) => (ts ? ts.slice(0, 10).replace(/-/g, ".") : "—")
export function span(a?: string | null, b?: string | null) {
  const x = dot(a), y = dot(b)
  if (!b || x === y) return x
  return x.slice(0, 4) === y.slice(0, 4) ? `${x} – ${y.slice(5)}` : `${x} – ${y}`
}
export const srcOf = (id: string) =>
  id.startsWith("aistudio:") ? "AI Studio" : id.startsWith("claude-code:") ? "Claude Code" : id.startsWith("claude:") ? "Claude" : "Gemini"
export const pct = (x: number, d = 1) => (x * 100).toFixed(d) + "%"
export const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches
export const isMobile = () => innerWidth <= 760

export const KIND: Record<string, string> = {
  技术与工具: "#8db6ff", 健康: "#ff8a6a", 社会与思想: "#c5a3ff", 语言: "#ffd57e", 饮食: "#a7e58b", 学习: "#6fe0d2",
  文化娱乐: "#ff9fd4", 工作与求职: "#f6ae6b", 出行旅行: "#8fd8ff", 人际与情感: "#ffb8b0", 居住与生活: "#dcc9a3", 其他: "#d8d2c4",
}
export const kc = (k?: string | null) => KIND[k ?? ""] ?? KIND["其他"]
export const kindName = (k?: string | null) => (k === "其他" || !k ? "未归类" : k)

const reEsc = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
/** One regex for every word to highlight, longest first so 学德语 wins over 德语. */
export function wordsRe(words?: string[] | null) {
  const ws = [...new Set((words ?? []).filter(Boolean))].sort((a, b) => b.length - a.length)
  return ws.length ? new RegExp(ws.map(reEsc).join("|"), "g") : null
}
