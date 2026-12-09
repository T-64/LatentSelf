const KEY = "latentself.recent"
export const recent = (): string[] => { try { return JSON.parse(localStorage.getItem(KEY) || "[]") } catch { return [] } }
export const remember = (q: string) => { try { localStorage.setItem(KEY, JSON.stringify([q, ...recent().filter((x) => x !== q)].slice(0, 6))) } catch { /* private mode */ } }
