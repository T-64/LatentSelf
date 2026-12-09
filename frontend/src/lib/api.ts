import { keepPreviousData, useQuery } from "@tanstack/react-query"

export async function getJSON<T>(path: string): Promise<T> {
  const r = await fetch(path)
  const j = await r.json().catch(() => ({ error: `HTTP ${r.status}` }))
  if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`)
  return j as T
}

export type StarRow = [string, number, number, string, string, number, string, string]
export type Snippet = { turn_id: string; text: string; pasted?: boolean }
export type Result = {
  conv_id: string; title: string; summary: string; kinds: string[]; first_ts: string; last_ts: string
  n_turns: number; snippets: Snippet[]; literal?: boolean
}
export type Pack = { topic: string; hits: number; chars: number; excerpt: string }
export type SearchPage = { query: string; notices: string[]; total: number; results: Result[]; split: string[]; memory: Pack[] }
export type Overview = {
  conversations: number; first: string; last: string; turns: number; own_turns: number
  recent: { conv_id: string; last_ts: string; title: string }[]; digest: { period: string; body_md: string } | null
}
export type Turn = {
  id: string; ts: string; prompt: string; pasted: boolean; files: string[]; answer: string; answer_omitted: number; html: string
}
export type Conversation = {
  id: string; source: string; first_ts: string; last_ts: string; title: string | null; summary: string | null
  kinds: string[]; url: string | null; turns: Turn[]
}
export type Feature = {
  feature: number; label: string; label_note: string; enrich_z: number; freq_self: number; freq_base: number
  n: number; score: number | null; method: string | null; x?: number; y?: number
}
export type FeatureDetail = Feature & {
  months: [string, number][]; stars: [string, number][]
  samples: { text: string; omitted: number; ts: string; act: number; conv_id: string | null }[]
  together: { feature: number; label: string | null; n: number }[]
}
export type Peek = {
  query: string; words: string[]; n: number; ids: string[]
  titles: { conv_id: string; title: string; last_ts: string }[]
  packs: { topic: string; hits: number }[]; features: { feature: number; label: string }[]
}

const pending = (d: unknown) => (d && typeof d === "object" && "pending" in d ? 2000 : false)

export const useSky = () =>
  useQuery({ queryKey: ["sky"], queryFn: () => getJSON<{ stars?: StarRow[]; pending?: boolean }>("/api/sky"),
    refetchInterval: (q) => pending(q.state.data), staleTime: Infinity })
export const useOverview = () => useQuery({ queryKey: ["overview"], queryFn: () => getJSON<Overview>("/api/overview"), staleTime: 60_000 })
export const useSearch = (p: { q: string; own: boolean; sort: string; since: string }) =>
  useQuery({ queryKey: ["search", p], enabled: !!p.q, staleTime: 60_000,
    queryFn: ({ signal }) => fetch(`/api/search?${new URLSearchParams({ q: p.q, own: p.own ? "1" : "0", sort: p.sort, since: p.since })}`, { signal })
      .then(async (r) => { const j = await r.json(); if (!r.ok) throw new Error(j.error); return j as SearchPage }) })
export const usePeek = (q: string) =>
  useQuery({ queryKey: ["peek", q], enabled: !!q, placeholderData: keepPreviousData, staleTime: 60_000,
    queryFn: () => getJSON<Peek>("/api/peek?q=" + encodeURIComponent(q)) })
export const useBrowse = (kind: string) =>
  useQuery({ queryKey: ["browse", kind], enabled: !!kind, queryFn: () => getJSON<{ total: number; results: Result[] }>("/api/browse?kind=" + encodeURIComponent(kind)) })
export const useConversation = (id: string | null) =>
  useQuery({ queryKey: ["conv", id], enabled: !!id, staleTime: Infinity, queryFn: () => getJSON<Conversation>("/api/conversation?id=" + encodeURIComponent(id!)) })
export const useFeatures = () =>
  useQuery({ queryKey: ["features"], staleTime: Infinity,
    queryFn: () => getJSON<{ features: Feature[]; placed: boolean }>("/api/features"),
    refetchInterval: (q) => (q.state.data && !q.state.data.placed ? 3000 : false) })
export const useFeature = (id: number | null) =>
  useQuery({ queryKey: ["feature", id], enabled: id != null, staleTime: Infinity, queryFn: () => getJSON<FeatureDetail>("/api/feature?id=" + id) })
export const useMemory = () => useQuery({ queryKey: ["memory"], staleTime: Infinity, queryFn: () => getJSON<{ packs: Pack[] }>("/api/memory") })
export const usePack = (topic: string | null) =>
  useQuery({ queryKey: ["pack", topic], enabled: !!topic, staleTime: Infinity, queryFn: () => getJSON<{ topic: string; text: string }>("/api/memory?topic=" + encodeURIComponent(topic!)) })
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export const useExplain = () => useQuery({ queryKey: ["explain"], staleTime: Infinity, queryFn: () => getJSON<any>("/api/explain"), refetchInterval: (q) => pending(q.state.data) })
export const useExplainSample = (on: boolean) =>
  useQuery({ queryKey: ["explain-sample"], enabled: on, staleTime: Infinity,
    queryFn: () => getJSON<{ points: { id: string; title: string; kind: string; p: number[] }[] }>("/api/explain/sample") })
export const useExplainSearch = (q: string) =>
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  useQuery({ queryKey: ["explain-search", q], enabled: !!q, staleTime: Infinity, queryFn: () => getJSON<any>("/api/explain/search?q=" + encodeURIComponent(q)) })
