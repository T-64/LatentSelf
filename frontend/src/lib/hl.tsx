import { Fragment } from "react"
import { wordsRe } from "./format"

/** Highlight words inside plain text as React nodes (no HTML strings). */
export function Hl({ text, words }: { text?: string | null; words?: string[] | null }) {
  const re = wordsRe(words)
  if (!text) return null
  if (!re) return <>{text}</>
  const out: React.ReactNode[] = []
  let last = 0, i = 0
  for (const m of text.matchAll(re)) {
    out.push(<Fragment key={i++}>{text.slice(last, m.index)}</Fragment>, <mark key={i++}>{m[0]}</mark>)
    last = m.index! + m[0].length
  }
  out.push(<Fragment key={i}>{text.slice(last)}</Fragment>)
  return <>{out}</>
}
