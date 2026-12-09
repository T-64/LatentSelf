import { ChevronDown } from "lucide-react"
import { useState } from "react"
import { Skeleton } from "@/components/ui/skeleton"
import { cn } from "@/lib/utils"

/** The glass card on the left (desktop) or bottom (mobile) that holds a view's list. */
export function Panel({ eyebrow, title, sub, tools, children }: { eyebrow: string; title: React.ReactNode; sub?: React.ReactNode; tools?: React.ReactNode; children: React.ReactNode }) {
  const [min, setMin] = useState(false)
  return (
    <aside aria-live="polite" className={cn("glass pointer-events-auto flex h-full min-h-0 flex-col overflow-hidden max-md:overflow-y-auto max-md:overscroll-contain rounded-2xl border border-hair shadow-[0_20px_60px_rgba(0,0,0,.45)]", min && "max-md:h-auto")}>
      <button className="mx-auto mt-2 h-1 w-10 shrink-0 rounded-full bg-hair2 md:hidden" aria-label="展开或收起" onClick={() => setMin(!min)} />
      <header className="shrink-0 border-b border-hair px-5 pt-4 pb-3 md:px-6 md:pt-5">
        <div className="flex items-center justify-between"><div className="eyebrow">{eyebrow}</div>
          <button className="text-dim md:hidden" onClick={() => setMin(!min)} aria-label="展开或收起"><ChevronDown className={cn("size-4 transition-transform", min && "rotate-180")} /></button></div>
        <h2 className="mt-1.5 font-serif text-[clamp(22px,1.9vw,28px)] leading-snug font-normal text-ink">{title}</h2>
        {sub && <p className="mt-1.5 text-[13px] leading-relaxed text-dim">{sub}</p>}
        {tools && <div className={cn(min && "max-md:hidden")}>{tools}</div>}
      </header>
      <div className={cn("min-h-0 flex-1 overflow-y-auto overscroll-contain px-3 py-3 max-md:flex-none max-md:overflow-visible md:px-4", min && "max-md:hidden")}>{children}</div>
    </aside>
  )
}

export const Rows = ({ n = 5 }) => <div className="space-y-2 p-2">{Array.from({ length: n }, (_, i) => <Skeleton key={i} className="h-[76px] rounded-xl bg-muted" />)}</div>
export const Empty = ({ title, children }: { title: string; children?: React.ReactNode }) =>
  <div className="px-4 py-14 text-center font-serif text-[14px] leading-relaxed text-dim"><b className="mb-1.5 block text-[17px] font-normal text-soft">{title}</b>{children}</div>
export const Sec = ({ children }: { children: React.ReactNode }) => <div className="eyebrow px-2 pt-5 pb-2">{children}</div>
