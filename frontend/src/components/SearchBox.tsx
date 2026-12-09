import { useEffect, useRef, useState } from "react"
import { Command as CommandPrimitive } from "cmdk"
import { BookText, CornerDownLeft, History, Sparkles, MessageSquare, Crosshair } from "lucide-react"
import { CommandGroup, CommandItem, CommandList } from "@/components/ui/command"
import { Kbd } from "@/components/ui/kbd"
import { usePeek } from "@/lib/api"
import { dot, num } from "@/lib/format"
import { Hl } from "@/lib/hl"
import { recent } from "@/lib/recent"
import { go } from "@/lib/route"
import { openPack } from "@/components/Reader"
import { cn } from "@/lib/utils"

function useDebounced<T>(value: T, ms: number) {
  const [v, setV] = useState(value)
  useEffect(() => { const t = setTimeout(() => setV(value), ms); return () => clearTimeout(t) }, [value, ms])
  return v
}

/** The telescope: a cmdk combobox. Typing peeks at titles, memory packs and features; Enter runs the full search. */
export function SearchBox({ initial = "", onSubmit, onPeek, big, id }: {
  initial?: string; onSubmit: (q: string) => void; onPeek?: (d: ReturnType<typeof usePeek>["data"] | null) => void; big?: boolean; id?: string
}) {
  const [value, setValue] = useState(initial)
  const [open, setOpen] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const q = useDebounced(value.trim(), 120)
  const peek = usePeek(q)
  const d = q && peek.data?.query === q ? peek.data : null
  useEffect(() => { setValue(initial) }, [initial])
  useEffect(() => { onPeek?.(q ? d : null) }, [d, q]) // eslint-disable-line react-hooks/exhaustive-deps

  const choose = (fn: () => void) => { setOpen(false); input.current?.blur(); fn() }
  const submit = (v = value.trim()) => { if (v) choose(() => onSubmit(v)) }
  const past = recent().filter((x) => x !== value.trim())

  return (
    <CommandPrimitive shouldFilter={false} loop label="搜索对话" className="relative"
      onKeyDown={(e) => { if (e.key === "Escape") { setOpen(false); input.current?.blur() } }}>
      <div className={cn("group flex items-center gap-3 border-b border-hair2 transition-colors focus-within:border-amber", big ? "py-3" : "py-2")}>
        <Crosshair className={cn("shrink-0 text-dim transition-colors group-focus-within:text-amber", big ? "size-5" : "size-4")} strokeWidth={1.2} />
        <CommandPrimitive.Input ref={input} id={id} value={value} placeholder="观测什么？膝盖、德语、换汇…" aria-label="搜索对话"
          onValueChange={(v) => { setValue(v); setOpen(true) }} onFocus={() => setOpen(true)} onBlur={() => setTimeout(() => setOpen(false), 120)}
          onKeyDown={(e) => {
            // Enter with nothing highlighted searches the typed text; cmdk handles Enter on a highlighted row.
            if (e.key === "Enter" && !document.querySelector("[cmdk-item][data-selected=true]")) { e.preventDefault(); submit() }
          }}
          className={cn("min-w-0 flex-1 bg-transparent font-serif text-ink outline-none placeholder:text-dim/80", big ? "text-[clamp(18px,1.6vw,22px)]" : "text-base")} />
        {big && <Kbd className="border border-hair2 bg-transparent font-mono text-dim">/</Kbd>}
      </div>
      {open && (past.length > 0 || d) && (
        <CommandList className="absolute bg-popover backdrop-blur-xl inset-x-0 top-full z-40 mt-2 max-h-[min(420px,52dvh)] rounded-xl border border-hair2 p-1 shadow-2xl">
          {!value.trim() && past.length > 0 && <CommandGroup heading="最近搜过">
            {past.map((r) => <CommandItem key={r} value={"r:" + r} onSelect={() => submit(r)}><History className="text-dim" />{r}</CommandItem>)}
          </CommandGroup>}
          {d && <>
            <CommandGroup heading="观测">
              <CommandItem value="search" onSelect={() => submit()}>
                <CornerDownLeft className="text-amber" />在星图里找「{value.trim()}」
                <span className="ml-auto font-mono text-[11px] text-dim">{d.n ? `约 ${num(d.n)} 段` : ""}</span>
              </CommandItem>
            </CommandGroup>
            {d.titles.length > 0 && <CommandGroup heading="对话标题">
              {d.titles.map((t) => <CommandItem key={t.conv_id} value={"c:" + t.conv_id} onSelect={() => choose(() => go("/c/" + encodeURIComponent(t.conv_id), { q }))}>
                <MessageSquare className="text-dim" /><span className="truncate"><Hl text={t.title} words={d.words} /></span>
                <span className="ml-auto shrink-0 font-mono text-[11px] text-dim">{dot(t.last_ts)}</span>
              </CommandItem>)}
            </CommandGroup>}
            {d.packs.length > 0 && <CommandGroup heading="星表">
              {d.packs.map((p) => <CommandItem key={p.topic} value={"p:" + p.topic} onSelect={() => choose(() => openPack(p.topic, q))}>
                <BookText className="text-dim" />{p.topic}<span className="ml-auto font-mono text-[11px] text-dim">提到 {p.hits} 次</span>
              </CommandItem>)}
            </CommandGroup>}
            {d.features.length > 0 && <CommandGroup heading="星座">
              {d.features.map((f) => <CommandItem key={f.feature} value={"f:" + f.feature} onSelect={() => choose(() => go("/features", { f: f.feature }))}>
                <Sparkles className="text-amber/80" /><Hl text={f.label} words={d.words} />
              </CommandItem>)}
            </CommandGroup>}
          </>}
        </CommandList>
      )}
    </CommandPrimitive>
  )
}
