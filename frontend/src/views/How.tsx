/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useRef, useState } from "react"
import { Bar, BarChart, CartesianGrid, ComposedChart, Line, XAxis, YAxis, LabelList, Cell } from "recharts"
import { TSNE } from "@keckelt/tsne"
import { Crosshair, RotateCcw } from "lucide-react"
import { Button } from "@/components/ui/button"
import { ChartContainer, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { Slider } from "@/components/ui/slider"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { useExplain, useExplainSample, useExplainSearch } from "@/lib/api"
import { dot, kc, kindName, num, pad, pct } from "@/lib/format"
import { useMap } from "@/store"
import { cn } from "@/lib/utils"

const STEPS = [["原始数据", "raw"], ["清洗", "clean"], ["摘要", "summary"], ["向量", "vector"], ["星图", "layout"], ["搜索", "search"], ["星座", "sae"], ["星表", "memory"], ["边界", "privacy"]] as const
const ROUTE_NAME: Record<string, string> = { orig_prompt: "整个词 · 只在你说的话里", orig_any: "整个词 · 问和答的任何地方", exp_prompt: "拆出的词 · 你说的话里", exp_any: "拆出的词 · 任何地方" }
const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches

const Txt = ({ children }: { children: React.ReactNode }) => <p className="reveal my-5 max-w-[40em] font-serif text-[16px] leading-[2] text-soft [&_b]:font-medium [&_b]:text-ink [&_em]:text-amber [&_em]:not-italic">{children}</p>
const Fig = ({ children, cap, className }: { children: React.ReactNode; cap?: React.ReactNode; className?: string }) =>
  <figure className={cn("reveal my-7 rounded-2xl border border-hair bg-card p-5 md:p-6", className)}>{children}{cap && <figcaption className="mt-4 text-[12.5px] leading-relaxed text-dim">{cap}</figcaption>}</figure>
const Nums = ({ items }: { items: [number | string, string][] }) =>
  <div className="reveal my-7 grid grid-cols-2 gap-px overflow-hidden rounded-2xl bg-hair ring-1 ring-hair sm:grid-cols-3">{items.map(([n, t]) =>
    <div key={t} className="bg-night/90 px-5 py-4"><b className="num block text-[clamp(26px,2.4vw,34px)] font-normal text-ink">{typeof n === "number" ? num(n) : n}</b><span className="text-[12.5px] text-dim">{t}</span></div>)}</div>
const Formula = ({ children }: { children: React.ReactNode }) => <div className="reveal my-6 overflow-x-auto rounded-xl border border-amber/25 bg-amber/[.04] px-5 py-4 font-mono text-[13px] leading-[2] text-soft [&_em]:text-amber [&_em]:not-italic">{children}</div>
const Rules = ({ items }: { items: [string, React.ReactNode][] }) =>
  <div className="reveal my-6 grid gap-3 md:grid-cols-2">{items.map(([b, t]) => <div key={b} className="rounded-xl border border-hair p-4 text-[14px] leading-relaxed text-dim [&_code]:rounded [&_code]:bg-muted [&_code]:px-1 [&_code]:font-mono [&_code]:text-soft"><b className="mb-1 block font-serif text-[15.5px] font-normal text-ink">{b}</b>{t}</div>)}</div>
const H6 = ({ children }: { children: React.ReactNode }) => <h6 className="mt-5 mb-2 font-mono text-[10.5px] font-normal tracking-[.2em] text-dim">{children}</h6>
function Step({ i, id, eyebrow, title, children }: { i: number; id: string; eyebrow: string; title: string; children: React.ReactNode }) {
  return <section id={"st-" + id} className="scroll-mt-36 border-t border-hair py-[clamp(48px,9vh,96px)]">
    <header className="reveal mb-6 grid grid-cols-[auto_1fr] items-baseline gap-x-5">
      <i className="num row-span-2 text-[clamp(44px,5vw,64px)] leading-none text-amber/80 not-italic">{pad(i)}</i>
      <p className="eyebrow">{eyebrow}</p><h3 className="font-serif text-[clamp(24px,2.6vw,36px)] leading-snug font-normal text-ink">{title}</h3>
    </header>{children}</section>
}
const Bars = ({ rows, cap }: { rows: { label: React.ReactNode; v: number; max: number; c: string; n: string; key: string; muted?: boolean }[]; cap: React.ReactNode }) =>
  <Fig cap={cap}><div className="space-y-1.5">{rows.map((r) => <div key={r.key} className="grid grid-cols-[minmax(0,10em)_1fr_auto] items-center gap-3 text-[13px] text-soft max-sm:grid-cols-[minmax(0,7em)_1fr_auto]">
    <span className="truncate">{r.label}</span><i className="h-2 rounded-full" style={{ width: `${Math.max(1, r.v / r.max * 100)}%`, background: r.c, opacity: r.muted ? .55 : .85 }} /><small className="font-mono text-[11px] text-dim tabular-nums">{r.n}</small></div>)}</div></Fig>

export function HowView() {
  const q = useExplain()
  const root = useRef<HTMLDivElement>(null)
  const [on, setOn] = useState("raw")
  useEffect(() => { document.title = "原理 · LatentSelf"; useMap.setState({ dimGoal: .84 }); return () => useMap.setState({ dimGoal: 0 }) }, [])
  const d = q.data && !q.data.pending && !q.data.error ? q.data : null
  useEffect(() => {
    if (!d || !root.current) return
    const spy = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && setOn(e.target.id.slice(3))), { root: root.current, rootMargin: "-45% 0px -50% 0px" })
    root.current.querySelectorAll("section[id^=st-]").forEach((s) => spy.observe(s))
    return () => spy.disconnect()
  }, [d])
  return (
    <div ref={root} className="pointer-events-auto fixed inset-0 top-[72px] z-10 overflow-y-auto overscroll-contain px-[clamp(16px,5vw,72px)] pb-32">
      <div className="mx-auto max-w-[880px]">
        <div className="pt-[clamp(28px,7vh,80px)] pb-10">
          <div className="eyebrow">原理 · How it is made</div>
          <h2 className="mt-3 font-serif text-[clamp(38px,5vw,68px)] leading-[1.15] font-normal text-ink">一颗星<br />是怎么来的</h2>
          <p className="mt-5 max-w-[36em] font-serif text-[16px] leading-[2] text-soft">从导出的聊天记录，到星图上的一个光点、一个星座的名字，中间有九步。下面每一步都用你自己的数据演示，数字是打开这页时从数据库里现读的。</p>
        </div>
        {!d ? <div className="flex items-center gap-3 font-mono text-[12px] text-dim"><i className="size-1.5 animate-pulse rounded-full bg-amber" />{q.data?.error ? "读不出来：" + q.data.error : q.isError ? "读不出来：" + (q.error as Error).message : "正在读数据库，第一次大约十秒…"}</div> : <>
          <nav className="sticky top-0 z-10 -mx-3 mb-2 grid grid-cols-9 gap-1 bg-gradient-to-b from-night via-night/95 to-transparent px-3 pt-3 pb-5 max-md:flex max-md:overflow-x-auto" aria-label="步骤">
            {STEPS.map(([t, id], i) => <button key={id} onClick={() => root.current?.querySelector("#st-" + id)?.scrollIntoView({ behavior: reduced() ? "auto" : "smooth" })}
              className={cn("flex flex-col items-start gap-0.5 border-t-2 border-hair pt-2 text-left transition-colors max-md:min-w-16", on === id ? "border-amber text-ink" : "text-dim hover:text-soft")}>
              <i className="font-mono text-[10px] not-italic">{pad(i + 1)}</i><span className="font-serif text-[13px]">{t}</span></button>)}
          </nav>
          <Raw d={d} /><Clean d={d} /><Summary d={d} /><Vector d={d} /><Layout d={d} /><SearchDemo /><Sae d={d} />
          <Step i={8} id="memory" eyebrow="Memory · 二手笔记" title="星表：AI 写的二手笔记">
            <Txt>星表里的 <b>{d.memory.n}</b> 份主题记录（共 {num(d.memory.chars)} 字，最长的是「{d.memory.largest}」）不是这个程序算出来的，而是另一个 AI 读完你的对话后压缩写成的。它方便查，但会漏、会抄错，也可能过时。关键事实，以原对话和原始文件为准。</Txt>
          </Step>
          <Step i={9} id="privacy" eyebrow="Boundary · 边界" title="这些数据留在哪里">
            <Rules items={[["只在这台电脑上", <>网页服务只监听 <code>127.0.0.1</code>，请求的 Host 不是本机就直接拒绝。</>], ["只读", "页面以只读方式打开数据库，看不会改任何东西。"],
              ["代码和数据分开", "代码仓库里只有代码和汇总方法，没有任何原文、样例或报告。"], ["算力在你自己的服务器", "向量和特征在你的 GPU 服务器上算；按约定，个人原文不留在服务器硬盘上。"]]} />
          </Step>
        </>}
      </div>
    </div>
  )
}

const rawConfig = { own: { label: "自己写的", color: "var(--amber)" }, paste: { label: "粘贴进来的", color: "#8aa7d8" } } satisfies ChartConfig
function Raw({ d }: { d: any }) {
  const s = d.sources
  return <Step i={1} id="raw" eyebrow="Raw · 导出文件" title="一切从导出文件开始">
    <Txt>Google Takeout 里的 Gemini 活动记录、AI Studio 的对话导出，加上 claude.ai 的导出和 Claude Code 的会话记录（只把你自己打的字算作提问），被拆成三张表：<b>对话</b>、<b>轮次</b>（你发出的一条消息）和<b>回答</b>。整个过程只在本机，原始导出文件只读不改。</Txt>
    <Nums items={[[s.conversations, "段对话"], [s.turns, "轮你发的消息"], [s.answers, "条 AI 回答"], [s.attachments, "个附件"], [s.by_source.gemini || 0, "来自 Gemini"], [s.by_source.aistudio || 0, "来自 AI Studio"], [s.by_source.claude || 0, "来自 Claude"]]} />
    <Fig cap={<>每月的消息数 · {dot(s.first).slice(0, 7)} — {dot(s.last).slice(0, 7)}</>}>
      <ChartContainer config={rawConfig} className="aspect-auto h-44 w-full">
        <BarChart data={s.months} margin={{ left: 0, right: 0, top: 4, bottom: 0 }}>
          <CartesianGrid vertical={false} strokeDasharray="2 4" />
          <XAxis dataKey="m" tickLine={false} axisLine={false} tickMargin={8} interval="preserveStartEnd" minTickGap={40} className="font-mono" />
          <YAxis width={32} tickLine={false} axisLine={false} className="font-mono" />
          <ChartTooltip cursor={{ fill: "rgba(236,230,214,.05)" }} content={<ChartTooltipContent />} />
          <Bar dataKey="own" stackId="a" fill="var(--color-own)" fillOpacity={.85} isAnimationActive={false} />
          <Bar dataKey="paste" stackId="a" fill="var(--color-paste)" fillOpacity={.6} radius={[2, 2, 0, 0]} isAnimationActive={false} />
        </BarChart>
      </ChartContainer>
    </Fig>
  </Step>
}

function Clean({ d }: { d: any }) {
  const s = d.sources
  return <Step i={2} id="clean" eyebrow="Clean · 分清是谁在说" title="先分清哪些话是你说的">
    <Txt>你粘贴进来的文章、代码和报错，不代表你怎么说话。后面所有"像不像你"的统计都只看<b>你亲手打的字</b>，所以每一轮先按三条规则判断是不是粘贴：</Txt>
    <Rules items={[["长而且有排版", <>超过 <code>1,500</code> 字，同时带 Markdown 结构（标题、列表、表格、代码块）。</>],
      ["转载的痕迹", <>出现 <code>作者</code> <code>来源</code> <code>原文链接</code> <code>赞同</code> 这类只有复制网页才会带上的字样。</>],
      ["大段外文", <>超过 <code>800</code> 字，而且八成以上是英文字母。</>]]} />
    <Nums items={[[s.own, "轮是你自己写的"], [s.pasted, "轮被判为粘贴"], [s.own_length.median, "字 · 你一句话的中位长度"], [s.own_length.p90, "字 · 九成的话短于此"], [s.episodes, "次坐下来聊"]]} />
    <Txt>最后一格叫 <em>episode</em>：同一段对话里，两条消息隔了 30 分钟以上，就算你起身离开、后来又回来，切成两次。</Txt>
  </Step>
}

function Summary({ d }: { d: any }) {
  const e = d.example, k = d.summaries, max = k.kinds[0]?.[1] || 1
  return <Step i={3} id="summary" eyebrow="Summary · 一句话的旅程" title="跟着一句话走完全程">
    <Txt>下面几步都用同一句真实的话来演示。它是你 {dot(e?.ts)} 发的：</Txt>
    <blockquote className="reveal my-6 border-l-2 border-amber pl-5 font-serif text-[clamp(18px,1.7vw,22px)] leading-[1.7] text-ink">{e?.prompt}</blockquote>
    <Txt>先是整段对话被交给本地模型 {Object.entries(k.models).map(([m, n]) => `${m}（${num(n as number)}）`).join("、")}。它读完全文，写一个标题、一句摘要，再从 12 个主题里挑标签。这句话所在的对话得到的是：</Txt>
    <Fig cap='标签决定了星的颜色。一段对话可以有几个标签，星图用第一个不是"其他"的。'>
      <div className="font-serif text-[22px] leading-snug text-ink">{e?.title}</div>
      <p className="mt-2 mb-3 font-serif text-[15px] leading-relaxed text-soft">{e?.summary}</p>
      <div className="flex flex-wrap gap-2">{(e?.kinds || []).map((x: string) => <span key={x} className="flex items-center gap-1.5 rounded-full border border-hair2 px-3 py-0.5 font-serif text-[13px] text-soft"><i className="size-1.5 rounded-full" style={{ background: kc(x) }} />{x}</span>)}</div>
    </Fig>
    <Bars rows={k.kinds.map(([n, c]: [string, number]) => ({ key: n, label: kindName(n), v: c, max, c: kc(n), n: num(c) }))}
      cap={<>{num(k.n)} 段对话的主题分布。"其他"最多，是因为很多对话是一次性的小问题，模型不愿硬塞进某一类。</>} />
  </Step>
}

function Barcode({ v }: { v: number[] }) {
  const cv = useRef<HTMLCanvasElement>(null)
  const [hi, setHi] = useState<number | null>(null)
  const rows = 8, cols = Math.ceil(v.length / rows), mx = Math.max(...v.map(Math.abs))
  useEffect(() => {
    const c = cv.current!
    const draw = () => {
      const r = c.getBoundingClientRect(), dpr = devicePixelRatio || 1; c.width = r.width * dpr; c.height = r.height * dpr
      const g = c.getContext("2d")!, cw = c.width / cols, ch = c.height / rows
      g.fillStyle = "#05060a"; g.fillRect(0, 0, c.width, c.height)
      v.forEach((x, i) => { const a = Math.min(1, Math.abs(x) / mx * 2.2); g.fillStyle = x >= 0 ? `rgba(243,194,107,${a})` : `rgba(122,166,255,${a})`; g.fillRect((i % cols) * cw, Math.floor(i / cols) * ch, Math.ceil(cw), ch - 1) })
      if (hi != null) { g.strokeStyle = "#fff"; g.lineWidth = dpr; g.strokeRect((hi % cols) * cw, Math.floor(hi / cols) * ch, Math.max(cw, 2 * dpr), ch - 1) }
    }
    draw()
    const ro = new ResizeObserver(draw); ro.observe(c); return () => ro.disconnect()
  }, [v, hi, cols, mx])
  return <>
    <canvas ref={cv} className="h-28 w-full cursor-crosshair rounded-lg" aria-label={`${v.length} 维向量的条形码`}
      onPointerMove={(e) => { const r = e.currentTarget.getBoundingClientRect(), i = Math.floor((e.clientY - r.top) / r.height * rows) * cols + Math.floor((e.clientX - r.left) / r.width * cols); if (i >= 0 && i < v.length) setHi(i) }}
      onPointerLeave={() => setHi(null)} />
    <div className="mt-2 font-mono text-[11.5px] text-dim">{hi == null ? "把鼠标放上去，看某一维的值" : <>第 <b className="font-normal text-ink">{hi + 1}</b> 维 = <b className="font-normal text-amber">{v[hi] >= 0 ? "+" : ""}{v[hi].toFixed(4)}</b></>}</div>
  </>
}

function Vector({ d }: { d: any }) {
  const e = d.example
  if (!e) return null
  return <Step i={4} id="vector" eyebrow="Embedding · 意思的坐标" title="把意思变成 4,096 个数">
    <Txt>计算机比较不了"意思"，只能比较数。<b>Qwen3-Embedding-8B</b> 读一句话，输出一个有 {num(e.dim)} 个数的向量。训练让说相近事情的句子落在相近的方向上——不用同一个词也行。下面就是那句话的 {num(e.dim)} 个数，每一格一个，金色为正、蓝色为负：</Txt>
    <Fig cap={<>单独一维没有人能读懂的含义；意思藏在整体的方向里。长度 |v| = <b className="font-normal text-soft">{e.norm}</b></>}><Barcode v={e.vector} /></Fig>
    <Txt>一段对话的向量，是它所有轮次向量的平均。两段对话有多像，用<b>余弦相似度</b>量：只看两个向量夹角，不看长短。</Txt>
    <Formula>cos(<em>a</em>, <em>b</em>) = (<em>a</em> · <em>b</em>) / (|<em>a</em>| |<em>b</em>|) → 1 是同一个方向，0 是毫不相干</Formula>
    <Bars rows={(e.neighbours || []).map((n: any) => ({ key: n.title + n.sim, label: (n.farthest ? "最不像的 · " : "") + n.title, v: Math.max(.01, n.sim), max: 1, c: n.farthest ? "#8aa7d8" : "#f3c26b", n: n.sim.toFixed(3), muted: n.farthest }))}
      cap={<>和「{e.title}」最像的五段对话，以及全部 {num(d.layout.n)} 段里最不像的那段。</>} />
  </Step>
}

const varConfig = { v: { label: "这个方向", color: "var(--amber)" }, c: { label: "累计", color: "var(--ink)" } } satisfies ChartConfig
function Layout({ d }: { d: any }) {
  const L = d.layout
  let cum = 0
  const data = L.variance.map((x: number, i: number) => ({ i: i + 1, v: +(x * 100).toFixed(2), c: +((cum += x) * 100).toFixed(1) }))
  return <Step i={5} id="layout" eyebrow="Layout · 降维" title="把 4,096 维压到一张纸上">
    <Txt>人只能看两维。直接把 4,096 维投影到平面会挤成一团，所以分两步走。第一步，<b>主成分分析（PCA）</b>找出差异最大的方向，保留前 50 个。</Txt>
    <Fig cap={<>前 2 个方向只解释了 {data[1]?.c}% 的差异，前 50 个是 {data.at(-1)?.c}%。所以只用 PCA 画出来是一团；它只负责去掉噪声、提速。</>}>
      <ChartContainer config={varConfig} className="aspect-auto h-44 w-full">
        <ComposedChart data={data} margin={{ left: 0, right: 0, top: 4, bottom: 0 }}>
          <CartesianGrid vertical={false} strokeDasharray="2 4" />
          <XAxis dataKey="i" tickLine={false} axisLine={false} interval={9} className="font-mono" />
          <YAxis yAxisId="v" width={32} tickLine={false} axisLine={false} unit="%" className="font-mono" />
          <YAxis yAxisId="c" orientation="right" width={36} tickLine={false} axisLine={false} unit="%" className="font-mono" />
          <ChartTooltip cursor={{ fill: "rgba(236,230,214,.05)" }} content={<ChartTooltipContent labelFormatter={(_, p) => `第 ${p?.[0]?.payload?.i} 个方向`} />} />
          <Bar yAxisId="v" dataKey="v" radius={[2, 2, 0, 0]} isAnimationActive={false}>{data.map((_: unknown, i: number) => <Cell key={i} fill="var(--color-v)" fillOpacity={i < 2 ? .95 : .45} />)}</Bar>
          <Line yAxisId="c" dataKey="c" stroke="var(--color-c)" strokeOpacity={.6} strokeDasharray="3 3" dot={false} isAnimationActive={false} />
        </ComposedChart>
      </ChartContainer>
    </Fig>
    <Txt>第二步是 <b>t-SNE</b>，它只在乎<em>谁是谁的邻居</em>。在 50 维里，每颗星按距离给其他星分配"是我邻居"的概率，宽度由<b>困惑度</b>决定（{L.perplexity}，大约是每颗星认真考虑的邻居数）。在平面上，它用尾巴更长的 t 分布重新分配一遍，然后一点点挪动所有点，让两套概率尽量一致。前 {L.early} 步把引力放大 {L.exaggeration} 倍，先让团块成形，一共 {L.iterations} 步。</Txt>
    <TsneDemo n={L.n} />
  </Step>
}

type Pt = { id: string; title: string; kind: string; p: number[] }
function plot(cv: HTMLCanvasElement, pts: Pt[], xy: number[][], hi = -1) {
  const r = cv.getBoundingClientRect(), dpr = devicePixelRatio || 1; cv.width = r.width * dpr; cv.height = r.height * dpr
  const w = cv.width, h = cv.height, g = cv.getContext("2d")!
  const q = (a: number[], f: number) => a[Math.floor(f * (a.length - 1))], xs = xy.map((p) => p[0]).sort((a, b) => a - b), ys = xy.map((p) => p[1]).sort((a, b) => a - b)
  let x0 = q(xs, .02), x1 = q(xs, .98), y0 = q(ys, .02), y1 = q(ys, .98); const mx = (x1 - x0) * .08, my = (y1 - y0) * .08; x0 -= mx; x1 += mx; y0 -= my; y1 += my
  const s = Math.min((w - 24 * dpr) / (x1 - x0 || 1), (h - 24 * dpr) / (y1 - y0 || 1)), ox = (w - (x1 - x0) * s) / 2, oy = (h - (y1 - y0) * s) / 2
  const map = xy.map(([x, y]) => [(ox + (Math.max(x0, Math.min(x1, x)) - x0) * s) / dpr, (oy + (Math.max(y0, Math.min(y1, y)) - y0) * s) / dpr])
  g.clearRect(0, 0, w, h); g.globalCompositeOperation = "lighter"
  map.forEach(([px, py], i) => { const k = pts[i].kind; g.fillStyle = kc(k); g.globalAlpha = k === "其他" ? .4 : .9; g.beginPath(); g.arc(px * dpr, py * dpr, (i === hi ? 4.5 : 2.1) * dpr, 0, 6.283); g.fill() })
  g.globalCompositeOperation = "source-over"; g.globalAlpha = 1
  if (hi >= 0) { const [px, py] = map[hi]; g.strokeStyle = "#fff"; g.lineWidth = dpr; g.beginPath(); g.arc(px * dpr, py * dpr, 9 * dpr, 0, 6.283); g.stroke() }
  return map
}

/** Runs in the browser with @keckelt/tsne (MIT, Karpathy's tsnejs), one step at a time so the layout visibly forms. */
function TsneDemo({ n }: { n: number }) {
  const fig = useRef<HTMLDivElement>(null), pca = useRef<HTMLCanvasElement>(null), cv = useRef<HTMLCanvasElement>(null)
  const [seen, setSeen] = useState(false)
  const [perp, setPerp] = useState(30)
  const [run, setRun] = useState(0)
  const [it, setIt] = useState(0)
  const [hover, setHover] = useState<Pt | null>(null)
  const state = useRef<{ map: number[][]; xy: number[][]; done: boolean }>({ map: [], xy: [], done: false })
  const sample = useExplainSample(seen)
  const pts = sample.data?.points
  useEffect(() => {
    const io = new IntersectionObserver(([e]) => e.isIntersecting && setSeen(true), { threshold: .15 })
    if (fig.current) io.observe(fig.current); return () => io.disconnect()
  }, [])
  useEffect(() => {
    if (!pts?.length || !cv.current || !pca.current) return
    plot(pca.current, pts, pts.map((p) => [p.p[0], -p.p[1]]))
    const t = new TSNE({ dim: 2, perplexity: perp, epsilon: 10 })
    t.initDataRaw(pts.map((p) => p.p))
    let k = 0, raf = 0, stop = false
    const total = reduced() ? 0 : 1000
    if (!total) { for (; k < 600; k++) t.step() }
    const tick = () => {
      if (stop) return
      const tb = performance.now()
      while (k < total && performance.now() - tb < 14) { t.step(); k++ }
      const xy = t.getSolution() as number[][]
      state.current = { xy, map: plot(cv.current!, pts, xy), done: k >= total }
      setIt(k)
      if (k < total) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => { stop = true; cancelAnimationFrame(raf) }
  }, [pts, perp, run])
  return (
    <Fig cap={<>这是在你的浏览器里现算的：从 {num(n)} 段对话里均匀抽 360 段，用同样的方法跑。颜色是主题。调小困惑度，团块会碎；调大，会糊成一片。</>}>
      <div ref={fig} className="grid gap-4 md:grid-cols-2">
        <div><H6>PCA 前两维 · 直接投影</H6><canvas ref={pca} className="aspect-square w-full rounded-lg bg-night" /></div>
        <div><H6>t-SNE · {!pts ? "等待开始" : `第 ${it} 步${it < 100 ? " · 引力放大中" : state.current.done ? " · 完成" : ""}`}</H6>
          <canvas ref={cv} className="aspect-square w-full rounded-lg bg-night"
            onPointerMove={(e) => {
              const r = e.currentTarget.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top
              let best = -1, bd = 14; state.current.map.forEach(([px, py], i) => { const dd = Math.hypot(px - x, py - y); if (dd < bd) { bd = dd; best = i } })
              setHover(best >= 0 && pts ? pts[best] : null)
              if (state.current.done && pts) plot(e.currentTarget, pts, state.current.xy, best)
            }} onPointerLeave={() => setHover(null)} /></div>
      </div>
      <div className="mt-4 flex flex-wrap items-center gap-x-6 gap-y-3 text-[13px] text-soft">
        <Button variant="outline" size="sm" className="rounded-full border-hair2 bg-transparent" onClick={() => setRun((r) => r + 1)}><RotateCcw />重新开始</Button>
        <label className="flex items-center gap-3">困惑度<Slider className="w-36" min={5} max={50} value={[perp]} onValueCommitted={(v) => setPerp(Array.isArray(v) ? v[0] : v)} aria-label="困惑度" /><b className="w-6 font-mono font-normal text-amber">{perp}</b></label>
        <span className="truncate text-dim">{hover ? <><b className="font-normal text-ink">{hover.title || "（无标题）"}</b> · {hover.kind}</> : "在右图上悬停看标题"}</span>
      </div>
    </Fig>
  )
}

function SearchDemo() {
  const [input, setInput] = useState("怎么学德语")
  const [q, setQ] = useState("怎么学德语")
  const t = useExplainSearch(q)
  const grams = [...q].length >= 3 ? [...new Set([...q].map((_, i, a) => a.slice(i, i + 3).join("")).filter((g) => [...g].length === 3))] : []
  const routes = t.data ? Object.entries(t.data.routes as Record<string, { turns: number; conversations: number }>).filter(([, v]) => v.turns) : []
  const chip = "rise rounded-md border border-hair2 px-2 py-0.5 font-serif text-[14px]"
  return <Step i={6} id="search" eyebrow="Search · 检索" title="一次搜索里发生了什么">
    <Txt>中文不用空格分词，所以全文索引把每段文字切成<b>三字片段</b>（trigram）：一个词只要它的每个三字片段都在，就算出现。不到三个字的词，改成逐字比对。像「怎么学德语」这样的整句太具体时，会先去掉"怎么、如何、我的"这类提问用的字，拆出真正的话题词再找一遍。</Txt>
    <Fig cap="这是关键词那一半的逐步重演；同分时，命中轮次多的排前面。真正的搜索页还会给标题、摘要里出现这个词的对话加一点分，并把全是粘贴内容的结果往后放。">
      <form onSubmit={(e) => { e.preventDefault(); if (input.trim()) setQ(input.trim()) }} className="flex items-center gap-3 border-b border-hair2 py-2 focus-within:border-amber">
        <Crosshair className="size-4 text-dim" strokeWidth={1.2} /><input value={input} onChange={(e) => setInput(e.target.value)} type="search" aria-label="演示查询" className="flex-1 bg-transparent font-serif text-base text-ink outline-none" />
      </form>
      {t.isPending ? <div className="mt-4 font-mono text-[12px] text-dim">演示中…</div> : t.isError ? <p className="mt-4 text-dim">{(t.error as Error).message}</p> : <>
        <H6>① 三字片段</H6>
        <div className="flex flex-wrap gap-1.5">{grams.length ? grams.map((g, i) => <span key={g} className={cn(chip, "text-soft")} style={{ animationDelay: `${i * 60}ms` }}>{g}</span>) : <span className="text-dim">不到三个字：逐字比对</span>}</div>
        <H6>② 拆出的话题词</H6>
        <div className="flex flex-wrap gap-1.5">{t.data.terms.length ? t.data.terms.map((g: string, i: number) => <span key={g} className={cn(chip, "text-ink")} style={{ animationDelay: `${i * 60}ms` }}>{g}</span>) : <span className="text-dim">不用拆</span>}</div>
        <H6>③ 各路线命中</H6>
        <Table className="font-serif"><TableHeader><TableRow className="border-hair hover:bg-transparent"><TableHead className="text-dim">路线</TableHead><TableHead className="text-right text-dim">轮次</TableHead><TableHead className="text-right text-dim">对话</TableHead></TableRow></TableHeader>
          <TableBody>{Object.entries(t.data.routes as Record<string, { turns: number; conversations: number }>).map(([k, v]) => <TableRow key={k} className="border-hair">
            <TableCell className="text-soft">{ROUTE_NAME[k] || k}</TableCell><TableCell className={cn("text-right font-mono", !v.turns && "text-dim/50")}>{num(v.turns)}</TableCell><TableCell className={cn("text-right font-mono", !v.turns && "text-dim/50")}>{num(v.conversations)}</TableCell></TableRow>)}</TableBody></Table>
        <H6>④ 融合后的前几名</H6>
        <div className="overflow-x-auto"><Table className="font-serif"><TableHeader><TableRow className="border-hair hover:bg-transparent"><TableHead className="text-dim">对话</TableHead>
          {routes.map(([k]) => <TableHead key={k} className="text-right font-mono text-[11px] text-dim" title={ROUTE_NAME[k]}>{k.replace("orig_", "整词·").replace("exp_", "拆词·").replace("prompt", "你说的").replace("any", "任意")}</TableHead>)}<TableHead className="text-right text-dim">得分</TableHead></TableRow></TableHeader>
          <TableBody>{t.data.top.map((r: any) => <TableRow key={r.conv_id} className="border-hair">
            <TableCell className="max-w-72 whitespace-normal"><a href={`#/c/${encodeURIComponent(r.conv_id)}?q=${encodeURIComponent(q)}`} className="text-ink hover:text-amber">{r.title || r.conv_id}</a>
              <small className="block font-mono text-[10.5px] text-dim">{routes.filter(([k]) => r.ranks[k]).map(([k]) => `1/(60+${r.ranks[k]})`).join(" + ") || "—"}</small></TableCell>
            {routes.map(([k]) => <TableCell key={k} className={cn("text-right font-mono", !r.ranks[k] && "text-dim/50")}>{r.ranks[k] ? "#" + r.ranks[k] : "—"}</TableCell>)}
            <TableCell className="text-right font-mono text-amber">{r.score.toFixed(4)}</TableCell></TableRow>)}</TableBody></Table></div>
      </>}
    </Fig>
    <Txt>每条路线各自排出一个名次。<b>倒数排名融合（RRF）</b>不看各路线的原始分数，只看名次：在几条路线里都靠前的对话，加起来最高。k = 60 让第 1 名和第 5 名的差距不会太悬殊。</Txt>
    <Formula>score(对话) = Σ<sub>路线</sub> 1 / (<em>60</em> + 它在这条路线里的名次)</Formula>
    <Txt>GPU 服务器上的向量服务连着的时候，查询本身也会变成一个向量，按余弦相似度找最近的轮次，作为另外两条路线一起融合——这样不用同一个词也能找到。服务没连上时，页面会标出"仅关键词"。</Txt>
  </Step>
}

const histConfig = { c: { label: "特征数", color: "var(--amber)" } } satisfies ChartConfig
function Hist({ data, blue, cap }: { data: { b: string; c: number; blue: boolean }[]; blue?: boolean; cap: React.ReactNode }) {
  return <Fig cap={cap}>
    <ChartContainer config={histConfig} className="aspect-auto h-44 w-full">
      <BarChart data={data} margin={{ left: 0, right: 0, top: 20, bottom: 0 }}>
        <XAxis dataKey="b" tickLine={false} axisLine={false} tickMargin={8} interval={0} className="font-mono" />
        <ChartTooltip cursor={{ fill: "rgba(236,230,214,.05)" }} content={<ChartTooltipContent hideIndicator={!blue} />} />
        <Bar dataKey="c" radius={[3, 3, 0, 0]} isAnimationActive={false}>
          {data.map((x, i) => <Cell key={i} fill={x.blue ? "#8aa7d8" : "var(--color-c)"} fillOpacity={.85} />)}
          <LabelList dataKey="c" position="top" className="fill-ink font-mono" fontSize={11} formatter={(v: unknown) => num(Number(v))} />
        </Bar>
      </BarChart>
    </ChartContainer>
  </Fig>
}

function Sae({ d }: { d: any }) {
  const a = d.sae, w = a.walk, F = a.features
  let dots: React.ReactNode = null
  if (w?.detection) {
    const t: string = w.detection.truth_bits, p: string = w.detection.prediction_bits
    const tp = [...t].filter((b, i) => b === "1" && p[i] === "1").length, P = [...t].filter((b) => b === "1").length, tn = [...t].filter((b, i) => b === "0" && p[i] === "0").length, N = t.length - P
    const row = (bits: string, label: string, wrong?: boolean) => <div className="flex items-center gap-1.5"><span className="w-16 shrink-0 text-[12px] text-dim">{label}</span>
      {[...bits].map((b, i) => <i key={i} className={cn("size-3 rounded-full border border-hair2", b === "1" && "border-amber bg-amber", wrong && b !== t[i] && "ring-2 ring-[#ff8a6a] ring-offset-1 ring-offset-night")} />)}</div>
    dots = <>{row(t, "真的亮了")}<div className="h-2" />{row(p, "模型猜", true)}
      <Formula>平衡准确率 = ( 亮的猜中 <em>{tp}/{P}</em> + 不亮的猜中 <em>{tn}/{N}</em> ) / 2 = <em>{((tp / P + tn / N) / 2).toFixed(2)}</em></Formula></>
  }
  const zData = a.z_hist.map((c: number, i: number) => ({ c, blue: i < 2, b: i === 0 ? "< −3" : i === a.z_hist.length - 1 ? "> 40" : `${a.z_edges[i]}…${a.z_edges[i + 1]}` }))
  const sData = a.score_hist.map((c: number, i: number) => ({ c, blue: a.score_edges[i] < .65, b: `${a.score_edges[i]}+` }))
  return <Step i={7} id="sae" eyebrow="Features · 稀疏自编码器" title="模型读你的话时，内部亮起了什么">
    <Txt>向量告诉我们两句话像不像，但说不出<em>为什么</em>像。为了看见模型内部，我们让一个语言模型 <b>{a.reader}</b> 逐字读你写的每一轮，在第 <b>{a.layer}</b> 层（在 {a.layers_tried.join("、")} 层之间比较后选出）取出它的内部状态。</Txt>
    <div className="reveal my-6 flex flex-wrap items-center gap-2 text-[13px] text-dim [&_em]:text-amber [&_em]:not-italic [&>span]:rounded-full [&>span]:border [&>span]:border-hair2 [&>span]:px-3 [&>span]:py-1 [&>span]:text-soft">
      <span>你的一句话</span>→<span>{(a.reader || "").split("/").pop()} · 第 {a.layer} 层</span>→<span>SAE：<em>{num(a.width)}</em> 个特征里只留最强的 <em>{a.topk}</em> 个</span>→<span>整句取每个特征的最大值</span>→<span>和 <em>{num(a.baseline.n)}</em> 句别人的话比</span>→<span>起名 · 检验</span></div>
    <Txt>模型内部的一个状态里，很多概念是叠在一起的。<b>稀疏自编码器（SAE）</b>把它展开成 {num(a.width)} 个方向，并强制每次只有 {a.topk} 个亮起；这样每个方向更有可能对应一个人能叫出名字的东西。这里用的是现成训练好的 <b>{a.sae_repo}</b>。</Txt>
    <Nums items={[[a.units, "句你的话被读过"], [a.activations, '条"某特征在某句亮了"'], [F.n, "个特征至少亮过一次"], [F.enriched, "个在你这里明显更多（z>3）"], [F.labelled, "个起了名字"]]} />
    <Txt><b>"有你的特色"怎么算。</b>光看你说得多不够，有些特征谁说话都亮。所以同一套流程也跑了 <b>{num(a.baseline.n)}</b> 句别人的话（{a.baseline.source} 里中文用户的第一句提问），比较每个特征在两边亮起的句子比例，用两比例 z 检验衡量差异是不是偶然：</Txt>
    {w && <Formula>z = (<em>p₁</em> − <em>p₂</em>) / √( p(1−p)(1/n₁ + 1/n₂) )<br />
      以「{w.label}」为例：p₁ = {pct(w.freq_self, 2)}（你 {num(w.n_self)} 句），p₂ = {pct(w.freq_base, 2)}（别人 {num(w.n_base)} 句），合并 p = {pct(w.pooled, 2)}<br />
      z = ({w.freq_self.toFixed(4)} − {w.freq_base.toFixed(4)}) / {w.se.toFixed(5)} ≈ <em>{w.z_check.toFixed(1)}</em>（库里存的 {w.enrich_z.toFixed(1)}，差在平滑项）</Formula>}
    <Hist data={zData} cap="起了名字的特征，按 z 分组。蓝色的是你这里反而更少的。起名优先挑 z 高的，所以中间段最多。" />
    <Txt><b>名字从哪来。</b>本地模型看到三组片段：这个特征亮得最强的 10 段（亮的那个字用 «» 标出，前后各 40 字）、随机 10 段亮的、10 段不亮的，然后写一个不超过 12 个字的名字和一句说明。</Txt>
    <Txt><b>名字靠不靠谱。</b>另外留出它从没见过的 10 段亮的、10 段不亮的，打乱。每次只给模型<em>名字和一段话</em>，问它"这个特征在这段里亮的概率"，超过 0.15 算猜亮。{w && `「${w.label}」的检验结果：`}</Txt>
    {w && <Fig cap='带红圈的是猜错的。全猜"亮"或全猜"不亮"都只能得 0.5，所以 0.5 是瞎猜的水平。'>{dots}</Fig>}
    <Hist data={sData} cap={`${num(Object.values(a.methods as Record<string, number>).reduce((x, y) => x + y, 0))} 个名字的检测分数（逐段测 ${num(a.methods["逐段"] || 0)} 个，其余是早期的整批测法）。低于 0.65 的在星座页里标为「难以命名」：特征可能是真的，只是一个短名字说不清。`} />
    {w && <><Txt>「{w.label}」亮得最强的几句：</Txt>
      <Fig cap={<>左边是激活强度。<a href={`#/features?f=${w.feature}`} className="text-amber hover:underline">在星座页打开这个特征 →</a></>}>
        {w.samples.map((s: any, i: number) => <div key={i} className="grid grid-cols-[56px_1fr] gap-4 border-b border-hair py-2.5 font-serif text-[14.5px] leading-[1.7] text-soft last:border-0"><span className="font-mono text-[11px] text-amber">{s.act.toFixed(1)}</span><span>{s.text}</span></div>)}
      </Fig></>}
  </Step>
}
