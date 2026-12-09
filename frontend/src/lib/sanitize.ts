/* Archived answers are HTML from another site. Following the modern-web-guidance "sanitize-untrusted-html" guide:
   use the native Sanitizer (Element.setHTML) where it exists, and load DOMPurify only when it does not. */

const ELEMENTS = ["p", "br", "strong", "b", "em", "i", "u", "s", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6",
  "table", "thead", "tbody", "tr", "th", "td", "blockquote", "code", "pre", "hr", "sup", "sub", "a", "span", "div", "mark"]
const ATTRIBUTES = ["href"]

let purify: Promise<typeof import("dompurify").default> | undefined
const loadPurify = () => (purify ??= import("dompurify").then((m) => m.default))

type SetHTML = (html: string, opts: { sanitizer: { elements: string[]; attributes: string[] } }) => void

export async function setSafeHTML(el: HTMLElement, html: string) {
  if ("setHTML" in Element.prototype) {
    (el as unknown as { setHTML: SetHTML }).setHTML(html, { sanitizer: { elements: ELEMENTS, attributes: ATTRIBUTES } })
  } else {
    const DOMPurify = await loadPurify()
    el.innerHTML = DOMPurify.sanitize(html, {
      ALLOWED_TAGS: [...ELEMENTS, "#text"], ALLOWED_ATTR: ATTRIBUTES,
      ALLOW_ARIA_ATTR: false, ALLOW_DATA_ATTR: false, KEEP_CONTENT: false,
    })
  }
  for (const a of el.querySelectorAll("a")) {
    if (!/^https?:\/\//.test(a.getAttribute("href") || "")) a.removeAttribute("href")
    else { a.target = "_blank"; a.rel = "noopener noreferrer" }
  }
}

/** Wrap matches of `re` in <mark>, touching text nodes only. */
export function markText(root: HTMLElement, re: RegExp | null) {
  if (!re) return
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
  const nodes: Text[] = []
  while (walker.nextNode()) nodes.push(walker.currentNode as Text)
  for (const n of nodes) {
    re.lastIndex = 0
    if (!re.test(n.data)) continue
    const frag = document.createDocumentFragment()
    let last = 0
    n.data.replace(re, (m, at: number) => {
      frag.append(n.data.slice(last, at))
      const k = document.createElement("mark"); k.textContent = m; frag.append(k)
      last = at + m.length
      return m
    })
    frag.append(n.data.slice(last))
    n.replaceWith(frag)
  }
}
