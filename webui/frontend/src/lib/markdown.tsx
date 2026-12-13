// Minimal renderer for the Markdown the schema service produces from RAVEN's LaTeX docs:
// paragraphs, bullets, `code`, *em*, **strong**, links, and $math$ (shown as code).
import { Fragment, type ReactNode } from 'react'

const INLINE = /(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\$\$?[^$]+\$\$?|\[[^\]]+\]\([^)]+\)|https?:\/\/[^\s)]+)/g

function inline(text: string): ReactNode[] {
  return text.split(INLINE).map((part, i) => {
    if (!part) return null
    if (part.startsWith('**')) return <strong key={i}>{part.slice(2, -2)}</strong>
    if (part.startsWith('`')) return <code key={i}>{part.slice(1, -1)}</code>
    if (part.startsWith('$')) return <code key={i}>{part.replace(/^\$\$?|\$\$?$/g, '').trim()}</code>
    if (part.startsWith('*')) return <em key={i}>{part.slice(1, -1)}</em>
    const link = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(part)
    if (link) return <a key={i} className="text-cher underline underline-offset-2" href={link[2]} target="_blank" rel="noreferrer">{link[1]}</a>
    if (/^https?:/.test(part)) return <a key={i} className="text-cher underline underline-offset-2 break-all" href={part} target="_blank" rel="noreferrer">link</a>
    return <Fragment key={i}>{part}</Fragment>
  })
}

export function Markdown({ text, className = '' }: { text: string; className?: string }) {
  const blocks: ReactNode[] = []
  let bullets: string[] = []
  const flush = () => {
    if (bullets.length) blocks.push(<ul key={blocks.length}>{bullets.map((b, i) => <li key={i}>{inline(b)}</li>)}</ul>)
    bullets = []
  }
  for (const line of text.split('\n')) {
    if (line.startsWith('- ')) { bullets.push(line.slice(2)); continue }
    flush()
    blocks.push(<p key={blocks.length}>{inline(line)}</p>)
  }
  flush()
  return <div className={`doc ${className}`}>{blocks}</div>
}
