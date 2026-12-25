// The Python environment RAVEN will run in, checked before a run: a chip next to Run, green when the
// environment matches this RAVEN's dependencies.xml, amber when libraries are out of date, red when
// some are missing or no environment can be set up. Click it for the list and the fix.
// The check is RAVEN's own (establish_conda_env.sh + library_handler.checkLibraries), run by the server.
import { useEffect, useState } from 'react'
import { AnimatePresence, motion } from 'motion/react'
import { CircleCheck, CircleAlert, Copy, Loader, RefreshCw, TriangleAlert } from 'lucide-react'
import { create } from 'zustand'
import { api, type EnvCheck } from '../lib/api'

export const useEnv = create<{ env: EnvCheck | null; checking: boolean; refresh: (force?: boolean) => Promise<void> }>((set) => ({
  env: null,
  checking: false,
  refresh: async (force = false) => {
    set({ checking: true })
    try { set({ env: await api.env(force) }) } catch { /* server down: leave the last answer */ } finally { set({ checking: false }) }
  },
}))

const LOOK = {
  ok: { icon: CircleCheck, cls: 'text-ok', chip: 'border-line', label: (e: EnvCheck) => e.env || 'Python env' },
  outdated: { icon: TriangleAlert, cls: 'text-warn', chip: 'border-[color-mix(in_srgb,var(--warn)_45%,transparent)] bg-warn-soft', label: (e: EnvCheck) => `${e.wrong.length} librar${e.wrong.length === 1 ? 'y' : 'ies'} out of date` },
  missing: { icon: CircleAlert, cls: 'text-bad', chip: 'border-[color-mix(in_srgb,var(--bad)_45%,transparent)] bg-bad-soft', label: (e: EnvCheck) => `${e.missing.length} librar${e.missing.length === 1 ? 'y' : 'ies'} missing` },
  error: { icon: CircleAlert, cls: 'text-bad', chip: 'border-[color-mix(in_srgb,var(--bad)_45%,transparent)] bg-bad-soft', label: () => 'No Python env for RAVEN' },
} as const

export default function EnvStatus() {
  const { env, checking, refresh } = useEnv()
  const [open, setOpen] = useState(false)
  const [copied, setCopied] = useState(false)
  useEffect(() => { void refresh() }, [refresh])
  if (!env) {
    return <span className="chip h-7 px-2.5 border border-line text-ink-2 gap-1.5"><Loader size={12} className="animate-spin" aria-hidden />Checking Python env</span>
  }
  const look = LOOK[env.state]
  const Icon = look.icon
  const copy = () => { navigator.clipboard?.writeText(env.fixCommand ?? env.fix).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500) }).catch(() => {}) }
  return (
    <div className="relative">
      <button className={`inline-flex items-center gap-1.5 h-8 px-2.5 rounded-s border text-xs font-medium cursor-pointer whitespace-nowrap ${look.chip}`}
        onClick={() => setOpen(!open)} aria-expanded={open} aria-haspopup="dialog" data-env={env.state}
        title={env.state === 'ok' ? `RAVEN runs in ${env.env} (Python ${env.pythonVersion}); libraries match this RAVEN` : 'The Python environment RAVEN will run in does not match this RAVEN'}>
        {checking ? <Loader size={13} className="animate-spin" aria-hidden /> : <Icon size={13} className={look.cls} aria-hidden />}
        <span className={env.state === 'ok' ? 'text-ink-2' : look.cls}>{look.label(env)}</span>
      </button>
      <AnimatePresence>
        {open && (
          <>
            <div className="fixed inset-0 z-40" onClick={() => setOpen(false)} />
            <motion.div role="dialog" aria-label="Python environment for RAVEN" className="absolute right-0 top-10 z-50 w-[420px] rounded-l border border-line bg-panel shadow-lift overflow-hidden"
              initial={{ opacity: 0, y: -4, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, transition: { duration: 0.1 } }}>
              <div className="px-4 pt-3.5 pb-3 border-b border-line">
                <div className="flex items-center gap-2">
                  <Icon size={16} className={look.cls} aria-hidden />
                  <h3 className="text-sm font-semibold text-ink">
                    {env.state === 'ok' ? 'Ready to run' : env.state === 'outdated' ? 'Libraries are out of date' : env.state === 'missing' ? 'Libraries are missing' : 'No Python environment for RAVEN'}
                  </h3>
                  <button className="icon-btn ml-auto w-7 h-7" onClick={() => void refresh(true)} aria-label="Check again" title="Check again"><RefreshCw size={14} className={checking ? 'animate-spin' : ''} /></button>
                </div>
                <p className="mt-1 text-xs text-ink-2">
                  {env.error && env.state === 'error'
                    ? env.error
                    : <>RAVEN runs in <span className="font-code text-ink">{env.env || '(no conda env)'}</span>{env.pythonVersion ? <>, Python {env.pythonVersion}</> : null}. RAVEN's launcher activates it on every run; this compares it with this RAVEN's <span className="font-code">dependencies.xml</span>.</>}
                </p>
              </div>
              {(env.missing.length > 0 || env.wrong.length > 0) && (
                <div className="max-h-56 overflow-auto px-4 py-2.5">
                  <table className="w-full text-xs">
                    <thead><tr className="text-ink-3 text-left"><th className="font-medium pb-1">Library</th><th className="font-medium pb-1">Has</th><th className="font-medium pb-1">Needs</th></tr></thead>
                    <tbody className="font-code">
                      {env.missing.map(m => <tr key={m.lib}><td className="py-0.5 text-ink">{m.lib}</td><td className="text-bad">missing</td><td className="text-ink">{m.need}</td></tr>)}
                      {env.wrong.map(w => <tr key={w.lib}><td className="py-0.5 text-ink">{w.lib}</td><td className="text-warn">{w.found}</td><td className="text-ink">{w.need}</td></tr>)}
                    </tbody>
                  </table>
                </div>
              )}
              {env.state !== 'ok' && (
                <div className="px-4 py-3 border-t border-line bg-panel-2 space-y-2">
                  <p className="text-xs text-ink-2">To fix it, update the environment from a terminal in the RAVEN folder (this changes <span className="font-code">{env.env || 'the env'}</span> for every RAVEN checkout that uses it):</p>
                  <div className="flex items-center gap-2">
                    <code className="flex-1 rounded-s bg-sunk px-2 py-1.5 text-[12px] text-ink overflow-x-auto whitespace-nowrap">{env.fix}</code>
                    <button className="btn-line h-7 px-2" onClick={copy}><Copy size={12} aria-hidden />{copied ? 'Copied' : 'Copy'}</button>
                  </div>
                  {env.state === 'outdated' && <p className="text-xs text-ink-3">Or run anyway: when RAVEN stops at this check, the Run view offers “Run anyway (skip version check)”. Results come from libraries RAVEN has not been qualified with.</p>}
                </div>
              )}
              <div className="px-4 py-2 border-t border-line text-[11px] text-ink-3 truncate" title={env.python}>Checked in {env.seconds}s · <span className="font-code">{env.python}</span></div>
            </motion.div>
          </>
        )}
      </AnimatePresence>
    </div>
  )
}
