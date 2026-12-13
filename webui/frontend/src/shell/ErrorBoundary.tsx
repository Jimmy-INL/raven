// A bug in one view shows a recoverable message (the deck is safe in the store) instead of a blank page.
import { Component, type ReactNode } from 'react'
import { useDeck } from '../lib/store'

export default class ErrorBoundary extends Component<{ children: ReactNode; label: string }, { error: Error | null }> {
  state = { error: null as Error | null }
  static getDerivedStateFromError(error: Error) { return { error } }
  render() {
    if (!this.state.error) return this.props.children
    return (
      <div className="h-full grid place-items-center p-6">
        <div className="max-w-md rounded-l border border-line bg-panel p-5 shadow-2">
          <p className="text-md font-semibold text-ink">The {this.props.label} hit a bug</p>
          <p className="mt-1 text-sm text-ink-2">Your deck is unchanged. Undo the last action or reload the view.</p>
          <pre className="mt-3 rounded-m bg-sunk p-2 text-2xs font-code text-bad whitespace-pre-wrap">{this.state.error.message}</pre>
          <div className="mt-4 flex gap-2">
            <button className="btn-line" onClick={() => { useDeck.getState().undo(); this.setState({ error: null }) }}>Undo</button>
            <button className="btn-primary" onClick={() => this.setState({ error: null })}>Reload view</button>
          </div>
        </div>
      </div>
    )
  }
}
