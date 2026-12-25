// The deck seen as a graph, recomputed only when the deck or the loaded specs change.
import { useMemo } from 'react'
import { useDeck } from './store'
import { useSpecs, specKey } from './specs'
import { entitiesOf, findById, refsOf, type Entity, type Ref } from './graph'
import { entityIssues, validatorIssues, type Issue } from './issues'
import type { DeckNode } from './types'

export interface Graph {
  entities: Entity[]
  refs: Ref[]
  byId: Map<string, Entity>
  nodes: Map<string, DeckNode>
  issues: Issue[]
  issuesOf: (id: string) => Issue[]
}

export function useGraph(): Graph {
  const deck = useDeck(s => s.deck)
  const validation = useDeck(s => s.validation)
  const specs = useSpecs(s => s.specs)
  const load = useSpecs(s => s.load)
  return useMemo(() => {
    const entities = entitiesOf(deck)
    const refs = refsOf(deck, entities)
    const byId = new Map(entities.map(e => [e.id, e]))
    const nodes = new Map<string, DeckNode>()
    const issues: Issue[] = []
    for (const e of entities) {
      const node = findById(deck, e.id)!
      nodes.set(e.id, node)
      const key = specKey(e.block, e.type, e.subType)
      if (!(key in specs)) queueMicrotask(() => load(e.block, e.type, e.subType))
      issues.push(...entityIssues(e, node, specs[key] ?? undefined, refs, entities))
    }
    issues.push(...validatorIssues(validation, entities))
    const per = new Map<string, Issue[]>()
    for (const i of issues) if (i.entityId) per.set(i.entityId, [...(per.get(i.entityId) ?? []), i])
    return { entities, refs, byId, nodes, issues, issuesOf: (id: string) => per.get(id) ?? [] }
  }, [deck, validation, specs, load])
}
