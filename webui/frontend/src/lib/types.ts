// Shapes served by the backend schema service (webui/backend/schema.py).

export interface TypeInfo {
  type: string | null
  xmlType: string | null
  enum: string[] | null
}

export interface AttributeSpec extends TypeInfo {
  name: string
  required: boolean
  default: string | null
  description: string
}

export interface NodeSpec {
  name: string
  description: string
  summary?: string
  contentType: TypeInfo
  strict: boolean
  ordered: boolean
  attributes: AttributeSpec[]
  children: NodeSpec[]
  minOccurs?: number
  maxOccurs?: number | null
  truncated?: boolean
}

export interface BlockSummary {
  description: string
  entities: string[]
  subTyped: Record<string, string[]>
  summaries: Record<string, string>
  subSummaries: Record<string, Record<string, string>>
  settings?: boolean    // a deck section (RunInfo, TestInfo, VariableGroups), not a list of entity types
  subGroups?: Record<string, Record<string, string[]>>   // entity type -> subType -> folders (backend/palette.py)
  folderOrder?: string[]
  manualOrder?: boolean // keep the entity order the backend sends (the manual's), not popularity
}

export interface ValidationError {
  path: string
  message: string
  line?: number
  column?: number
}

export interface ValidationResult {
  ok: boolean
  entities: number
  errors: ValidationError[]
  externalSkipped?: number
  legacy?: number
}

// The deck model shared by every mode: a plain XML-like tree.
export interface DeckNode {
  id: string
  tag: string
  attrs: Record<string, string>
  text: string
  children: DeckNode[]
}
