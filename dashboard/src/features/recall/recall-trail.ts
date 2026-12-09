export interface RecallTrailStep {
  id: string
  hop: number
  activation: number
  content?: string
  type?: string
}

const STORAGE_KEY = "nm.recall.trail"

export function saveRecallTrail(steps: RecallTrailStep[]): void {
  sessionStorage.setItem(STORAGE_KEY, JSON.stringify(steps))
}

export function loadRecallTrail(): RecallTrailStep[] | null {
  const raw = sessionStorage.getItem(STORAGE_KEY)
  if (!raw) return null
  try {
    const parsed = JSON.parse(raw) as unknown
    if (!Array.isArray(parsed)) return null
    return parsed.filter(
      (step): step is RecallTrailStep =>
        typeof step === "object" &&
        step !== null &&
        typeof (step as RecallTrailStep).id === "string" &&
        typeof (step as RecallTrailStep).hop === "number",
    )
  } catch {
    return null
  }
}
