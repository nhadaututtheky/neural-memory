import { colorForNeuronType, colorForTier, NEURON_DEFAULT_COLOR } from "@/lib/neuron-colors"

export type ColorMode = "type" | "tier" | "trust"

export interface ColorableNeuron {
  type: string
  metadata?: Record<string, unknown> | null
  lifecycle_state?: string | null
  created_at?: string | null
}

const TRUST_COLORS = {
  low: "#ef4444",
  mid: "#f59e0b",
  high: "#059669",
  unscored: NEURON_DEFAULT_COLOR,
} as const

/** Memory tier wins. The lifecycle column is the fallback the row always has. */
export function neuronTier(neuron: ColorableNeuron): string | null {
  const fromMeta = neuron.metadata?.tier
  if (typeof fromMeta === "string" && fromMeta.trim()) return fromMeta.trim().toLowerCase()
  const life = neuron.lifecycle_state
  if (typeof life === "string" && life.trim()) return life.trim().toLowerCase()
  return null
}

function numericTrust(meta: Record<string, unknown>): number | null {
  for (const key of ["trust", "trust_score"] as const) {
    const value = meta[key]
    if (typeof value === "number" && Number.isFinite(value)) return value
    if (typeof value === "string" && value.trim() !== "" && Number.isFinite(Number(value))) {
      return Number(value)
    }
  }
  return null
}

export function neuronTrust(neuron: ColorableNeuron): number | null {
  const meta = neuron.metadata ?? {}
  const verdict = meta.recall_verdict
  if (verdict === "wrong") return 0.1
  const score = numericTrust(meta)
  if (verdict === "right") return score ?? 0.9
  return score
}

export function trustBand(value: number | null): keyof typeof TRUST_COLORS {
  if (value === null) return "unscored"
  if (value < 0.4) return "low"
  if (value < 0.7) return "mid"
  return "high"
}

export function colorForMode(neuron: ColorableNeuron, mode: ColorMode): string {
  if (mode === "tier") return colorForTier(neuronTier(neuron) ?? "")
  if (mode === "trust") return TRUST_COLORS[trustBand(neuronTrust(neuron))]
  return colorForNeuronType(neuron.type)
}

export function hasTierChoice(neurons: readonly ColorableNeuron[]): boolean {
  return neurons.some((neuron) => neuronTier(neuron) !== null)
}

export function hasTrustChoice(neurons: readonly ColorableNeuron[]): boolean {
  return neurons.some((neuron) => neuronTrust(neuron) !== null)
}

export function createdMs(value: string | null | undefined): number | null {
  if (!value) return null
  const ms = Date.parse(value)
  return Number.isNaN(ms) ? null : ms
}

export function createdBounds(
  neurons: readonly ColorableNeuron[],
): { min: number; max: number } | null {
  let min = Number.POSITIVE_INFINITY
  let max = Number.NEGATIVE_INFINITY
  for (const neuron of neurons) {
    const ms = createdMs(neuron.created_at)
    if (ms === null) continue
    if (ms < min) min = ms
    if (ms > max) max = ms
  }
  if (!Number.isFinite(min) || !Number.isFinite(max) || min === max) return null
  return { min, max }
}

/** Null cutoff shows every neuron. A missing timestamp stays visible. */
export function visibleAt(createdAt: string | null | undefined, asOfMs: number | null): boolean {
  if (asOfMs === null) return true
  const ms = createdMs(createdAt)
  if (ms === null) return true
  return ms <= asOfMs
}

export function legendEntries(
  neurons: readonly ColorableNeuron[],
  mode: ColorMode,
): { key: string; color: string }[] {
  const seen = new Map<string, string>()
  for (const neuron of neurons) {
    if (mode === "type") {
      const key = neuron.type || "other"
      if (!seen.has(key)) seen.set(key, colorForNeuronType(key))
    } else if (mode === "tier") {
      const key = neuronTier(neuron)
      if (key && !seen.has(key)) seen.set(key, colorForTier(key))
    } else {
      const key = trustBand(neuronTrust(neuron))
      if (!seen.has(key)) seen.set(key, TRUST_COLORS[key])
    }
  }
  return [...seen.entries()].map(([key, color]) => ({ key, color }))
}

export function readColorMode(value: string | null): ColorMode {
  return value === "tier" || value === "trust" ? value : "type"
}
