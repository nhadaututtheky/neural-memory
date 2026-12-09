import { describe, expect, it } from "vitest"
import {
  colorForMode,
  createdBounds,
  hasTrustChoice,
  legendEntries,
  neuronTier,
  neuronTrust,
  visibleAt,
} from "./graph-appearance"

const typed = {
  type: "concept",
  metadata: { tier: "hot", trust: 0.82 },
  lifecycle_state: "active",
  created_at: "2026-11-01T00:00:00Z",
}

describe("graph appearance", () => {
  it("prefers metadata tier over the lifecycle column", () => {
    expect(neuronTier(typed)).toBe("hot")
    expect(neuronTier({ type: "concept", lifecycle_state: "compressed" })).toBe("compressed")
    expect(neuronTrust(typed)).toBe(0.82)
    expect(neuronTrust({ type: "concept", metadata: { trust_score: "0.2" } })).toBe(0.2)
  })

  it("colors by the selected mode", () => {
    expect(colorForMode(typed, "type")).toBe("#6366f1")
    expect(colorForMode(typed, "tier")).toBe("#ef4444")
    expect(colorForMode(typed, "trust")).toBe("#059669")
    expect(colorForMode({ type: "concept", metadata: { trust: 0.1 } }, "trust")).toBe("#ef4444")
  })

  it("hides neurons newer than the cutoff and keeps undated ones", () => {
    const neurons = [
      typed,
      { type: "entity", created_at: "2026-12-01T00:00:00Z" },
      { type: "action" },
    ]
    expect(createdBounds(neurons)).toEqual({
      min: Date.parse("2026-11-01T00:00:00Z"),
      max: Date.parse("2026-12-01T00:00:00Z"),
    })
    const cutoff = Date.parse("2026-11-15T00:00:00Z")
    expect(visibleAt(typed.created_at, cutoff)).toBe(true)
    expect(visibleAt("2026-12-01T00:00:00Z", cutoff)).toBe(false)
    expect(visibleAt(undefined, cutoff)).toBe(true)
    expect(visibleAt("2026-12-01T00:00:00Z", null)).toBe(true)
  })

  it("a wrong verdict paints as low trust without erasing a missing score", () => {
    expect(neuronTrust({ type: "concept", metadata: { recall_verdict: "wrong" } })).toBe(0.1)
    expect(neuronTrust({ type: "concept", metadata: { recall_verdict: "right", trust: 0.4 } })).toBe(0.4)
  })

  it("offers trust only when a score exists, and lists the bands in use", () => {
    expect(hasTrustChoice([typed])).toBe(true)
    expect(hasTrustChoice([{ type: "concept", lifecycle_state: "active" }])).toBe(false)
    expect(legendEntries([typed, { type: "entity", metadata: { trust: 0.1 } }], "trust")).toEqual([
      { key: "high", color: "#059669" },
      { key: "low", color: "#ef4444" },
    ])
  })
})
