import { describe, expect, it } from "vitest"
import { communityCaptions } from "./community-captions"

describe("community captions", () => {
  it("names a cluster by its most common topic and the busiest neuron", () => {
    const neurons = [
      { id: "a", content: "alpha long content that should not win", metadata: { topic: "auth" } },
      { id: "b", content: "beta", metadata: { topic: "auth" } },
      { id: "c", content: "gamma", metadata: { topic: "billing" } },
      { id: "d", content: "other cluster", metadata: { topic: "deploy" } },
    ]
    const links = [
      { source: "a", target: "b", weight: 1 },
      { source: "b", target: "c", weight: 1 },
      { source: "a", target: "c", weight: 1 },
    ]
    const captions = communityCaptions(neurons, links)
    expect(captions).toHaveLength(1)
    expect(captions[0]?.label).toBe("auth")
    expect(captions[0]?.hubId).toBe("a")
    expect(captions[0]?.count).toBe(3)
    expect(captions[0]?.memberIds).not.toContain("d")
  })
})
