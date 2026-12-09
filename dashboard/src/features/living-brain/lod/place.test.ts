import { describe, expect, it } from "vitest"
import { placeByTopic } from "./place"

describe("placeByTopic", () => {
  it("keeps a topic closer together than two topics", () => {
    const ids = ["a1", "a2", "a3", "b1", "b2", "b3"]
    const topics = ["auth", "auth", "auth", "billing", "billing", "billing"]
    const pos = placeByTopic(ids, topics)
    const dist = (i: number, j: number) => {
      const dx = pos[i * 3] - pos[j * 3]
      const dy = pos[i * 3 + 1] - pos[j * 3 + 1]
      const dz = pos[i * 3 + 2] - pos[j * 3 + 2]
      return Math.hypot(dx, dy, dz)
    }
    const same = (dist(0, 1) + dist(1, 2) + dist(0, 2)) / 3
    const other = (dist(0, 3) + dist(1, 4) + dist(2, 5)) / 3
    expect(same).toBeLessThan(other)
    expect(pos).toHaveLength(18)
  })
})
