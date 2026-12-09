/** Place neurons in topic blobs. O(n), no force simulation. */

const GOLDEN = Math.PI * (3 - Math.sqrt(5))

function hash(text: string): number {
  let h = 2166136261
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619)
  return h >>> 0
}

export function placeByTopic(
  ids: readonly string[],
  topics: readonly (string | null)[],
  radius = 72,
): Float32Array {
  const groups = new Map<string, number[]>()
  for (let i = 0; i < ids.length; i++) {
    const key = topics[i] ?? ""
    const list = groups.get(key)
    if (list) list.push(i)
    else groups.set(key, [i])
  }
  const keys = [...groups.keys()].sort()
  const out = new Float32Array(ids.length * 3)
  keys.forEach((key, groupIndex) => {
    const angle = keys.length === 1 ? 0 : (groupIndex / keys.length) * Math.PI * 2
    const cx = Math.cos(angle) * radius * 0.55
    const cz = Math.sin(angle) * radius * 0.7
    const cy = ((groupIndex % 5) - 2) * radius * 0.12
    const members = groups.get(key) ?? []
    const blob = 14 + Math.sqrt(members.length) * 1.4
    for (const index of members) {
      const h = hash(`${key}:${ids[index]}`)
      const theta = ((h % 10000) / 10000) * Math.PI * 2
      const y = (((h >>> 10) % 10000) / 10000) * 2 - 1
      const ring = Math.sqrt(Math.max(0, 1 - y * y))
      const rad = blob * (0.25 + ((h >>> 20) % 1000) / 1000)
      out[index * 3] = cx + Math.cos(theta + index * GOLDEN) * ring * rad
      out[index * 3 + 1] = cy + y * rad * 0.75
      out[index * 3 + 2] = cz + Math.sin(theta + index * GOLDEN) * ring * rad
    }
  })
  return out
}

/** Indices nearest to `index`, including itself. One pass, no per-step sort. */
export function nearestIndices(positions: Float32Array, index: number, k: number): number[] {
  const n = positions.length / 3
  const ax = positions[index * 3]
  const ay = positions[index * 3 + 1]
  const az = positions[index * 3 + 2]
  const best: { i: number; d: number }[] = []
  for (let i = 0; i < n; i++) {
    const dx = positions[i * 3] - ax
    const dy = positions[i * 3 + 1] - ay
    const dz = positions[i * 3 + 2] - az
    const d = dx * dx + dy * dy + dz * dz
    if (best.length < k) {
      best.push({ i, d })
      continue
    }
    let worst = 0
    for (let j = 1; j < best.length; j++) if (best[j].d > best[worst].d) worst = j
    if (d < best[worst].d) best[worst] = { i, d }
  }
  return best.map((row) => row.i)
}

export function topicOf(metadata: Record<string, unknown> | null | undefined): string | null {
  const topic = metadata?.topic
  return typeof topic === "string" && topic.trim() ? topic.trim() : null
}
