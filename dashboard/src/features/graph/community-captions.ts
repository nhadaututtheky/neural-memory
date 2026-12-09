import { detectCommunities } from "@/features/living-brain/engine/communities"

export interface CaptionNeuron {
  id: string
  content: string
  metadata?: Record<string, unknown> | null
}

export interface CommunityCaption {
  id: string
  label: string
  count: number
  hubId: string
  memberIds: string[]
}

const MAX_CAPTIONS = 8
const MIN_MEMBERS = 3

function topicOf(neuron: CaptionNeuron): string | null {
  const topic = neuron.metadata?.topic
  if (typeof topic === "string" && topic.trim()) return topic.trim()
  return null
}

function hubLabel(neuron: CaptionNeuron | undefined): string {
  const text = neuron?.content?.trim() ?? ""
  if (!text) return ""
  return text.length > 28 ? `${text.slice(0, 27)}…` : text
}

/**
 * One hint label per linked cluster. The label is the most common topic in
 * the cluster, or a short slice of the busiest neuron when there is no topic.
 */
export function communityCaptions(
  neurons: readonly CaptionNeuron[],
  links: ReadonlyArray<{ source: string; target: string; weight: number }>,
): CommunityCaption[] {
  if (neurons.length === 0) return []
  const degree = new Map<string, number>()
  for (const neuron of neurons) degree.set(neuron.id, 0)
  for (const link of links) {
    degree.set(link.source, (degree.get(link.source) ?? 0) + 1)
    degree.set(link.target, (degree.get(link.target) ?? 0) + 1)
  }
  const { communityById, orderedCommunities } = detectCommunities(
    neurons.map((neuron) => neuron.id),
    links,
  )
  const byId = new Map(neurons.map((neuron) => [neuron.id, neuron]))
  const members = new Map<string, string[]>()
  for (const [id, community] of communityById) {
    const list = members.get(community) ?? []
    list.push(id)
    members.set(community, list)
  }

  const captions: CommunityCaption[] = []
  for (const communityId of orderedCommunities) {
    const memberIds = members.get(communityId) ?? []
    if (memberIds.length < MIN_MEMBERS) continue
    const topics = new Map<string, number>()
    let hubId = memberIds[0]
    for (const id of memberIds) {
      const topic = topicOf(byId.get(id) ?? { id, content: "" })
      if (topic) topics.set(topic, (topics.get(topic) ?? 0) + 1)
      const hubDegree = degree.get(hubId) ?? 0
      const nextDegree = degree.get(id) ?? 0
      if (nextDegree > hubDegree || (nextDegree === hubDegree && id < hubId)) hubId = id
    }
    let label = ""
    let best = 0
    for (const [topic, count] of topics) {
      if (count > best || (count === best && topic < label)) {
        label = topic
        best = count
      }
    }
    if (!label) label = hubLabel(byId.get(hubId))
    if (!label) continue
    captions.push({ id: communityId, label, count: memberIds.length, hubId, memberIds })
    if (captions.length >= MAX_CAPTIONS) break
  }
  return captions
}
