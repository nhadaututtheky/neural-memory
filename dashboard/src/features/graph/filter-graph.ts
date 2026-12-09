import type { GraphNeuron, GraphResponse, GraphSynapse } from "@/api/types"

export interface GraphFilterOptions {
  query?: string
  /** Empty means every neuron type. */
  types?: readonly string[]
  focusId?: string | null
  /** When true, keep one-hop neighbors of the matched (or focused) neurons. */
  neighborhood?: boolean
}

function matches(neuron: GraphNeuron, query: string, types: ReadonlySet<string>): boolean {
  if (types.size > 0 && !types.has(neuron.type)) return false
  if (!query) return true
  const haystack = `${neuron.content} ${neuron.type} ${neuron.id}`.toLowerCase()
  return haystack.includes(query)
}

/**
 * Filter a graph response for the explorer.
 *
 * A focused neighborhood replaces the search seeds with that one neuron, then
 * adds every neuron one synapse away. Type and text filters apply to the
 * seeds; neighbors are kept even when their type is not selected, so the hop
 * stays visible.
 */
export function filterGraph(
  data: GraphResponse,
  options: GraphFilterOptions = {},
): GraphResponse {
  const query = (options.query ?? "").trim().toLowerCase()
  const types = new Set(options.types ?? [])
  const focusId = options.focusId ?? null
  const neighborhood = options.neighborhood ?? false

  let seeds: GraphNeuron[]
  if (focusId && neighborhood) {
    const focus = data.neurons.find((neuron) => neuron.id === focusId)
    seeds = focus ? [focus] : []
  } else {
    seeds = data.neurons.filter((neuron) => matches(neuron, query, types))
  }

  let visible = seeds
  if (neighborhood && seeds.length > 0) {
    const seedIds = new Set(seeds.map((neuron) => neuron.id))
    const keep = new Set(seedIds)
    for (const synapse of data.synapses) {
      if (seedIds.has(synapse.source_id) || seedIds.has(synapse.target_id)) {
        keep.add(synapse.source_id)
        keep.add(synapse.target_id)
      }
    }
    visible = data.neurons.filter((neuron) => keep.has(neuron.id))
  }

  const ids = new Set(visible.map((neuron) => neuron.id))
  const synapses = data.synapses.filter(
    (synapse: GraphSynapse) => ids.has(synapse.source_id) && ids.has(synapse.target_id),
  )

  return {
    ...data,
    neurons: visible,
    synapses,
    stats: {
      neuron_count: visible.length,
      synapse_count: synapses.length,
      fiber_count: data.fibers.length,
    },
  }
}
