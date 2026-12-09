import { describe, expect, it } from "vitest"
import type { GraphResponse } from "@/api/types"
import { filterGraph } from "./filter-graph"

const graph: GraphResponse = {
  neurons: [
    { id: "n1", content: "Postgres is the primary store", type: "concept", metadata: {} },
    { id: "n2", content: "billing rewrite", type: "entity", metadata: {} },
    { id: "n3", content: "unrelated note", type: "action", metadata: {} },
  ],
  synapses: [
    { id: "s1", source_id: "n1", target_id: "n2", type: "related", weight: 0.8, direction: "forward" },
    { id: "s2", source_id: "n3", target_id: "n3", type: "related", weight: 0.2, direction: "forward" },
  ],
  fibers: [],
  total_neurons: 3,
  total_synapses: 2,
  stats: { neuron_count: 3, synapse_count: 2, fiber_count: 0 },
}

describe("filterGraph", () => {
  it("keeps neurons whose content matches the query", () => {
    const filtered = filterGraph(graph, { query: "postgres" })
    expect(filtered.neurons.map((neuron) => neuron.id)).toEqual(["n1"])
    expect(filtered.synapses).toEqual([])
  })

  it("adds one-hop neighbors when neighborhood is on", () => {
    const filtered = filterGraph(graph, { query: "postgres", neighborhood: true })
    expect(filtered.neurons.map((neuron) => neuron.id).sort()).toEqual(["n1", "n2"])
    expect(filtered.synapses.map((synapse) => synapse.id)).toEqual(["s1"])
  })

  it("filters by neuron type", () => {
    const filtered = filterGraph(graph, { types: ["entity"] })
    expect(filtered.neurons.map((neuron) => neuron.id)).toEqual(["n2"])
  })

  it("focuses the selected neuron and its neighbors", () => {
    const filtered = filterGraph(graph, { focusId: "n2", neighborhood: true, query: "unrelated" })
    expect(filtered.neurons.map((neuron) => neuron.id).sort()).toEqual(["n1", "n2"])
  })
})
