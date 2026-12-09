import { useEffect, useMemo, useRef } from "react"
import Graph from "graphology"
import Sigma from "sigma"
import forceAtlas2 from "graphology-layout-forceatlas2"
import type { GraphResponse } from "@/api/types"
import type { RecallTrailStep } from "@/features/recall/recall-trail"

/** Sigma's WebGL renderer needs a hex or rgb string. `--nm-accent` is oklch. */
function canvasColor(value: string, fallback: string): string {
  const canvas = document.createElement("canvas")
  const ctx = canvas.getContext("2d")
  if (!ctx || !value) return fallback
  ctx.fillStyle = fallback
  ctx.fillStyle = value
  const resolved = ctx.fillStyle
  return resolved.startsWith("#") || resolved.startsWith("rgb") ? resolved : fallback
}

/** Stable initial position so ForceAtlas2 starts the same way each visit. */
function seedCoord(id: string, salt: number): number {
  let hash = salt
  for (let i = 0; i < id.length; i++) hash = (hash * 31 + id.charCodeAt(i)) >>> 0
  return (hash % 10000) / 100
}
import { colorForMode, createdMs, type ColorMode } from "@/lib/graph-appearance"

interface NetworkGraphProps {
  data: GraphResponse
  height?: string
  focusId?: string | null
  trail?: RecallTrailStep[] | null
  /** Hops at or below this value are lit. The page advances it. */
  revealedHop?: number
  colorMode?: ColorMode
  /** Hide neurons created after this instant. Null shows the whole page. */
  asOfMs?: number | null
  /** When set, neurons outside this community stay in place but fade. */
  communityIds?: ReadonlySet<string> | null
  onNodeClick?: (nodeId: string, content: string, type: string) => void
}

export function NetworkGraph({
  data,
  height = "500px",
  focusId = null,
  trail = null,
  revealedHop = 0,
  colorMode = "type",
  asOfMs = null,
  communityIds = null,
  onNodeClick,
}: NetworkGraphProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const sigmaRef = useRef<Sigma | null>(null)

  const graph = useMemo(() => {
    const g = new Graph()

    // Count connections per node for sizing
    const connectionCount = new Map<string, number>()
    for (const synapse of data.synapses) {
      connectionCount.set(synapse.source_id, (connectionCount.get(synapse.source_id) ?? 0) + 1)
      connectionCount.set(synapse.target_id, (connectionCount.get(synapse.target_id) ?? 0) + 1)
    }

    // Add nodes
    for (const neuron of data.neurons) {
      const connections = connectionCount.get(neuron.id) ?? 0
      const size =
        neuron.id === focusId ? 16 : Math.min(Math.max(4, connections * 1.5), 14)
      g.addNode(neuron.id, {
        label: neuron.content.slice(0, 40) + (neuron.content.length > 40 ? "..." : ""),
        size,
        color: colorForMode(neuron, "type"),
        baseSize: size,
        createdMs: createdMs(neuron.created_at),
        x: seedCoord(neuron.id, 1),
        y: seedCoord(neuron.id, 2),
        // Store full data for click handler
        fullContent: neuron.content,
        nodeType: neuron.type,
      })
    }

    // Add edges (skip if source/target missing)
    const nodeSet = new Set(data.neurons.map((n) => n.id))
    for (const synapse of data.synapses) {
      if (nodeSet.has(synapse.source_id) && nodeSet.has(synapse.target_id)) {
        try {
          const edgeSize = Math.max(0.5, synapse.weight * 2)
          g.addEdge(synapse.source_id, synapse.target_id, {
            size: edgeSize,
            baseSize: edgeSize,
            color: "rgba(128, 128, 128, 0.3)",
            baseColor: "rgba(128, 128, 128, 0.3)",
          })
        } catch {
          // Skip duplicate edges
        }
      }
    }

    // Run ForceAtlas2 layout (synchronous, limited iterations)
    if (g.order > 0) {
      forceAtlas2.assign(g, {
        iterations: 100,
        settings: {
          gravity: 1,
          scalingRatio: 10,
          barnesHutOptimize: g.order > 200,
          strongGravityMode: true,
        },
      })
    }

    return g
  }, [data, focusId])

  useEffect(() => {
    if (!containerRef.current || graph.order === 0) return

    // Clean up previous instance
    if (sigmaRef.current) {
      sigmaRef.current.kill()
    }

    const sigma = new Sigma(graph, containerRef.current, {
      renderEdgeLabels: false,
      defaultEdgeType: "line",
      labelFont: "Inter, sans-serif",
      labelSize: 12,
      labelColor: { color: "#78716c" },
      defaultNodeColor: "#a8a29e",
      defaultEdgeColor: "rgba(128, 128, 128, 0.2)",
    })

    sigma.on("clickNode", ({ node }) => {
      const attrs = graph.getNodeAttributes(node)
      onNodeClick?.(node, attrs.fullContent ?? "", attrs.nodeType ?? "")
    })

    sigmaRef.current = sigma

    return () => {
      sigma.kill()
      sigmaRef.current = null
    }
  }, [graph, onNodeClick])

  useEffect(() => {
    const sigma = sigmaRef.current
    if (!sigma) return

    const neurons = new Map(data.neurons.map((neuron) => [neuron.id, neuron]))
    const trailById = trail?.length ? new Map(trail.map((step) => [step.id, step.hop])) : null
    const focusNeighbors = new Set<string>()
    if (focusId) {
      focusNeighbors.add(focusId)
      for (const synapse of data.synapses) {
        if (synapse.source_id === focusId) focusNeighbors.add(synapse.target_id)
        if (synapse.target_id === focusId) focusNeighbors.add(synapse.source_id)
      }
    }
    const accent = canvasColor(
      getComputedStyle(document.documentElement).getPropertyValue("--nm-accent").trim(),
      "#2dd4bf",
    )
    const dim = "rgba(120, 113, 108, 0.35)"
    let lit = 0

    graph.forEachNode((id, attrs) => {
      const neuron = neurons.get(id)
      const created = attrs.createdMs as number | null
      const hide = asOfMs !== null && typeof created === "number" && created > asOfMs
      let color = neuron ? colorForMode(neuron, colorMode) : String(attrs.color)
      let size = Number(attrs.baseSize) || 4
      const outsideCommunity = communityIds !== null && !communityIds.has(id)
      const outsideFocus = focusId !== null && !focusNeighbors.has(id)
      if (!trailById && (outsideCommunity || outsideFocus)) {
        color = dim
        size = Math.max(2, size * 0.4)
      }
      if (trailById) {
        const hop = trailById.get(id)
        const onTrail = hop !== undefined && hop <= revealedHop
        if (onTrail) lit += 1
        color = onTrail ? accent : dim
        size = onTrail ? 16 : 4
      }
      graph.setNodeAttribute(id, "hidden", hide)
      graph.setNodeAttribute(id, "color", color)
      graph.setNodeAttribute(id, "size", hide ? 0 : size)
    })
    graph.forEachEdge((edge, attrs, source, target) => {
      const hide =
        Boolean(graph.getNodeAttribute(source, "hidden")) ||
        Boolean(graph.getNodeAttribute(target, "hidden"))
      let color = String(attrs.baseColor ?? "rgba(128, 128, 128, 0.3)")
      let size = Number(attrs.baseSize) || 0.5
      const outsideCommunity =
        communityIds !== null && (!communityIds.has(source) || !communityIds.has(target))
      const outsideFocus =
        focusId !== null && !(focusNeighbors.has(source) && focusNeighbors.has(target))
      if (!trailById && (outsideCommunity || outsideFocus)) {
        color = "rgba(128, 128, 128, 0.08)"
        size = 0.25
      }
      if (trailById && !hide) {
        const sourceHop = trailById.get(source)
        const targetHop = trailById.get(target)
        const shown =
          sourceHop !== undefined &&
          targetHop !== undefined &&
          sourceHop <= revealedHop &&
          targetHop <= revealedHop &&
          Math.abs(sourceHop - targetHop) === 1
        color = shown ? accent : "rgba(128, 128, 128, 0.15)"
        size = shown ? 3 : 0.5
      }
      graph.setEdgeAttribute(edge, "hidden", hide)
      graph.setEdgeAttribute(edge, "color", color)
      graph.setEdgeAttribute(edge, "size", hide ? 0 : size)
    })
    if (trailById) containerRef.current?.setAttribute("data-lit", String(lit))
    else containerRef.current?.removeAttribute("data-lit")
    sigma.refresh()
  }, [graph, data.neurons, data.synapses, colorMode, asOfMs, trail, revealedHop, focusId, communityIds])

  return (
    <div
      ref={containerRef}
      style={{ height, width: "100%" }}
      className="rounded-lg border border-border bg-muted/20"
    />
  )
}
