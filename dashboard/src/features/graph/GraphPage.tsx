import { useState, useCallback, useEffect } from "react"
import { useNavigate } from "react-router-dom"
import { useGraph } from "@/api/hooks/useDashboard"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Skeleton } from "@/components/ui/skeleton"
import { Button } from "@/components/ui/button"
import { NetworkGraph } from "./NetworkGraph"
import { ModeToggle, type GraphMode } from "@/features/living-brain/components/ModeToggle"
import { NEURON_TYPE_COLORS, colorForNeuronType } from "@/lib/neuron-colors"
import { useTranslation } from "react-i18next"
import { HelpLink } from "@/components/common/HelpLink"
import { DocsLink } from "@/components/common/HelpLink"

const MODE_STORAGE_KEY = "nm.graph.mode"

const LIMIT_OPTIONS = [100, 250, 500, 1000] as const

// Derived from the palette module so the legend can never drift from what the
// graph actually renders — the old local copy omitted `relation` and
// `attribute`, hiding two node types from the legend entirely.
const LEGEND_KEYS = Object.keys(NEURON_TYPE_COLORS)

interface SelectedNode {
  id: string
  content: string
  type: string
}

export default function GraphPage() {
  const [limit, setLimit] = useState<number>(250)
  const { data: graph, isLoading } = useGraph(limit)
  const [selectedNode, setSelectedNode] = useState<SelectedNode | null>(null)
  const [mode, setMode] = useState<GraphMode>(() => {
    if (typeof window === "undefined") return "2d"
    return (window.localStorage.getItem(MODE_STORAGE_KEY) as GraphMode) ?? "2d"
  })
  const navigate = useNavigate()
  const { t } = useTranslation()

  useEffect(() => {
    if (typeof window !== "undefined") {
      window.localStorage.setItem(MODE_STORAGE_KEY, mode)
    }
  }, [mode])

  const handleModeChange = useCallback(
    (next: GraphMode) => {
      setMode(next)
      if (next === "3d") navigate("/living-brain")
    },
    [navigate],
  )

  const handleNodeClick = useCallback((id: string, content: string, type: string) => {
    setSelectedNode({ id, content, type })
  }, [])

  return (
    <div className="flex h-[calc(100vh-3.5rem)] flex-col gap-4 p-4">
      {/* Header row */}
      <div className="flex items-center justify-between shrink-0">
        <h1 className="font-display text-2xl font-bold inline-flex items-center gap-2">
          {t("graph.title")}
          <HelpLink topic="neuronsSynapses" label={t("graph.title")} />
        </h1>
        <div className="flex items-center gap-2">
          <ModeToggle mode={mode} onChange={handleModeChange} />
          <span className="text-sm text-muted-foreground">{t("graph.nodes")}</span>
          {LIMIT_OPTIONS.map((opt) => (
            <Button
              key={opt}
              variant={limit === opt ? "default" : "outline"}
              size="sm"
              onClick={() => setLimit(opt)}
            >
              {opt}
            </Button>
          ))}
        </div>
      </div>

      {/* Graph — full remaining space */}
      <Card className="flex-1 flex flex-col min-h-0">
        <CardHeader className="py-3 px-4 shrink-0 flex flex-row items-center justify-between">
          <CardTitle className="text-sm flex items-center gap-2">
            {t("graph.networkVisualization")}
            {graph && (
              <span className="font-normal text-muted-foreground">
                {t("graph.nodesCount", {
                  nodes: graph.neurons.length.toLocaleString(),
                  edges: graph.synapses.length.toLocaleString(),
                })}
              </span>
            )}
          </CardTitle>
          {/* Inline legend */}
          <div className="flex flex-wrap items-center gap-3">
            {LEGEND_KEYS.map((key) => (
              <div key={key} className="flex items-center gap-1">
                <div
                  className="size-2 rounded-full"
                  style={{ backgroundColor: colorForNeuronType(key) }}
                />
                <span className="text-[10px] capitalize text-muted-foreground">
                  {t(`graph.${key}`)}
                </span>
              </div>
            ))}
          </div>
        </CardHeader>
        <CardContent className="flex-1 p-2 min-h-0">
          {isLoading ? (
            <Skeleton className="h-full w-full" />
          ) : graph && graph.neurons.length > 0 ? (
            <NetworkGraph
              data={graph}
              height="100%"
              onNodeClick={handleNodeClick}
            />
          ) : (
            <div className="flex h-full flex-col items-center justify-center gap-2 rounded-lg border border-border bg-muted/30">
              <p className="text-sm text-muted-foreground">
                {t("graph.noNeurons")}
              </p>
              <DocsLink topic="quickstart">{t("help.emptyFirstMemory")}</DocsLink>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Node detail bar — bottom, only when selected */}
      {selectedNode && (
        <Card className="shrink-0">
          <CardContent className="flex items-start gap-4 p-3">
            <Badge variant="secondary" className="shrink-0 mt-0.5">
              {selectedNode.type}
            </Badge>
            <p className="flex-1 text-sm leading-relaxed">
              {selectedNode.content}
            </p>
            <p className="shrink-0 font-mono text-[10px] text-muted-foreground mt-0.5">
              {selectedNode.id.slice(0, 12)}...
            </p>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
