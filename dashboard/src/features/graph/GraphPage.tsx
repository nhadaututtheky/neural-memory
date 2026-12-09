import { useCallback, useDeferredValue, useEffect, useMemo, useState } from "react"
import { useNavigate, useSearchParams } from "react-router-dom"
import { useGraph, useIsPro } from "@/api/hooks/useDashboard"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { NetworkGraph } from "./NetworkGraph"
import { filterGraph } from "./filter-graph"
import { MemoryDetail } from "@/features/memory/MemoryDetail"
import { ModeToggle, type GraphMode } from "@/features/living-brain/components/ModeToggle"
import { useReducedMotion } from "@/features/living-brain/hooks/useReducedMotion"
import { loadRecallTrail } from "@/features/recall/recall-trail"
import { useReplayHop } from "@/features/recall/use-replay-hop"
import { NEURON_TYPE_COLORS, colorForNeuronType } from "@/lib/neuron-colors"
import {
  hasTierChoice,
  hasTrustChoice,
  readColorMode,
  type ColorMode,
} from "@/lib/graph-appearance"
import { ColorModeBar } from "./ColorModeBar"
import { CommunityChips } from "./CommunityChips"
import { communityCaptions } from "./community-captions"
import { useTranslation } from "react-i18next"
import { HelpLink } from "@/components/common/HelpLink"
import { DocsLink } from "@/components/common/HelpLink"
import { QueryNotice } from "@/components/common/QueryNotice"

const MODE_STORAGE_KEY = "nm.graph.mode"
const LIMIT_OPTIONS = [100, 250, 500, 1000] as const
const LEGEND_KEYS = Object.keys(NEURON_TYPE_COLORS)

export default function GraphPage() {
  const [limit, setLimit] = useState<number>(250)
  const graphQuery = useGraph(limit)
  const [searchParams, setSearchParams] = useSearchParams()
  const focusFromUrl = searchParams.get("focus")
  const [query, setQuery] = useState("")
  const deferredQuery = useDeferredValue(query)
  const [types, setTypes] = useState<string[]>([])
  const [neighborhood, setNeighborhood] = useState(Boolean(focusFromUrl))
  const [trackedFocus, setTrackedFocus] = useState(focusFromUrl)
  if (focusFromUrl !== trackedFocus) {
    setTrackedFocus(focusFromUrl)
    if (focusFromUrl) setNeighborhood(true)
  }
  const selectedId = focusFromUrl
  const [mode, setMode] = useState<GraphMode>(() => {
    if (typeof window === "undefined") return "2d"
    return (window.localStorage.getItem(MODE_STORAGE_KEY) as GraphMode) ?? "2d"
  })
  const navigate = useNavigate()
  const { t } = useTranslation()
  const isPro = useIsPro()
  const reducedMotion = useReducedMotion()
  const replay = searchParams.get("replay") === "1"
  const trail = useMemo(() => (replay ? loadRecallTrail() : null), [replay])
  const revealedHop = useReplayHop(trail, reducedMotion)
  const requestedColor = readColorMode(searchParams.get("color"))
  const asOfParam = searchParams.get("asof")
  const asOfMs = asOfParam !== null && Number.isFinite(Number(asOfParam)) ? Number(asOfParam) : null

  useEffect(() => {
    if (typeof window !== "undefined") {
      window.localStorage.setItem(MODE_STORAGE_KEY, mode)
    }
  }, [mode])

  const filtered = useMemo(() => {
    if (!graphQuery.data) return null
    return filterGraph(graphQuery.data, {
      query: deferredQuery,
      types,
      focusId: neighborhood ? selectedId : null,
      neighborhood,
    })
  }, [graphQuery.data, deferredQuery, types, neighborhood, selectedId])

  const selectNeuron = useCallback(
    (id: string | null) => {
      if (id) setNeighborhood(true)
      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev)
          if (id) next.set("focus", id)
          else next.delete("focus")
          return next
        },
        { replace: true },
      )
    },
    [setSearchParams],
  )

  const handleModeChange = useCallback(
    (next: GraphMode) => {
      setMode(next)
      if (next === "3d") {
        const params = new URLSearchParams(searchParams)
        if (selectedId) params.set("focus", selectedId)
        else params.delete("focus")
        const query = params.toString()
        navigate(`/living-brain${query ? `?${query}` : ""}`)
      }
    },
    [navigate, selectedId, searchParams],
  )

  const toggleType = (key: string) => {
    setTypes((current) =>
      current.includes(key) ? current.filter((item) => item !== key) : [...current, key],
    )
  }

  const graph = graphQuery.data
  const colorMode: ColorMode =
    requestedColor === "tier" && !(graph && hasTierChoice(graph.neurons))
      ? "type"
      : requestedColor === "trust" && !(graph && hasTrustChoice(graph.neurons))
        ? "type"
        : requestedColor

  const setColorMode = useCallback(
    (next: ColorMode) => {
      setSearchParams(
        (prev) => {
          const params = new URLSearchParams(prev)
          if (next === "type") params.delete("color")
          else params.set("color", next)
          return params
        },
        { replace: true },
      )
    },
    [setSearchParams],
  )
  const captions = useMemo(
    () =>
      communityCaptions(
        graph?.neurons ?? [],
        (graph?.synapses ?? []).map((synapse) => ({
          source: synapse.source_id,
          target: synapse.target_id,
          weight: synapse.weight,
        })),
      ),
    [graph],
  )
  const groupId = searchParams.get("group")
  const activeCaption = captions.find((caption) => caption.id === groupId) ?? null
  const communityIds = useMemo(
    () => (activeCaption ? new Set(activeCaption.memberIds) : null),
    [activeCaption],
  )
  const setGroup = useCallback(
    (id: string | null) => {
      setSearchParams(
        (prev) => {
          const params = new URLSearchParams(prev)
          if (id) params.set("group", id)
          else params.delete("group")
          return params
        },
        { replace: true },
      )
    },
    [setSearchParams],
  )

  const setAsOf = useCallback(
    (ms: number | null) => {
      setSearchParams(
        (prev) => {
          const params = new URLSearchParams(prev)
          if (ms === null) params.delete("asof")
          else params.set("asof", String(Math.round(ms)))
          return params
        },
        { replace: true },
      )
    },
    [setSearchParams],
  )

  return (
    <div className="flex h-[calc(100vh-3.5rem)] flex-col gap-4 p-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <h1 className="inline-flex items-center gap-2">
          {t("graph.title")}
          <HelpLink topic="neuronsSynapses" label={t("graph.title")} />
        </h1>
        <div className="flex flex-wrap items-center gap-2">
          <ModeToggle mode={mode} onChange={handleModeChange} />
          <span className="text-sm text-muted-foreground">{t("graph.nodes")}</span>
          {LIMIT_OPTIONS.map((opt) => (
            <Button
              key={opt}
              type="button"
              variant={limit === opt ? "default" : "outline"}
              size="sm"
              onClick={() => setLimit(opt)}
            >
              {opt}
            </Button>
          ))}
        </div>
      </div>

      <div className="flex flex-col gap-3 lg:flex-row lg:items-end">
        <div className="min-w-0 flex-1 space-y-1">
          <label htmlFor="graph-search" className="text-sm font-medium">
            {t("graph.searchLabel")}
          </label>
          <input
            id="graph-search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={t("graph.searchPlaceholder")}
            className="h-11 w-full rounded-lg border border-input bg-background px-3 text-base"
          />
        </div>
        <Button
          type="button"
          variant={neighborhood ? "default" : "outline"}
          onClick={() => setNeighborhood((value) => !value)}
          disabled={!selectedId && !query && types.length === 0}
        >
          {t("graph.neighborhood")}
        </Button>
      </div>

      <div className="flex flex-wrap gap-2" role="group" aria-label={t("graph.filterTypes")}>
        {LEGEND_KEYS.map((key) => {
          const active = types.length === 0 || types.includes(key)
          return (
            <button
              key={key}
              type="button"
              aria-pressed={types.includes(key)}
              onClick={() => toggleType(key)}
              className={`inline-flex min-h-11 items-center gap-2 rounded-full border px-3 text-sm sm:min-h-8 ${
                active ? "border-primary bg-primary/10" : "border-border opacity-50"
              }`}
            >
              <span
                className="size-2 rounded-full"
                style={{ backgroundColor: colorForNeuronType(key) }}
              />
              {t(`graph.${key}`)}
            </button>
          )
        })}
      </div>

      <CommunityChips captions={captions} activeId={activeCaption?.id ?? null} onSelect={setGroup} />

      <ColorModeBar
        neurons={graph?.neurons ?? []}
        mode={colorMode}
        asOfMs={asOfMs}
        onMode={setColorMode}
        onAsOf={setAsOf}
      />

      <QueryNotice
        isError={graphQuery.isError}
        error={graphQuery.error}
        onRetry={() => {
          void graphQuery.refetch()
        }}
      />

      {replay && trail && (
        <p className="text-sm text-muted-foreground" data-replay-hop={revealedHop}>
          {t("graph.replay", { count: trail.length })}
          {graph && trail.every((step) => !graph.neurons.some((neuron) => neuron.id === step.id))
            ? ` ${t("graph.replayMissing")}`
            : ""}
          {isPro && (
            <>
              {" "}
              <button
                type="button"
                className="font-medium text-primary underline-offset-4 hover:underline"
                onClick={() => {
                  const params = new URLSearchParams(searchParams)
                  params.set("replay", "1")
                  navigate(`/living-brain?${params.toString()}`)
                }}
              >
                {t("recall.show3d")}
              </button>
            </>
          )}
        </p>
      )}

      <div className="flex min-h-0 flex-1 flex-col gap-4 lg:flex-row">
        <Card className="flex min-h-[320px] flex-1 flex-col">
          <CardHeader className="flex shrink-0 flex-row items-center justify-between px-4 py-3">
            <CardTitle className="flex items-center gap-2 text-sm">
              {t("graph.networkVisualization")}
              {graph && (
                <span className="font-mono text-sm font-normal text-muted-foreground">
                  {t("graph.nodesCount", {
                    nodes: graph.neurons.length.toLocaleString(),
                    nodeTotal: graph.total_neurons.toLocaleString(),
                    edges: graph.synapses.length.toLocaleString(),
                    edgeTotal: graph.total_synapses.toLocaleString(),
                  })}
                </span>
              )}
            </CardTitle>
          </CardHeader>
          <CardContent className="min-h-0 flex-1 p-2">
            {graphQuery.isLoading ? (
              <Skeleton className="h-full min-h-[280px] w-full" />
            ) : filtered && filtered.neurons.length > 0 ? (
              <NetworkGraph
                data={filtered}
                height="100%"
                focusId={selectedId}
                trail={replay ? trail : null}
                revealedHop={revealedHop}
                colorMode={colorMode}
                asOfMs={asOfMs}
                communityIds={communityIds}
                onNodeClick={(id) => selectNeuron(id)}
              />
            ) : (
              <div className="flex h-full min-h-[240px] flex-col items-center justify-center gap-2 rounded-lg border border-border bg-muted/30 px-4 text-center">
                <p className="text-base text-muted-foreground">
                  {query || types.length > 0 ? t("graph.noMatches") : t("graph.noNeurons")}
                </p>
                <DocsLink topic="quickstart">{t("help.emptyFirstMemory")}</DocsLink>
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="w-full shrink-0 lg:w-80">
          <CardHeader className="py-3">
            <CardTitle className="text-sm">{t("graph.detail")}</CardTitle>
          </CardHeader>
          <CardContent>
            {selectedId ? (
              <MemoryDetail neuronId={selectedId} onSelect={selectNeuron} />
            ) : (
              <p className="text-sm text-muted-foreground">{t("graph.selectNode")}</p>
            )}
            {graph && graph.total_neurons > graph.neurons.length && (
              <p className="mt-3 text-sm text-muted-foreground">
                {t("graph.partial", {
                  shown: graph.neurons.length.toLocaleString(),
                  total: graph.total_neurons.toLocaleString(),
                })}
              </p>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
