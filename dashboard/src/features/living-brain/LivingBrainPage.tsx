import { useCallback, useEffect, useMemo, useRef } from "react"
import { useNavigate, useSearchParams } from "react-router-dom"
import { useTranslation } from "react-i18next"
import { Card, CardContent } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { LockSimple } from "@phosphor-icons/react"
import { useGraph, useIsPro } from "@/api/hooks/useDashboard"
import { LodStage } from "./lod/LodStage"
import { openUpgradeModal } from "@/components/common/UpgradeModal"
import { useLivingBrain } from "./hooks/useLivingBrain"
import { useReducedMotion } from "./hooks/useReducedMotion"
import { useKeyboardNav } from "./hooks/useKeyboardNav"
import { useFocusDeepLink } from "./hooks/useFocusDeepLink"
import { useActivationStream } from "./hooks/useActivationStream"
import { BrainCanvas } from "./components/BrainCanvas"
import { CanvasErrorBoundary } from "./components/CanvasErrorBoundary"
import { ModeToggle, type GraphMode } from "./components/ModeToggle"
import { NodeDetailPanel } from "./components/NodeDetailPanel"
import { StatsBar } from "./components/StatsBar"
import { SettingsDrawer } from "./components/SettingsDrawer"
import { ShareBrain } from "./components/ShareBrain"
import { useLivingBrainStore } from "./stores/livingBrainStore"
import { useBrainSettings } from "./stores/brainSettingsStore"
import { loadRecallTrail } from "@/features/recall/recall-trail"
import { useReplayHop } from "@/features/recall/use-replay-hop"
import { ColorModeBar } from "@/features/graph/ColorModeBar"
import { CommunityChips } from "@/features/graph/CommunityChips"
import { communityCaptions } from "@/features/graph/community-captions"
import {
  colorForMode,
  hasTierChoice,
  hasTrustChoice,
  readColorMode,
  visibleAt,
  type ColorMode,
} from "@/lib/graph-appearance"
import type { BrainLayout, PositionedNeuron } from "./engine/types"
import { DocsLink } from "@/components/common/HelpLink"

const LIVING_BRAIN_NODE_LIMIT = 500
const MODE_STORAGE_KEY = "nm.graph.mode"

const EMPTY_LAYOUT: BrainLayout = {
  neurons: [],
  edges: [],
  neighbors: new Map(),
  indexById: new Map(),
}

export default function LivingBrainPage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const isPro = useIsPro()

  const handleModeChange = useCallback(
    (next: GraphMode) => {
      if (typeof window !== "undefined") {
        window.localStorage.setItem(MODE_STORAGE_KEY, next)
      }
      if (next === "2d") navigate("/graph")
    },
    [navigate],
  )

  // Pro gate lives at the top: free users short-circuit BEFORE any data hooks
  // run, so we don't hit /api/graph, never start ambient pulse timers, and
  // never leak neuron content into the free tier.
  if (!isPro) {
    return (
      <div className="flex h-[calc(100vh-3.5rem)] flex-col gap-4 p-4">
        <PageHeader
          t={t}
          isPro={false}
          layout={null}
          onModeChange={handleModeChange}
          onRequestRender={null}
          getCanvasEl={null}
        />
        <ProUpsellCard />
      </div>
    )
  }

  return <LivingBrainRouter onModeChange={handleModeChange} />
}

function LivingBrainRouter({
  onModeChange,
}: {
  onModeChange: (m: GraphMode) => void
}) {
  const probe = useGraph(1)
  if (!probe.data) {
    return (
      <div className="flex h-[calc(100vh-3.5rem)] items-center justify-center p-4">
        <Skeleton className="h-full w-full" />
      </div>
    )
  }
  if (probe.data.total_neurons > 1500) {
    return (
      <LodStage
        totalNeurons={probe.data.total_neurons}
        totalSynapses={probe.data.total_synapses}
        onModeChange={onModeChange}
      />
    )
  }
  return <LivingBrainStage onModeChange={onModeChange} />
}

function LivingBrainStage({
  onModeChange,
}: {
  onModeChange: (m: GraphMode) => void
}) {
  const { t } = useTranslation()
  const { layout, isLoading, totalNeurons, totalSynapses } = useLivingBrain(
    LIVING_BRAIN_NODE_LIMIT,
  )
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()
  const reducedMotion = useReducedMotion()
  const replay = searchParams.get("replay") === "1"
  const trailSteps = useMemo(() => (replay ? loadRecallTrail() : null), [replay])
  const revealedHop = useReplayHop(trailSteps, reducedMotion)
  const requestedColor = readColorMode(searchParams.get("color"))
  const asOfParam = searchParams.get("asof")
  const asOfMs = asOfParam !== null && Number.isFinite(Number(asOfParam)) ? Number(asOfParam) : null
  const colorable = useMemo(
    () =>
      (layout?.neurons ?? []).map((neuron) => ({
        type: neuron.type,
        metadata: neuron.metadata,
        lifecycle_state: neuron.lifecycleState,
        created_at: neuron.createdAt,
      })),
    [layout],
  )
  const captions = useMemo(() => {
    if (!layout) return []
    return communityCaptions(
      layout.neurons.map((neuron) => ({
        id: neuron.id,
        content: neuron.content,
        metadata: neuron.metadata,
      })),
      layout.edges.map((edge) => ({
        source: layout.neurons[edge.sourceIdx].id,
        target: layout.neurons[edge.targetIdx].id,
        weight: edge.weight,
      })),
    )
  }, [layout])
  const groupId = searchParams.get("group")
  const activeCaption = captions.find((caption) => caption.id === groupId) ?? null
  const communityMembers = useMemo(
    () => (activeCaption ? new Set(activeCaption.memberIds) : null),
    [activeCaption],
  )
  const colorMode: ColorMode =
    requestedColor === "tier" && !hasTierChoice(colorable)
      ? "type"
      : requestedColor === "trust" && !hasTrustChoice(colorable)
        ? "type"
        : requestedColor
  const displayLayout = useMemo<BrainLayout | null>(() => {
    if (!layout) return null
    return {
      ...layout,
      neurons: layout.neurons.map((neuron) => ({
        ...neuron,
        color: colorForMode(
          {
            type: neuron.type,
            metadata: neuron.metadata,
            lifecycle_state: neuron.lifecycleState,
            created_at: neuron.createdAt,
          },
          colorMode,
        ),
        visible: visibleAt(neuron.createdAt, asOfMs),
        contextDim: communityMembers ? !communityMembers.has(neuron.id) : false,
      })),
    }
  }, [layout, colorMode, asOfMs, communityMembers])

  const placedCaptions = useMemo(() => {
    if (!displayLayout) return []
    return captions.slice(0, 6).flatMap((caption) => {
      const index = displayLayout.indexById.get(caption.hubId)
      if (index === undefined) return []
      const neuron = displayLayout.neurons[index]
      if (neuron.visible === false) return []
      return [{ id: caption.id, label: caption.label, x: neuron.x, y: neuron.y + 8, z: neuron.z }]
    })
  }, [captions, displayLayout])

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

  const trail = useMemo(() => {
    if (!trailSteps?.length) return null
    return new Map(trailSteps.map((step) => [step.id, step.hop]))
  }, [trailSteps])

  const selectedId = useLivingBrainStore((s) => s.selectedId)
  const hoveredId = useLivingBrainStore((s) => s.hoveredId)
  const setSelected = useLivingBrainStore((s) => s.setSelected)
  const setHovered = useLivingBrainStore((s) => s.setHovered)
  const clear = useLivingBrainStore((s) => s.clear)

  const effects = useBrainSettings((s) => s.effects)
  const brainShell = useBrainSettings((s) => s.brainShell)
  const activationPulse = useBrainSettings((s) => s.activationPulse)

  const canvasWrapperRef = useRef<HTMLDivElement>(null)
  const getCanvasEl = useCallback(
    () => canvasWrapperRef.current?.querySelector("canvas") ?? null,
    [],
  )

  // P4 review fix (H3): the Canvas runs frameloop="demand", so the WebGL
  // drawing buffer may not reflect the latest state when the user hits
  // "Share". We plumb an imperative `gl.render(scene, camera)` callback up
  // from inside the Canvas and call it right before `canvas.toBlob`.
  const rendererRef = useRef<(() => void) | null>(null)
  const registerRenderer = useCallback((fn: (() => void) | null) => {
    rendererRef.current = fn
  }, [])
  const requestRender = useCallback(() => {
    rendererRef.current?.()
  }, [])

  const pulseEnabled = activationPulse && !reducedMotion && !replay
  const { getPulses, kickTick, pulseDurationMs } = useActivationStream(layout, {
    enabled: pulseEnabled,
  })

  const selected = useMemo<PositionedNeuron | null>(() => {
    if (!layout || !selectedId) return null
    const idx = layout.indexById.get(selectedId)
    return idx === undefined ? null : layout.neurons[idx]
  }, [layout, selectedId])

  const knownIds = useMemo(
    () => new Set(layout?.neurons.map((n) => n.id) ?? []),
    [layout],
  )

  // P3 review fix (HIGH): when layout swaps and the stored selection no longer
  // maps to any known neuron, clear it so the URL doesn't keep a dead ?focus=.
  useEffect(() => {
    if (!layout) return
    if (selectedId && !knownIds.has(selectedId)) {
      clear()
    }
  }, [layout, selectedId, knownIds, clear])

  const applyFocus = useCallback(
    (id: string) => {
      setSelected(id)
    },
    [setSelected],
  )

  useFocusDeepLink({ knownIds, selectedId, onApply: applyFocus })
  useKeyboardNav({
    layout: layout ?? EMPTY_LAYOUT,
    selectedId,
    hoveredId,
    onSelect: setSelected,
  })

  const handleCanvasClick = useCallback(
    (n: PositionedNeuron) => setSelected(n.id),
    [setSelected],
  )

  const handleClose = useCallback(() => clear(), [clear])

  return (
    <div className="flex h-[calc(100vh-3.5rem)] flex-col gap-4 p-4">
      <PageHeader
        t={t}
        isPro
        layout={layout}
        totalNeurons={totalNeurons}
        totalSynapses={totalSynapses}
        onModeChange={(next) => {
          if (next === "2d") {
            const params = new URLSearchParams(searchParams)
            const focus = searchParams.get("focus")
            if (focus) params.set("focus", focus)
            else params.delete("focus")
            const query = params.toString()
            navigate(`/graph${query ? `?${query}` : ""}`)
            return
          }
          onModeChange(next)
        }}
        onRequestRender={requestRender}
        getCanvasEl={getCanvasEl}
      />

      <CommunityChips captions={captions} activeId={activeCaption?.id ?? null} onSelect={setGroup} />

      <ColorModeBar
        neurons={colorable}
        mode={colorMode}
        asOfMs={asOfMs}
        onMode={setColorMode}
        onAsOf={setAsOf}
      />

      {replay && trailSteps && trailSteps.length > 0 && (
        <p className="text-sm text-muted-foreground" data-replay-hop={revealedHop}>
          {t("livingBrain.replay")}
        </p>
      )}

      <Card className="relative flex-1 flex flex-col min-h-0 overflow-hidden">
        <CardContent className="flex-1 p-0 min-h-0">
          {isLoading ? (
            <Skeleton className="h-full w-full" />
          ) : layout ? (
            <CanvasErrorBoundary
              fallback={
                <div className="flex h-full items-center justify-center">
                  <p className="text-sm text-muted-foreground">
                    {t("livingBrain.webglUnavailable")}
                  </p>
                </div>
              }
            >
              {/*
                P3 review fix (MEDIUM): onPointerLeave on the canvas wrapper
                clears hover state as a belt-and-braces over r3f's
                onPointerOut — which sometimes misses when the pointer exits
                to DOM chrome quickly.
              */}
              <div
                ref={canvasWrapperRef}
                className="h-full w-full"
                onPointerLeave={() => setHovered(null)}
              >
                <BrainCanvas
                  layout={displayLayout ?? layout}
                  onNodeClick={handleCanvasClick}
                  reducedMotion={reducedMotion}
                  showBrainShell={brainShell}
                  autoRotate={effects}
                  getPulses={getPulses}
                  pulseDurationMs={pulseDurationMs}
                  pulseKickTick={kickTick}
                  onRegisterRenderer={registerRenderer}
                  trail={trail}
                  revealedHop={revealedHop}
                  captions={placedCaptions}
                />
              </div>
              <div className="pointer-events-none absolute inset-0">
                <NodeDetailPanel
                  layout={layout}
                  selected={selected}
                  onClose={handleClose}
                  onSelectNeighbor={setSelected}
                />
                <StatsBar
                  neurons={layout.neurons.length}
                  neuronTotal={totalNeurons}
                  synapses={layout.edges.length}
                  synapseTotal={totalSynapses}
                />
              </div>
            </CanvasErrorBoundary>
          ) : (
            <div className="flex h-full items-center justify-center">
              <div className="space-y-2 text-center">
                <p className="text-sm text-muted-foreground">
                  {t("livingBrain.empty")}
                </p>
                <DocsLink topic="quickstart">{t("help.emptyFirstMemory")}</DocsLink>
              </div>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  )
}

function PageHeader({
  t,
  isPro,
  layout,
  totalNeurons,
  totalSynapses,
  onModeChange,
  onRequestRender,
  getCanvasEl,
}: {
  t: (k: string, opts?: Record<string, unknown>) => string
  isPro: boolean
  layout: BrainLayout | null
  totalNeurons?: number
  totalSynapses?: number
  onModeChange: (m: GraphMode) => void
  onRequestRender: (() => void) | null
  getCanvasEl: (() => HTMLCanvasElement | null) | null
}) {
  return (
    <div className="flex shrink-0 flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
      <div>
        <h1 className="font-display text-2xl font-bold">
          {t("livingBrain.title")}
        </h1>
        <p className="text-sm text-muted-foreground">
          {t("livingBrain.subtitle")}
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {layout && (
          <span className="w-full font-mono text-sm text-muted-foreground sm:w-auto">
            {t("graph.nodesCount", {
              nodes: layout.neurons.length.toLocaleString(),
              nodeTotal: (totalNeurons ?? layout.neurons.length).toLocaleString(),
              edges: layout.edges.length.toLocaleString(),
              edgeTotal: (totalSynapses ?? layout.edges.length).toLocaleString(),
            })}
          </span>
        )}
        {isPro && getCanvasEl && (
          <>
            <ShareBrain
              getCanvasEl={getCanvasEl}
              onRequestRender={onRequestRender}
            />
            <SettingsDrawer />
          </>
        )}
        <ModeToggle mode="3d" onChange={onModeChange} />
      </div>
    </div>
  )
}

function ProUpsellCard() {
  const { t } = useTranslation()
  return (
    <Card className="flex flex-1 items-center justify-center">
      <CardContent className="flex max-w-xl flex-col items-center gap-4 p-8 text-center">
        <Badge variant="default" className="px-3 py-1 text-xs uppercase">
          <LockSimple className="mr-1 h-3 w-3" /> {t("livingBrain.upsell.badge")}
        </Badge>
        <h2 className="font-display text-2xl font-bold">
          {t("livingBrain.upsell.title")}
        </h2>
        <p className="text-sm text-muted-foreground">
          {t("livingBrain.upsell.body")}
        </p>
        <Button onClick={openUpgradeModal} size="lg">
          {t("livingBrain.upsell.cta")}
        </Button>
      </CardContent>
    </Card>
  )
}
