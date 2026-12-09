import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { useNavigate, useSearchParams } from "react-router-dom"
import { Canvas, useThree } from "@react-three/fiber"
import { Html, OrbitControls } from "@react-three/drei"
import { useTranslation } from "react-i18next"
import * as THREE from "three"
import type { GraphNeuron, GraphSynapse } from "@/api/types"
import { ColorModeBar } from "@/features/graph/ColorModeBar"
import { CommunityChips } from "@/features/graph/CommunityChips"
import type { CommunityCaption } from "@/features/graph/community-captions"
import { RecallVerdict } from "@/features/memory/RecallVerdict"
import {
  colorForMode,
  createdBounds,
  readColorMode,
  visibleAt,
  type ColorMode,
} from "@/lib/graph-appearance"
import { Button } from "@/components/ui/button"
import { ShareBrain } from "../components/ShareBrain"
import { ModeToggle, type GraphMode } from "../components/ModeToggle"
import { nearestIndices, placeByTopic, topicOf } from "./place"

const EMPTY_SEGMENTS = new Float32Array()
const PAGE = 2000
const UPLOAD_SLICE = 2000
const SPHERE_CAP = 160
const EDGE_CAP = 400
const BG = "#0a0908"

export interface LodNeuron extends GraphNeuron {
  topic: string | null
}

interface LodStageProps {
  totalNeurons: number
  totalSynapses: number
  onModeChange: (mode: GraphMode) => void
}

function openLayoutWorker(): {
  add: (ids: string[], topics: (string | null)[]) => Promise<Float32Array>
  close: () => void
} | null {
  if (typeof Worker === "undefined") return null
  try {
    const worker = new Worker(new URL("./lod-layout.worker.ts", import.meta.url), { type: "module" })
    let pending: ((positions: Float32Array) => void) | null = null
    worker.onmessage = (event: MessageEvent<{ positions: Float32Array }>) => {
      pending?.(event.data.positions)
      pending = null
    }
    return {
      add: (ids, topics) =>
        new Promise((resolve) => {
          pending = resolve
          worker.postMessage({ ids, topics })
        }),
      close: () => worker.terminate(),
    }
  } catch {
    return null
  }
}

function topicMemberIndices(neurons: readonly LodNeuron[], topic: string, cap: number): number[] {
  const found: number[] = []
  for (let i = 0; i < neurons.length; i++) if (neurons[i].topic === topic) found.push(i)
  if (found.length <= cap) return found
  const step = found.length / cap
  const out: number[] = []
  for (let i = 0; i < cap; i++) out.push(found[Math.floor(i * step)])
  return out
}

function PointCloud({
  positions,
  colors,
  keep,
}: {
  positions: Float32Array
  colors: Float32Array
  keep: Float32Array
}) {
  const invalidate = useThree((s) => s.invalidate)
  const invalidateRef = useRef(invalidate)
  useEffect(() => {
    invalidateRef.current = invalidate
  }, [invalidate])
  const material = useMemo(
    () =>
      new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        vertexColors: false,
        uniforms: {},
        vertexShader: `
          attribute float aKeep;
          attribute vec3 color;
          varying vec3 vColor;
          varying float vKeep;
          void main() {
            vColor = color;
            vKeep = aKeep;
            vec4 mv = modelViewMatrix * vec4(position, 1.0);
            gl_Position = projectionMatrix * mv;
            float px = aKeep < 0.01 ? 0.0 : (aKeep > 0.5 ? 46.0 : 16.0);
            gl_PointSize = px * (1.0 / max(0.2, -mv.z));
          }
        `,
        fragmentShader: `
          varying vec3 vColor;
          varying float vKeep;
          void main() {
            if (vKeep < 0.01) discard;
            vec2 c = gl_PointCoord - vec2(0.5);
            if (dot(c, c) > 0.25) discard;
            gl_FragColor = vec4(vColor, vKeep > 0.5 ? 0.95 : 0.28);
          }
        `,
      }),
    [],
  )
  const chunksRef = useRef<THREE.BufferGeometry[]>([])
  const [chunks, setChunks] = useState<THREE.BufferGeometry[]>([])

  useEffect(() => {
    const count = positions.length / 3
    if (count === 0) return
    let cursor = 0
    let frame = 0
    const step = () => {
      const chunkIndex = Math.floor(cursor / UPLOAD_SLICE)
      if (chunksRef.current.length <= chunkIndex) {
        const geo = new THREE.BufferGeometry()
        geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(UPLOAD_SLICE * 3), 3))
        geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(UPLOAD_SLICE * 3), 3))
        geo.setAttribute("aKeep", new THREE.BufferAttribute(new Float32Array(UPLOAD_SLICE), 1))
        geo.setDrawRange(0, 0)
        chunksRef.current = [...chunksRef.current, geo]
        setChunks(chunksRef.current)
      }
      const geo = chunksRef.current[chunkIndex]
      const local = cursor % UPLOAD_SLICE
      const end = Math.min(count, cursor + UPLOAD_SLICE - local)
      const span = end - cursor
      const positionAttr = geo.getAttribute("position") as THREE.BufferAttribute
      const colorAttr = geo.getAttribute("color") as THREE.BufferAttribute
      const keepAttr = geo.getAttribute("aKeep") as THREE.BufferAttribute
      positionAttr.set(positions.subarray(cursor * 3, end * 3), local * 3)
      positionAttr.addUpdateRange(local * 3, span * 3)
      positionAttr.needsUpdate = true
      colorAttr.set(colors.subarray(cursor * 3, end * 3), local * 3)
      colorAttr.addUpdateRange(local * 3, span * 3)
      colorAttr.needsUpdate = true
      keepAttr.set(keep.subarray(cursor, end), local)
      keepAttr.addUpdateRange(local, span)
      keepAttr.needsUpdate = true
      geo.setDrawRange(0, local + span)
      cursor = end
      invalidateRef.current()
      if (cursor < count) frame = requestAnimationFrame(step)
      else {
        for (let i = chunkIndex + 1; i < chunksRef.current.length; i++) chunksRef.current[i].setDrawRange(0, 0)
      }
    }
    frame = requestAnimationFrame(step)
    return () => cancelAnimationFrame(frame)
  }, [positions, colors, keep])

  useEffect(() => {
    return () => {
      for (const geo of chunksRef.current) geo.dispose()
      material.dispose()
    }
  }, [material])

  return (
    <>
      {chunks.map((geo, index) => (
        <points key={index} geometry={geo} material={material} frustumCulled={false} raycast={() => null} />
      ))}
    </>
  )
}

function FocusSpheres({
  positions,
  colors,
  indices,
}: {
  positions: Float32Array
  colors: Float32Array
  indices: readonly number[]
}) {
  const invalidate = useThree((s) => s.invalidate)
  const mesh = useRef<THREE.InstancedMesh>(null)
  const geometry = useMemo(() => new THREE.SphereGeometry(1, 5, 4), [])
  const dummy = useMemo(() => new THREE.Object3D(), [])
  const color = useMemo(() => new THREE.Color(), [])

  useEffect(() => {
    const current = mesh.current
    if (!current) return
    indices.forEach((neuronIndex, slot) => {
      dummy.position.set(
        positions[neuronIndex * 3],
        positions[neuronIndex * 3 + 1],
        positions[neuronIndex * 3 + 2],
      )
      dummy.scale.setScalar(2.6)
      dummy.updateMatrix()
      current.setMatrixAt(slot, dummy.matrix)
      color.setRGB(colors[neuronIndex * 3], colors[neuronIndex * 3 + 1], colors[neuronIndex * 3 + 2])
      current.setColorAt(slot, color)
    })
    current.count = indices.length
    current.instanceMatrix.needsUpdate = true
    if (current.instanceColor) current.instanceColor.needsUpdate = true
    invalidate()
  }, [positions, colors, indices, dummy, color, invalidate])

  useEffect(() => () => geometry.dispose(), [geometry])

  if (indices.length === 0) return null
  return (
    <instancedMesh
      ref={mesh}
      args={[geometry, undefined, SPHERE_CAP]}
      frustumCulled={false}
      raycast={() => null}
    >
      <meshBasicMaterial toneMapped={false} />
    </instancedMesh>
  )
}

function FocusLines({ segments }: { segments: Float32Array }) {
  const invalidate = useThree((s) => s.invalidate)
  const geometry = useMemo(() => new THREE.BufferGeometry(), [])
  useEffect(() => {
    geometry.setAttribute("position", new THREE.BufferAttribute(segments, 3))
    geometry.computeBoundingSphere()
    invalidate()
  }, [geometry, segments, invalidate])
  useEffect(() => () => geometry.dispose(), [geometry])
  if (segments.length < 6) return null
  return (
    <lineSegments geometry={geometry} frustumCulled={false} raycast={() => null}>
      <lineBasicMaterial color="#5eead4" transparent opacity={0.8} />
    </lineSegments>
  )
}

function Picker({
  positions,
  keep,
  onPick,
}: {
  positions: Float32Array
  keep: Float32Array
  onPick: (index: number) => void
}) {
  const camera = useThree((s) => s.camera)
  const gl = useThree((s) => s.gl)
  useEffect(() => {
    const el = gl.domElement
    const vector = new THREE.Vector3()
    const onPointer = (event: PointerEvent) => {
      const rect = el.getBoundingClientRect()
      const x = event.clientX - rect.left
      const y = event.clientY - rect.top
      let best = -1
      let bestD = 14
      const n = positions.length / 3
      for (let i = 0; i < n; i++) {
        if (keep[i] < 0.01) continue
        vector.set(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2])
        vector.project(camera)
        if (vector.z > 1) continue
        const sx = (vector.x * 0.5 + 0.5) * rect.width
        const sy = (-vector.y * 0.5 + 0.5) * rect.height
        const d = Math.hypot(sx - x, sy - y)
        if (d < bestD) {
          bestD = d
          best = i
        }
      }
      if (best >= 0) onPick(best)
    }
    el.addEventListener("pointerdown", onPointer)
    return () => el.removeEventListener("pointerdown", onPointer)
  }, [camera, gl, positions, keep, onPick])
  return null
}

export function LodStage({ totalNeurons, totalSynapses, onModeChange }: LodStageProps) {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()
  const [neurons, setNeurons] = useState<LodNeuron[]>([])
  const [canvasOn, setCanvasOn] = useState(false)
  const [positions, setPositions] = useState<Float32Array>(() => new Float32Array())
  const [selected, setSelected] = useState<number | null>(null)
  const [edgeState, setEdgeState] = useState<{ key: string; segments: Float32Array }>({
    key: "",
    segments: new Float32Array(),
  })
  const canvasRef = useRef<HTMLDivElement>(null)
  const rendererRef = useRef<(() => void) | null>(null)

  useEffect(() => {
    let cancelled = false
    const collected: LodNeuron[] = []
    const worker = openLayoutWorker()
    const run = async () => {
      for (let offset = 0; offset < totalNeurons && !cancelled; offset += PAGE) {
        const response = await fetch(`/api/graph?limit=${PAGE}&offset=${offset}`)
        if (!response.ok) throw new Error(`graph page ${offset} failed`)
        const data = (await response.json()) as { neurons: GraphNeuron[] }
        if (cancelled) return
        if (data.neurons.length === 0) break
        const pageIds: string[] = []
        const pageTopics: (string | null)[] = []
        for (const neuron of data.neurons) {
          const topic = topicOf(neuron.metadata)
          collected.push({ ...neuron, topic })
          pageIds.push(neuron.id)
          pageTopics.push(topic)
        }
        const placed = worker
          ? await worker.add(pageIds, pageTopics)
          : placeByTopic(
              collected.map((neuron) => neuron.id),
              collected.map((neuron) => neuron.topic),
            )
        if (cancelled) return
        const milestone =
          collected.length <= PAGE ||
          collected.length % 10000 === 0 ||
          offset + PAGE >= totalNeurons
        if (milestone) {
          setNeurons(collected.slice())
          setPositions(placed)
          await new Promise((resolve) => setTimeout(resolve, 0))
        }
      }
    }
    void run()
    return () => {
      cancelled = true
      worker?.close()
    }
  }, [totalNeurons])

  const hasPoints = neurons.length > 0
  useEffect(() => {
    if (!hasPoints) return
    const frame = requestAnimationFrame(() => setCanvasOn(true))
    return () => cancelAnimationFrame(frame)
  }, [hasPoints])

  const requested = readColorMode(searchParams.get("color"))
  const colorMode: ColorMode = requested
  const asOfParam = searchParams.get("asof")
  const asOfMs = asOfParam !== null && Number.isFinite(Number(asOfParam)) ? Number(asOfParam) : null
  const topic = searchParams.get("group")

  const focusIndices = useMemo(() => {
    if (selected !== null && positions.length >= (selected + 1) * 3) {
      return nearestIndices(positions, selected, 48).slice(0, SPHERE_CAP)
    }
    if (topic) return topicMemberIndices(neurons, topic, SPHERE_CAP)
    return []
  }, [selected, topic, positions, neurons])

  const appearance = useMemo(() => {
    const count = neurons.length
    const colors = new Float32Array(count * 3)
    const keep = new Float32Array(count)
    const focus = new Set(focusIndices)
    const rgb = new Map<string, [number, number, number]>()
    const scratch = new THREE.Color()
    const channels = (hex: string, scale: number): [number, number, number] => {
      const key = `${hex}:${scale}`
      const cached = rgb.get(key)
      if (cached) return cached
      scratch.set(hex)
      if (scale !== 1) scratch.multiplyScalar(scale)
      const value: [number, number, number] = [scratch.r, scratch.g, scratch.b]
      rgb.set(key, value)
      return value
    }
    for (let i = 0; i < count; i++) {
      const neuron = neurons[i]
      const shown = visibleAt(neuron.created_at, asOfMs)
      const inTopic = !topic || neuron.topic === topic
      const inFocus = focus.size === 0 || focus.has(i)
      keep[i] = !shown ? 0 : inTopic && inFocus ? 1 : 0.22
      const [r, g, b] = channels(colorForMode(neuron, colorMode), keep[i] < 1 ? 0.45 : 1)
      colors[i * 3] = r
      colors[i * 3 + 1] = g
      colors[i * 3 + 2] = b
    }
    return { colors, keep }
  }, [neurons, colorMode, asOfMs, topic, focusIndices])

  const focusKey = focusIndices.join(",")
  const segments = edgeState.key === focusKey ? edgeState.segments : EMPTY_SEGMENTS
  useEffect(() => {
    if (focusIndices.length === 0) return
    const ids = focusIndices.slice(0, EDGE_CAP).map((index) => neurons[index]?.id).filter(Boolean)
    const controller = new AbortController()
    const run = async () => {
      const response = await fetch("/api/graph/edges", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ neuron_ids: ids }),
        signal: controller.signal,
      })
      if (!response.ok) return
      const data = (await response.json()) as { synapses: GraphSynapse[] }
      const indexOf = new Map(neurons.map((neuron, index) => [neuron.id, index]))
      const xyz: number[] = []
      for (const synapse of data.synapses) {
        const a = indexOf.get(synapse.source_id)
        const b = indexOf.get(synapse.target_id)
        if (a === undefined || b === undefined) continue
        xyz.push(
          positions[a * 3],
          positions[a * 3 + 1],
          positions[a * 3 + 2],
          positions[b * 3],
          positions[b * 3 + 1],
          positions[b * 3 + 2],
        )
      }
      setEdgeState({ key: focusKey, segments: Float32Array.from(xyz) })
    }
    void run()
    return () => controller.abort()
  }, [focusIndices, focusKey, neurons, positions])

  const chips = useMemo<CommunityCaption[]>(() => {
    const counts = new Map<string, number>()
    for (const neuron of neurons) {
      if (!neuron.topic) continue
      counts.set(neuron.topic, (counts.get(neuron.topic) ?? 0) + 1)
    }
    return [...counts.entries()]
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, 8)
      .map(([label, count]) => ({
        id: label,
        label,
        count,
        hubId: label,
        memberIds: [],
      }))
  }, [neurons])

  const captions = useMemo(() => {
    return chips.slice(0, 6).flatMap((chip) => {
      let x = 0
      let y = 0
      let z = 0
      let count = 0
      for (let i = 0; i < neurons.length; i++) {
        if (neurons[i].topic !== chip.label) continue
        x += positions[i * 3] ?? 0
        y += positions[i * 3 + 1] ?? 0
        z += positions[i * 3 + 2] ?? 0
        count += 1
      }
      if (count === 0) return []
      return [{ id: chip.id, label: chip.label, x: x / count, y: y / count + 8, z: z / count }]
    })
  }, [chips, neurons, positions])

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
  const setTopic = useCallback(
    (id: string | null) => {
      setSelected(null)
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

  const selectedNeuron = selected !== null ? neurons[selected] : null
  const colorable = neurons

  return (
    <div className="flex h-[calc(100vh-3.5rem)] flex-col gap-3 p-4">
      <div className="flex shrink-0 flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="font-display text-2xl font-bold">{t("livingBrain.title")}</h1>
          <p className="text-sm text-muted-foreground">{t("livingBrain.lodNote")}</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="w-full font-mono text-sm text-muted-foreground sm:w-auto">
            {topic || selected !== null
              ? t("livingBrain.lodEdges", {
                  nodes: neurons.length.toLocaleString(),
                  nodeTotal: totalNeurons.toLocaleString(),
                  edges: Math.floor(segments.length / 6).toLocaleString(),
                })
              : t("livingBrain.lodWaiting", {
                  nodes: neurons.length.toLocaleString(),
                  nodeTotal: totalNeurons.toLocaleString(),
                  synapseTotal: totalSynapses.toLocaleString(),
                })}
          </span>
          <ShareBrain
            getCanvasEl={() => canvasRef.current?.querySelector("canvas") ?? null}
            onRequestRender={() => rendererRef.current?.()}
          />
          <ModeToggle
            mode="3d"
            onChange={(next) => {
              if (next === "2d") {
                const params = searchParams.toString()
                navigate(`/graph${params ? `?${params}` : ""}`)
                return
              }
              onModeChange(next)
            }}
          />
        </div>
      </div>
      <CommunityChips captions={chips} activeId={topic} onSelect={setTopic} />
      {!topic && selected === null && (
        <p className="text-sm text-muted-foreground">{t("livingBrain.lodPickTopic")}</p>
      )}
      {colorable.length > 0 && createdBounds(colorable) && (
        <ColorModeBar
          neurons={colorable}
          mode={colorMode}
          asOfMs={asOfMs}
          onMode={setColorMode}
          onAsOf={setAsOf}
        />
      )}
      <div
        ref={canvasRef}
        className="relative min-h-0 flex-1 overflow-hidden rounded-lg border border-border"
        data-lod-count={neurons.length}
        data-lod={neurons.length > 0 ? "ready" : "loading"}
      >
        {canvasOn && neurons.length > 0 && (
          <Canvas
            frameloop="demand"
            dpr={1}
            camera={{ position: [0, 24, 280], fov: 60, near: 0.1, far: 2000 }}
            gl={{ antialias: true, powerPreference: "high-performance", preserveDrawingBuffer: true }}
            style={{ background: BG }}
            onCreated={({ gl, scene, camera }) => {
              rendererRef.current = () => gl.render(scene, camera)
            }}
          >
            <color attach="background" args={[BG]} />
            <PointCloud positions={positions} colors={appearance.colors} keep={appearance.keep} />
            <FocusSpheres positions={positions} colors={appearance.colors} indices={focusIndices} />
            <FocusLines segments={segments} />
            {captions.map((caption) => (
              <Caption key={caption.id} caption={caption} />
            ))}
            <Picker
              positions={positions}
              keep={appearance.keep}
              onPick={(index) => setSelected(index)}
            />
            <LodControls />
            <InvalidateOn edits={neurons.length + focusIndices.length + segments.length} />
          </Canvas>
        )}
        {selectedNeuron && (
          <aside className="absolute right-3 top-3 w-[min(100%-1.5rem,22rem)] space-y-2 rounded-lg border border-border bg-card/95 p-3 text-sm shadow-md">
            <p className="text-sm leading-relaxed">{selectedNeuron.content}</p>
            <p className="font-mono text-sm text-muted-foreground">{selectedNeuron.id}</p>
            <RecallVerdict neuronId={selectedNeuron.id} />
            <Button type="button" variant="ghost" className="h-11 sm:h-8" onClick={() => setSelected(null)}>
              {t("common.close")}
            </Button>
          </aside>
        )}
      </div>
    </div>
  )
}

function Caption({ caption }: { caption: { id: string; label: string; x: number; y: number; z: number } }) {
  const { t } = useTranslation()
  return (
    <Html
      position={[caption.x, caption.y, caption.z]}
      center
      sprite
      zIndexRange={[10, 0]}
      style={{ pointerEvents: "none" }}
    >
      <div className="pointer-events-none max-w-[12rem] truncate rounded-md border border-border bg-card/90 px-2 py-1 text-sm text-card-foreground">
        {t("graph.hint")} {caption.label}
      </div>
    </Html>
  )
}

function LodControls() {
  const invalidate = useThree((s) => s.invalidate)
  return (
    <OrbitControls
      enablePan
      enableZoom
      enableRotate
      minDistance={30}
      maxDistance={700}
      onChange={() => invalidate()}
    />
  )
}

function InvalidateOn({ edits }: { edits: number }) {
  const invalidate = useThree((s) => s.invalidate)
  useEffect(() => {
    invalidate()
  }, [edits, invalidate])
  return null
}
