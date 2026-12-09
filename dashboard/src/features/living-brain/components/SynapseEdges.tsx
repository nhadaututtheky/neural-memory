import { useMemo, useEffect, useRef } from "react"
import { useThree } from "@react-three/fiber"
import * as THREE from "three"
import type { BrainLayout } from "../engine/types"
import { useLivingBrainStore } from "../stores/livingBrainStore"

interface SynapseEdgesProps {
  layout: BrainLayout
  trail?: ReadonlyMap<string, number> | null
  revealedHop?: number
}

const BASE_R = 0x8a / 255
const BASE_G = 0x9e / 255
const BASE_B = 0xd0 / 255
const HIGHLIGHT_R = 0xe2 / 255
const HIGHLIGHT_G = 0xd0 / 255
const HIGHLIGHT_B = 0xff / 255
const TRAIL_R = 0.45
const TRAIL_G = 0.92
const TRAIL_B = 0.84
const DIM_R = 0x2a / 255
const DIM_G = 0x30 / 255
const DIM_B = 0x42 / 255

export function SynapseEdges({ layout, trail = null, revealedHop = 0 }: SynapseEdgesProps) {
  const geomRef = useRef<THREE.BufferGeometry>(null)
  const invalidate = useThree((s) => s.invalidate)
  const selectedId = useLivingBrainStore((s) => s.selectedId)

  const drawable = useMemo(
    () =>
      layout.edges.filter((edge) => {
        const a = layout.neurons[edge.sourceIdx]
        const b = layout.neurons[edge.targetIdx]
        return a?.visible !== false && b?.visible !== false
      }),
    [layout],
  )

  const positions = useMemo(() => {
    const buf = new Float32Array(drawable.length * 2 * 3)
    for (let i = 0; i < drawable.length; i++) {
      const e = drawable[i]
      const a = layout.neurons[e.sourceIdx]
      const b = layout.neurons[e.targetIdx]
      const offset = i * 6
      buf[offset] = a.x
      buf[offset + 1] = a.y
      buf[offset + 2] = a.z
      buf[offset + 3] = b.x
      buf[offset + 4] = b.y
      buf[offset + 5] = b.z
    }
    return buf
  }, [drawable, layout.neurons])

  useEffect(() => {
    const g = geomRef.current
    if (!g) return
    const colors = new Float32Array(drawable.length * 6)
    const neighborIds = selectedId ? new Set(layout.neighbors.get(selectedId) ?? []) : null
    for (let i = 0; i < drawable.length; i++) {
      const e = drawable[i]
      const a = layout.neurons[e.sourceIdx]
      const b = layout.neurons[e.targetIdx]
      let r = BASE_R
      let gc = BASE_G
      let bc = BASE_B
      if (trail && trail.size > 0) {
        const sourceHop = trail.get(a.id)
        const targetHop = trail.get(b.id)
        const shown =
          sourceHop !== undefined &&
          targetHop !== undefined &&
          sourceHop <= revealedHop &&
          targetHop <= revealedHop &&
          Math.abs(sourceHop - targetHop) === 1
        if (shown) {
          r = TRAIL_R
          gc = TRAIL_G
          bc = TRAIL_B
        } else {
          r = DIM_R
          gc = DIM_G
          bc = DIM_B
        }
      } else if (selectedId) {
        const inContext =
          a.id === selectedId ||
          b.id === selectedId ||
          (neighborIds?.has(a.id) === true && neighborIds.has(b.id))
        if (inContext) {
          r = HIGHLIGHT_R
          gc = HIGHLIGHT_G
          bc = HIGHLIGHT_B
        } else {
          r = DIM_R
          gc = DIM_G
          bc = DIM_B
        }
      }
      const off = i * 6
      colors[off] = r
      colors[off + 1] = gc
      colors[off + 2] = bc
      colors[off + 3] = r
      colors[off + 4] = gc
      colors[off + 5] = bc
    }
    g.setAttribute("position", new THREE.BufferAttribute(positions, 3))
    const colorAttr = new THREE.BufferAttribute(colors, 3)
    g.setAttribute("color", colorAttr)
    g.attributes.position.needsUpdate = true
    colorAttr.needsUpdate = true
    g.computeBoundingSphere()
    invalidate()
  }, [positions, drawable, layout.neurons, layout.neighbors, invalidate, selectedId, trail, revealedHop])

  if (layout.edges.length === 0) return null

  return (
    // key on layout identity so THREE disposes the old BufferGeometry (including
    // its position + color attributes) when the graph data swaps — r3f's
    // reconciler handles the dispose call on unmount.
    <lineSegments
      key={layout.edges.length}
      frustumCulled={false}
      raycast={() => null}
      renderOrder={2}
    >
      <bufferGeometry ref={geomRef} />
      <lineBasicMaterial
        vertexColors
        transparent
        opacity={trail && trail.size > 0 ? 0.95 : selectedId ? 0.55 : 0.22}
        depthWrite={false}
      />
    </lineSegments>
  )
}
