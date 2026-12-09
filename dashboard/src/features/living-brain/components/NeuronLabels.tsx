import { Html } from "@react-three/drei"
import type { BrainLayout } from "../engine/types"
import { useBrainSettings } from "../stores/brainSettingsStore"
import { useLivingBrainStore } from "../stores/livingBrainStore"

const MAX_LABEL = 72

/**
 * Labels for the hovered neuron and the selection only.
 *
 * A label on every node is unreadable at 500 neurons, which is why the old
 * toggle had nothing to draw. These two are the ones the pointer is asking
 * about. No enter animation: hover happens constantly, and motion here would
 * only lag the pointer.
 */
export function NeuronLabels({ layout }: { layout: BrainLayout }) {
  const enabled = useBrainSettings((s) => s.labels)
  const hoveredId = useLivingBrainStore((s) => s.hoveredId)
  const selectedId = useLivingBrainStore((s) => s.selectedId)
  if (!enabled) return null

  const ids = [selectedId, hoveredId].filter(
    (id, index, all): id is string => Boolean(id) && all.indexOf(id) === index,
  )

  return (
    <>
      {ids.map((id) => {
        const index = layout.indexById.get(id)
        if (index === undefined) return null
        const neuron = layout.neurons[index]
        const text =
          neuron.content.length > MAX_LABEL
            ? `${neuron.content.slice(0, MAX_LABEL - 1)}…`
            : neuron.content
        return (
          <Html
            key={id}
            position={[neuron.x, neuron.y + neuron.radius + 1.4, neuron.z]}
            center
            sprite
            zIndexRange={[20, 0]}
            style={{ pointerEvents: "none" }}
            className="pointer-events-none"
          >
            <div className="max-w-[16rem] truncate rounded-md border border-border bg-card px-2 py-1 text-sm text-card-foreground shadow-md">
              {text}
            </div>
          </Html>
        )
      })}
    </>
  )
}
