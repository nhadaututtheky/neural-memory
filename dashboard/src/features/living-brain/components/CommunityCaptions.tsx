import { Html } from "@react-three/drei"
import { useTranslation } from "react-i18next"

export interface PlacedCaption {
  id: string
  label: string
  x: number
  y: number
  z: number
}

/** Static hint labels. No motion: they sit on the cluster, they do not arrive. */
export function CommunityCaptions({ captions }: { captions: readonly PlacedCaption[] }) {
  const { t } = useTranslation()
  return (
    <>
      {captions.map((caption) => (
        <Html
          key={caption.id}
          position={[caption.x, caption.y, caption.z]}
          center
          sprite
          zIndexRange={[10, 0]}
          style={{ pointerEvents: "none" }}
          className="pointer-events-none"
        >
          <div className="max-w-[12rem] truncate rounded-md border border-border bg-card/90 px-2 py-1 text-sm text-card-foreground shadow-sm">
            <span className="text-muted-foreground">{t("graph.hint")} </span>
            {caption.label}
          </div>
        </Html>
      ))}
    </>
  )
}
