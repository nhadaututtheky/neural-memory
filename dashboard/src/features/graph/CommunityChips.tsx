import { useTranslation } from "react-i18next"
import type { CommunityCaption } from "./community-captions"

interface CommunityChipsProps {
  captions: readonly CommunityCaption[]
  activeId: string | null
  onSelect: (id: string | null) => void
}

export function CommunityChips({ captions, activeId, onSelect }: CommunityChipsProps) {
  const { t } = useTranslation()
  if (captions.length === 0) return null
  return (
    <div className="flex gap-2 overflow-x-auto pb-1" role="group" aria-label={t("graph.communities")}>
      <button
        type="button"
        aria-pressed={activeId === null}
        onClick={() => onSelect(null)}
        className={`inline-flex h-11 shrink-0 items-center rounded-full border px-3 text-sm sm:h-8 ${
          activeId === null ? "border-primary bg-primary/10" : "border-border"
        }`}
      >
        {t("graph.communityAll")}
      </button>
      {captions.map((caption) => (
        <button
          key={caption.id}
          type="button"
          aria-pressed={activeId === caption.id}
          onClick={() => onSelect(activeId === caption.id ? null : caption.id)}
          className={`inline-flex h-11 shrink-0 items-center gap-2 rounded-full border px-3 text-sm sm:h-8 ${
            activeId === caption.id ? "border-primary bg-primary/10" : "border-border"
          }`}
        >
          <span>{caption.label}</span>
          <span className="font-mono text-muted-foreground">{caption.count}</span>
        </button>
      ))}
      <span className="hidden shrink-0 self-center text-sm text-muted-foreground sm:inline">
        {t("graph.communityHint")}
      </span>
    </div>
  )
}
