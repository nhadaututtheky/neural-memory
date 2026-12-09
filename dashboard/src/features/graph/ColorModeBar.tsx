import { useTranslation } from "react-i18next"
import {
  type ColorMode,
  type ColorableNeuron,
  createdBounds,
  hasTierChoice,
  hasTrustChoice,
  legendEntries,
  visibleAt,
} from "@/lib/graph-appearance"

interface ColorModeBarProps {
  neurons: readonly ColorableNeuron[]
  mode: ColorMode
  asOfMs: number | null
  onMode: (mode: ColorMode) => void
  onAsOf: (ms: number | null) => void
}

const MODES: ColorMode[] = ["type", "tier", "trust"]

function formatWhen(ms: number, span: number): string {
  const date = new Date(ms)
  if (span < 48 * 60 * 60 * 1000) {
    return date.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    })
  }
  return date.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" })
}

export function ColorModeBar({ neurons, mode, asOfMs, onMode, onAsOf }: ColorModeBarProps) {
  const { t } = useTranslation()
  const tierOn = hasTierChoice(neurons)
  const trustOn = hasTrustChoice(neurons)
  const bounds = createdBounds(neurons)
  const cutoff = bounds && asOfMs !== null ? Math.min(Math.max(asOfMs, bounds.min), bounds.max) : null
  const showing = cutoff === null ? neurons.length : neurons.filter((n) => visibleAt(n.created_at, cutoff)).length
  const legend = mode === "type" ? [] : legendEntries(neurons, mode)

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div
          role="group"
          aria-label={t("graph.colorGroup")}
          className="inline-flex flex-wrap rounded-lg border border-border bg-muted/40 p-0.5"
        >
          {MODES.map((item) => {
            const enabled = item === "type" || (item === "tier" ? tierOn : trustOn)
            const pressed = mode === item
            return (
              <button
                key={item}
                type="button"
                aria-pressed={pressed}
                disabled={!enabled}
                title={enabled ? undefined : t(item === "tier" ? "graph.tierUnavailable" : "graph.trustUnavailable")}
                onClick={() => onMode(item)}
                className={`h-11 rounded-md px-3 text-sm sm:h-8 ${
                  pressed ? "bg-primary text-primary-foreground" : "text-foreground hover:bg-accent"
                } disabled:cursor-not-allowed disabled:opacity-40`}
              >
                {t(`graph.color${item[0].toUpperCase()}${item.slice(1)}`)}
              </button>
            )
          })}
        </div>
        {legend.length > 0 && (
          <div className="flex flex-wrap gap-2" aria-label={t("graph.colorLegend")}>
            {legend.map((entry) => (
              <span
                key={entry.key}
                className="inline-flex min-h-11 items-center gap-2 rounded-full border border-border px-3 text-sm sm:min-h-8"
              >
                <span className="size-2 rounded-full" style={{ backgroundColor: entry.color }} />
                {t(`graph.band.${entry.key}`, { defaultValue: entry.key })}
              </span>
            ))}
          </div>
        )}
      </div>
      {bounds && (
        <div className="space-y-1">
          <div className="flex items-baseline justify-between gap-3 text-sm text-muted-foreground">
            <label htmlFor="graph-as-of">{t("graph.asOfLabel")}</label>
            <span className="font-mono">
              {formatWhen(cutoff ?? bounds.max, bounds.max - bounds.min)}
            </span>
          </div>
          <input
            id="graph-as-of"
            type="range"
            min={bounds.min}
            max={bounds.max}
            step={Math.max(1, Math.round((bounds.max - bounds.min) / 120))}
            value={cutoff ?? bounds.max}
            onChange={(event) => {
              const next = Number(event.target.value)
              onAsOf(next >= bounds.max - 1 ? null : next)
            }}
            className="h-11 w-full cursor-pointer accent-[var(--nm-accent)]"
            aria-valuetext={formatWhen(cutoff ?? bounds.max, bounds.max - bounds.min)}
          />
          <p className="text-sm text-muted-foreground">
            {t("graph.asOfCount", { shown: showing.toLocaleString(), loaded: neurons.length.toLocaleString() })}
          </p>
        </div>
      )}
    </div>
  )
}
