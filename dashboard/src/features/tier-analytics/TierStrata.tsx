import { useEffect, useMemo, useState } from "react"
import { X } from "@phosphor-icons/react"
import { useTranslation } from "react-i18next"
import { cn } from "@/lib/utils"

export interface TierRow {
  type: string
  hot: number
  warm: number
  cold: number
  total: number
}

const TIERS = [
  { key: "hot", label: "HOT" },
  { key: "warm", label: "WARM" },
  { key: "cold", label: "COLD" },
] as const

type TierKey = (typeof TIERS)[number]["key"]

/** Subtle vertical gradient per tier so segments feel like heat layers. */
const TIER_GRADIENT: Record<TierKey, string> = {
  hot: "linear-gradient(180deg, #f87171, #ef4444 60%, #dc2626)",
  warm: "linear-gradient(180deg, #fbbf24, #f59e0b 60%, #d97706)",
  cold: "linear-gradient(180deg, #60a5fa, #3b82f6 60%, #2563eb)",
}

function tierHint(row: TierRow): string {
  if (row.total === 0) return ""
  const hotPct = row.hot / row.total
  const coldPct = row.cold / row.total
  if (coldPct >= 0.7) return "Cold-heavy — most of this type rests in long-term storage. Normal for a mature brain."
  if (hotPct >= 0.5) return "Hot-heavy — this type is your active working set right now."
  if (row.warm / row.total >= 0.5) return "Warm-dominant — mid-tier working memory, neither freshly hot nor archived cold."
  return "Balanced across tiers — healthy spread between working and long-term storage."
}

export function TierStrata({ rows }: { rows: TierRow[] }) {
  const { t } = useTranslation()
  const [isolatedTier, setIsolatedTier] = useState<TierKey | null>(null)
  const [hoverTier, setHoverTier] = useState<TierKey | null>(null)
  const [hoverSeg, setHoverSeg] = useState<{
    type: string
    tier: TierKey
    count: number
    pct: number
  } | null>(null)
  const [selected, setSelected] = useState<string | null>(null)
  const [mounted, setMounted] = useState(false)

  useEffect(() => {
    const id = requestAnimationFrame(() => setMounted(true))
    return () => cancelAnimationFrame(id)
  }, [])

  const sorted = useMemo(
    () => rows.filter((r) => r.total > 0).sort((a, b) => b.total - a.total),
    [rows],
  )

  const totals = useMemo(() => {
    const acc: Record<TierKey, number> = { hot: 0, warm: 0, cold: 0 }
    for (const row of sorted) {
      acc.hot += row.hot
      acc.warm += row.warm
      acc.cold += row.cold
    }
    return acc
  }, [sorted])

  const grand = totals.hot + totals.warm + totals.cold
  const activeTier = isolatedTier ?? hoverTier
  const selectedRow = selected ? sorted.find((r) => r.type === selected) : undefined

  return (
    <div>
      {/* Tier legend chips — click to isolate one temperature layer */}
      <div className="mb-3 flex flex-wrap items-center gap-2">
        {TIERS.map((tier) => {
          const pct = grand > 0 ? Math.round((totals[tier.key] / grand) * 100) : 0
          const isIsolated = isolatedTier === tier.key
          return (
            <button
              key={tier.key}
              type="button"
              aria-pressed={isIsolated}
              onClick={() => setIsolatedTier(isIsolated ? null : tier.key)}
              onMouseEnter={() => setHoverTier(tier.key)}
              onMouseLeave={() => setHoverTier(null)}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition hover:bg-muted/70 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary",
                isIsolated ? "border-primary bg-primary/10" : "border-border",
              )}
            >
              <span
                className="size-2.5 rounded-full"
                style={{ background: TIER_GRADIENT[tier.key] }}
                aria-hidden="true"
              />
              {tier.label}
              <span className="font-mono tabular-nums">{totals[tier.key]}</span>
              <span className="text-muted-foreground tabular-nums">({pct}%)</span>
            </button>
          )
        })}
        <span className="ml-auto hidden text-xs text-muted-foreground sm:block">
          {t("tierAnalytics.strataHint", "Hover a layer · click a type to inspect")}
        </span>
      </div>

      {/* One heat-strata ribbon per memory type */}
      <div className="space-y-1">
        {sorted.map((row) => {
          const isDimmed = selected !== null && selected !== row.type
          const ariaLabel = `${row.type}: ${row.total} memories — ` +
            TIERS.map((tier) => `${tier.label} ${row[tier.key]}`).join(", ")
          return (
            <button
              key={row.type}
              type="button"
              aria-label={ariaLabel}
              aria-pressed={selected === row.type}
              onClick={() => setSelected(selected === row.type ? null : row.type)}
              onMouseLeave={() => {
                setHoverTier(null)
                setHoverSeg(null)
              }}
              className={cn(
                "flex w-full items-center gap-3 rounded-lg px-2 py-1.5 text-left transition-opacity duration-200 hover:bg-muted/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary motion-reduce:transition-none",
                isDimmed && "opacity-35",
              )}
            >
              <span className="w-24 shrink-0 truncate text-sm font-medium capitalize">
                {row.type}
              </span>
              <span className="flex h-7 flex-1 overflow-hidden rounded-md bg-muted/70 shadow-inner">
                {TIERS.map((tier) => {
                  const count = row[tier.key]
                  if (count === 0) return null
                  const pct = (count / row.total) * 100
                  const segDimmed = activeTier !== null && activeTier !== tier.key
                  return (
                    <span
                      key={tier.key}
                      onMouseEnter={() => {
                        setHoverTier(tier.key)
                        setHoverSeg({ type: row.type, tier: tier.key, count, pct })
                      }}
                      className="flex h-full items-center justify-center overflow-hidden text-[11px] font-semibold whitespace-nowrap text-white transition-all duration-500 motion-reduce:transition-none"
                      style={{
                        width: mounted ? `${pct}%` : "0%",
                        minWidth: 0,
                        background: TIER_GRADIENT[tier.key],
                        opacity: segDimmed ? 0.22 : 1,
                        boxShadow:
                          tier.key === "hot" && !segDimmed
                            ? "inset 0 1px 0 rgba(255,255,255,0.25), 0 0 14px rgba(239,68,68,0.35)"
                            : "inset 0 1px 0 rgba(255,255,255,0.15)",
                      }}
                    >
                      {pct >= 12 ? count : pct >= 8 ? `${Math.round(pct)}%` : ""}
                    </span>
                  )
                })}
              </span>
              <span className="w-10 shrink-0 text-right font-mono text-sm tabular-nums text-muted-foreground">
                {row.total}
              </span>
            </button>
          )
        })}
      </div>

      {/* Readout: hovered segment, or the selected type's detail */}
      <div className="mt-4 flex min-h-12 items-start justify-between gap-3 rounded-lg border bg-muted/40 px-3 py-2.5 text-sm">
        {selectedRow ? (
          <div>
            <span className="font-semibold capitalize">{selectedRow.type}</span>
            <span className="text-muted-foreground">
              {" "}
              · {selectedRow.total} memories ({TIERS.map((tier) => `${tier.label} ${selectedRow[tier.key]}`).join(" · ")})
            </span>
            <p className="mt-0.5 text-muted-foreground">{tierHint(selectedRow)}</p>
          </div>
        ) : hoverSeg ? (
          <p>
            <span className="font-semibold capitalize">{hoverSeg.type}</span>
            <span className="text-muted-foreground">
              {" "}
              · {TIERS.find((tier) => tier.key === hoverSeg.tier)?.label} — {hoverSeg.count}{" "}
              ({Math.round(hoverSeg.pct)}%)
            </span>
          </p>
        ) : (
          <p className="text-muted-foreground">
            {t(
              "tierAnalytics.strataReadout",
              "Each ribbon is a memory type, layered hot → warm → cold. Hover to isolate a layer.",
            )}
          </p>
        )}
        {selectedRow && (
          <button
            type="button"
            aria-label={t("tierAnalytics.clearSelection", "Clear selection")}
            onClick={() => setSelected(null)}
            className="shrink-0 rounded p-1 text-muted-foreground transition hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary"
          >
            <X className="size-4" aria-hidden="true" />
          </button>
        )}
      </div>
    </div>
  )
}
