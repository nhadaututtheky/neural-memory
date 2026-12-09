import { useTranslation } from "react-i18next"

interface StatsBarProps {
  neurons: number
  neuronTotal: number
  synapses: number
  synapseTotal: number
}

export function StatsBar({ neurons, neuronTotal, synapses, synapseTotal }: StatsBarProps) {
  const { t } = useTranslation()

  return (
    <div
      className="pointer-events-none absolute bottom-3 left-3 flex max-w-[calc(100%-1.5rem)] flex-wrap items-center gap-x-3 gap-y-1 rounded-md border border-border/60 bg-card/90 px-3 py-2 text-sm shadow-sm"
      aria-label={t("livingBrain.stats.label")}
      role="status"
    >
      <Stat
        label={t("livingBrain.stats.neurons")}
        shown={neurons}
        total={neuronTotal}
      />
      <span aria-hidden className="hidden h-3 w-px bg-border/80 sm:block" />
      <Stat
        label={t("livingBrain.stats.synapses")}
        shown={synapses}
        total={synapseTotal}
      />
    </div>
  )
}

function Stat({ label, shown, total }: { label: string; shown: number; total: number }) {
  return (
    <div className="flex items-baseline gap-1.5">
      <span className="font-mono text-sm font-semibold tabular-nums text-foreground">
        {shown.toLocaleString()}
        <span className="font-normal text-muted-foreground">
          {" "}
          / {total.toLocaleString()}
        </span>
      </span>
      <span className="text-sm text-muted-foreground">{label}</span>
    </div>
  )
}
