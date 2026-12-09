import { Link } from "react-router-dom"
import { useTranslation } from "react-i18next"
import { useNeuronDetail } from "@/api/hooks/useDashboard"
import { Badge } from "@/components/ui/badge"
import { Skeleton } from "@/components/ui/skeleton"
import { QueryNotice } from "@/components/common/QueryNotice"
import { RecallVerdict } from "./RecallVerdict"

export function MemoryDetail({
  neuronId,
  onSelect,
}: {
  neuronId: string
  onSelect?: (id: string) => void
}) {
  const { t } = useTranslation()
  const detail = useNeuronDetail(neuronId)

  if (detail.isLoading) {
    return <Skeleton className="h-28 w-full" />
  }

  if (detail.isError) {
    return (
      <QueryNotice
        isError
        error={detail.error}
        onRetry={() => {
          void detail.refetch()
        }}
      />
    )
  }

  const data = detail.data
  if (!data) return null
  const memory = data.memory

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <Badge variant="secondary">{data.type || t("common.none")}</Badge>
        {memory?.tier && <Badge variant="outline">{t("memory.tier", { tier: memory.tier })}</Badge>}
        {memory?.trust_score != null && (
          <Badge variant="outline">
            {t("memory.trust", { score: Math.round(memory.trust_score * 100) })}
          </Badge>
        )}
        {memory?.project_name && (
          <Badge variant="outline">{memory.project_name}</Badge>
        )}
      </div>
      <p className="text-base leading-relaxed">{data.content || t("memory.noContent")}</p>
      {memory?.provenance && (
        <p className="text-sm text-muted-foreground">
          {t("memory.provenance", {
            source: memory.provenance.source || t("common.none"),
            confidence: memory.provenance.confidence || t("common.none"),
            verified: memory.provenance.verified ? t("common.yes") : t("common.no"),
          })}
        </p>
      )}
      {memory?.tags && memory.tags.length > 0 && (
        <p className="text-sm text-muted-foreground">
          {t("memory.tags", { tags: memory.tags.join(", ") })}
        </p>
      )}
      <p className="font-mono text-sm text-muted-foreground">{data.id}</p>
      <RecallVerdict neuronId={data.id} />
      {data.neighbors.length > 0 && (
        <div>
          <p className="mb-2 text-sm font-medium">{t("memory.neighbors")}</p>
          <ul className="space-y-1">
            {data.neighbors.map((neighbor) => (
              <li key={`${neighbor.id}-${neighbor.synapse_type}`}>
                <button
                  type="button"
                  className="flex w-full items-start gap-2 rounded-md px-2 py-1.5 text-left hover:bg-accent"
                  onClick={() => onSelect?.(neighbor.id)}
                >
                  <Badge variant="outline" className="mt-0.5 shrink-0">
                    {neighbor.synapse_type}
                  </Badge>
                  <span className="text-sm">
                    {neighbor.content || neighbor.id.slice(0, 12)}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
      <Link
        to={`/graph?focus=${encodeURIComponent(data.id)}`}
        className="inline-flex text-sm font-medium text-primary underline-offset-4 hover:underline"
      >
        {t("memory.openInGraph")}
      </Link>
    </div>
  )
}
