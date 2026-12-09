import { useState } from "react"
import { Link, useNavigate } from "react-router-dom"
import { useTranslation } from "react-i18next"
import { useIsPro, useRecall } from "@/api/hooks/useDashboard"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { QueryNotice } from "@/components/common/QueryNotice"
import { HelpLink } from "@/components/common/HelpLink"
import { saveRecallTrail } from "./recall-trail"

const DEPTHS = [
  { value: "", labelKey: "recall.depthAuto" },
  { value: "0", labelKey: "recall.depthInstant" },
  { value: "1", labelKey: "recall.depthContext" },
  { value: "2", labelKey: "recall.depthHabit" },
  { value: "3", labelKey: "recall.depthDeep" },
] as const

export default function RecallPage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const isPro = useIsPro()
  const recall = useRecall()
  const [query, setQuery] = useState("")
  const [depth, setDepth] = useState("")

  const submit = () => {
    const text = query.trim()
    if (!text || recall.isPending) return
    recall.mutate({
      query: text,
      depth: depth === "" ? undefined : Number(depth),
    })
  }

  const result = recall.data

  return (
    <div className="space-y-6 p-4 sm:p-6">
      <h1 className="inline-flex items-center gap-2">
        {t("recall.title")}
        <HelpLink topic="temporalRecipes" label={t("recall.title")} />
      </h1>
      <p className="max-w-3xl text-base text-muted-foreground">{t("recall.intro")}</p>

      <Card>
        <CardHeader>
          <CardTitle className="text-base">{t("recall.ask")}</CardTitle>
        </CardHeader>
        <CardContent>
          <form
            className="space-y-4"
            onSubmit={(event) => {
              event.preventDefault()
              submit()
            }}
          >
            <div className="space-y-2">
              <label htmlFor="recall-query" className="text-sm font-medium">
                {t("recall.queryLabel")}
              </label>
              <textarea
                id="recall-query"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                rows={3}
                placeholder={t("recall.placeholder")}
                className="w-full rounded-lg border border-input bg-background px-3 py-2 text-base outline-none"
              />
            </div>
            <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
              <div className="space-y-2">
                <label htmlFor="recall-depth" className="text-sm font-medium">
                  {t("recall.depthLabel")}
                </label>
                <select
                  id="recall-depth"
                  value={depth}
                  onChange={(event) => setDepth(event.target.value)}
                  className="block h-11 rounded-lg border border-input bg-background px-3 text-base"
                >
                  {DEPTHS.map((option) => (
                    <option key={option.value} value={option.value}>
                      {t(option.labelKey)}
                    </option>
                  ))}
                </select>
              </div>
              <Button type="submit" disabled={!query.trim() || recall.isPending}>
                {recall.isPending ? t("recall.running") : t("recall.run")}
              </Button>
            </div>
          </form>
        </CardContent>
      </Card>

      <QueryNotice
        isError={recall.isError}
        error={recall.error}
        onRetry={submit}
      />

      {!result && !recall.isPending && !recall.isError && (
        <div className="rounded-lg border border-dashed border-border px-4 py-10 text-center">
          <p className="text-base text-muted-foreground">{t("recall.empty")}</p>
        </div>
      )}

      {recall.isPending && (
        <p className="text-base text-muted-foreground">{t("recall.running")}</p>
      )}

      {result && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle className="text-base">{t("recall.answer")}</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              <p className="text-base leading-relaxed">
                {result.answer || t("recall.noAnswer")}
              </p>
              <div className="flex flex-wrap gap-2 text-sm">
                <Badge variant="secondary">
                  {t("recall.confidence", { value: Math.round(result.confidence * 100) })}
                </Badge>
                <Badge variant="outline">
                  {t("recall.latency", { ms: Math.round(result.latency_ms) })}
                </Badge>
                <Badge variant="outline">
                  {t("recall.activated", { count: result.neurons_activated })}
                </Badge>
              </div>
              <div className="flex flex-wrap gap-2">
                <Button
                  type="button"
                  variant="outline"
                  className="h-11 sm:h-9"
                  disabled={!result.trail?.length}
                  onClick={() => {
                    saveRecallTrail(result.trail ?? [])
                    navigate("/graph?replay=1")
                  }}
                >
                  {t("recall.show")}
                </Button>
                {isPro && (
                  <Button
                    type="button"
                    variant="outline"
                    className="h-11 sm:h-9"
                    disabled={!result.trail?.length}
                    onClick={() => {
                      saveRecallTrail(result.trail ?? [])
                      navigate("/living-brain?replay=1")
                    }}
                  >
                    {t("recall.show3d")}
                  </Button>
                )}
              </div>
              {result.context && (
                <pre className="max-h-64 overflow-auto whitespace-pre-wrap rounded-lg bg-muted/60 p-3 font-mono text-sm">
                  {result.context}
                </pre>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-base">{t("recall.spreading")}</CardTitle>
            </CardHeader>
            <CardContent>
              {result.activated.length === 0 ? (
                <p className="text-sm text-muted-foreground">{t("recall.noActivation")}</p>
              ) : (
                <ul className="space-y-3">
                  {result.activated.map((neuron) => (
                    <li key={neuron.id} className="space-y-1">
                      <div className="flex items-center justify-between gap-3 text-sm">
                        <span className="font-medium">{neuron.type || t("common.none")}</span>
                        <span className="font-mono">{neuron.activation.toFixed(2)}</span>
                      </div>
                      <div className="h-2 overflow-hidden rounded-full bg-muted">
                        <div
                          className="h-full rounded-full bg-primary"
                          style={{ width: `${Math.max(4, Math.round(neuron.activation * 100))}%` }}
                        />
                      </div>
                      <p className="text-sm leading-relaxed">
                        {neuron.content || neuron.id.slice(0, 12)}
                      </p>
                      <Link
                        to={`/graph?focus=${encodeURIComponent(neuron.id)}`}
                        className="text-sm font-medium text-primary underline-offset-4 hover:underline"
                      >
                        {t("memory.openInGraph")}
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  )
}
