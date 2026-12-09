import { Button } from "@/components/ui/button"
import { useTranslation } from "react-i18next"

export function QueryNotice({
  isError,
  error,
  onRetry,
}: {
  isError: boolean
  error: unknown
  onRetry?: () => void
}) {
  const { t } = useTranslation()
  if (!isError) return null
  const raw = error instanceof Error ? error.message : ""
  const detail = raw.replace(/\s+/g, " ").slice(0, 240)

  return (
    <div
      role="alert"
      className="rounded-lg border border-destructive/40 bg-destructive/10 p-4"
    >
      <p className="font-medium">{t("common.loadFailed")}</p>
      <p className="mt-1 text-sm text-muted-foreground">
        {t("common.loadFailedHint")}
      </p>
      {detail && (
        <p className="mt-2 break-words font-mono text-sm text-muted-foreground">{detail}</p>
      )}
      {onRetry && (
        <Button className="mt-3" variant="outline" type="button" onClick={onRetry}>
          {t("common.retry")}
        </Button>
      )}
    </div>
  )
}
