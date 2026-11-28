import { useState } from "react"
import { useTranslation } from "react-i18next"
import { Sparkle, X } from "@phosphor-icons/react"
import { useIsPro, useLicense } from "@/api/hooks/useDashboard"
import { docsUrl } from "@/lib/docs-links"
import { readFlag, writeFlag } from "@/lib/onboarding"

interface ProHintProps {
  /** Stable id, used to remember the dismissal. */
  id: string
  /** One sentence: what Pro adds *on this page*. */
  message: string
}

/**
 * One-line, dismissible note shown only to free users, only where a Pro
 * feature applies. Once dismissed it stays gone (localStorage).
 */
export function ProHint({ id, message }: ProHintProps) {
  const isPro = useIsPro()
  const { isLoading } = useLicense()
  const { t } = useTranslation()
  const storageKey = `nmem-pro-hint-${id}`
  const [dismissed, setDismissed] = useState(() => readFlag(storageKey))

  if (isLoading || isPro || dismissed) return null

  return (
    <div
      className="flex items-center gap-3 rounded-lg border border-primary/20 bg-primary/5 px-3 py-2 text-sm"
      data-testid={`pro-hint-${id}`}
    >
      <Sparkle className="size-4 shrink-0 text-primary" weight="fill" aria-hidden="true" />
      <p className="min-w-0 flex-1 text-muted-foreground">
        {message}{" "}
        <a
          href={docsUrl("pro", `pro-hint-${id}`)}
          target="_blank"
          rel="noopener noreferrer"
          className="font-medium text-primary underline-offset-4 hover:underline"
        >
          {t("help.proHintLink")}
        </a>
      </p>
      <button
        type="button"
        onClick={() => {
          writeFlag(storageKey, true)
          setDismissed(true)
        }}
        className="rounded p-1 text-muted-foreground hover:bg-accent hover:text-foreground"
        aria-label={t("help.dismiss")}
      >
        <X className="size-3.5" aria-hidden="true" />
      </button>
    </div>
  )
}
