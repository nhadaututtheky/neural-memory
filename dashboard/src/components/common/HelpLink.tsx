import type { ReactNode } from "react"
import { useTranslation } from "react-i18next"
import { Question, ArrowRight } from "@phosphor-icons/react"
import { docsUrl } from "@/lib/docs-links"
import type { DocsKey } from "@/lib/docs-links"
import { cn } from "@/lib/utils"

interface HelpLinkProps {
  /** Docs page this "?" opens. */
  topic: DocsKey
  /** What the page explains, e.g. "Brain health" — used in the accessible name. */
  label: string
  className?: string
}

/** Small "?" next to a page title that opens the matching guide. */
export function HelpLink({ topic, label, className }: HelpLinkProps) {
  const { t } = useTranslation()
  const name = t("help.learnAbout", { topic: label })
  return (
    <a
      href={docsUrl(topic, "page-help")}
      target="_blank"
      rel="noopener noreferrer"
      aria-label={name}
      title={name}
      className={cn(
        "inline-flex size-6 shrink-0 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
        className,
      )}
    >
      <Question className="size-4" aria-hidden="true" />
    </a>
  )
}

interface DocsLinkProps {
  topic: DocsKey
  campaign?: string
  children: ReactNode
  className?: string
}

/** Inline text link to a docs page (used under empty states). */
export function DocsLink({ topic, campaign = "empty-state", children, className }: DocsLinkProps) {
  return (
    <a
      href={docsUrl(topic, campaign)}
      target="_blank"
      rel="noopener noreferrer"
      className={cn(
        "inline-flex items-center gap-1 text-sm font-medium text-primary underline-offset-4 hover:underline",
        className,
      )}
    >
      {children}
      <ArrowRight className="size-3.5" aria-hidden="true" />
    </a>
  )
}
