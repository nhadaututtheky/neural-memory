import { useEffect, useState } from "react"
import { useTranslation } from "react-i18next"
import { CheckCircle, Circle, X, ArrowSquareOut, Rocket } from "@phosphor-icons/react"
import { Card, CardContent } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { useStats, useToolStats } from "@/api/hooks/useDashboard"
import { docsUrl } from "@/lib/docs-links"
import type { DocsKey } from "@/lib/docs-links"
import {
  LEGACY_GUIDE_DISMISSED_KEY,
  ONBOARDING_DISMISSED_KEY,
  ONBOARDING_REOPEN_EVENT,
  ONBOARDING_VISITED_KEY,
  readFlag,
  writeFlag,
} from "@/lib/onboarding"

/** Brains past this size are clearly set up; don't greet them with a checklist. */
const NEW_USER_THRESHOLD = 50

interface Step {
  id: string
  done: boolean
  topic: DocsKey
  onOpen?: () => void
}

/**
 * Getting-started checklist on the Overview page. Each step is ticked from
 * real data (tool events, stored fibers, recall calls) except the last one,
 * which is ticked when the guide is opened. Shown to new brains only; the
 * Help menu can bring it back.
 */
export default function OnboardingChecklist() {
  const { t } = useTranslation()
  const { data: stats, isLoading } = useStats()
  const { data: toolStats } = useToolStats(30)
  const [dismissed, setDismissed] = useState(
    () => readFlag(ONBOARDING_DISMISSED_KEY) || readFlag(LEGACY_GUIDE_DISMISSED_KEY),
  )
  const [forced, setForced] = useState(false)
  const [readGuide, setReadGuide] = useState(() => readFlag(ONBOARDING_VISITED_KEY))

  useEffect(() => {
    const onReopen = () => {
      setDismissed(false)
      setForced(true)
    }
    window.addEventListener(ONBOARDING_REOPEN_EVENT, onReopen)
    return () => window.removeEventListener(ONBOARDING_REOPEN_EVENT, onReopen)
  }, [])

  // Hide while loading to prevent a flash for returning users
  if (isLoading) return null

  const neuronCount = stats?.total_neurons ?? 0
  if (dismissed || (!forced && neuronCount >= NEW_USER_THRESHOLD)) return null

  const totalEvents = toolStats?.summary.total_events ?? 0
  const recalled = (toolStats?.summary.top_tools ?? []).some((tool) =>
    tool.tool_name.includes("recall"),
  )

  const steps: Step[] = [
    { id: "connect", done: totalEvents > 0, topic: "mcpServer" },
    { id: "store", done: (stats?.total_fibers ?? 0) > 0, topic: "quickstart" },
    { id: "recall", done: recalled, topic: "concepts" },
    {
      id: "health",
      done: readGuide,
      topic: "brainHealth",
      onOpen: () => {
        writeFlag(ONBOARDING_VISITED_KEY, true)
        setReadGuide(true)
      },
    },
  ]
  const doneCount = steps.filter((s) => s.done).length
  const allDone = doneCount === steps.length

  const handleDismiss = () => {
    writeFlag(ONBOARDING_DISMISSED_KEY, true)
    setDismissed(true)
    setForced(false)
  }

  return (
    <Card
      className="relative overflow-hidden border-primary/30 bg-gradient-to-r from-primary/5 to-primary/10"
      data-testid="onboarding-checklist"
    >
      <CardContent className="p-4 sm:p-5">
        <div className="flex items-start gap-4">
          <div className="flex size-10 shrink-0 items-center justify-center rounded-lg bg-primary/15">
            <Rocket className="size-5 text-primary" aria-hidden="true" />
          </div>
          <div className="min-w-0 flex-1 pr-6">
            <p className="text-sm font-semibold">
              {allDone ? t("help.onboarding.allDone") : t("help.onboarding.title")}
            </p>
            <p className="text-xs text-muted-foreground">
              {t("help.onboarding.progress", { done: doneCount, total: steps.length })}
            </p>
          </div>
        </div>

        <ol className="mt-3 grid gap-1.5 sm:grid-cols-2">
          {steps.map((step) => (
            <li key={step.id}>
              <a
                href={docsUrl(step.topic, `onboarding-${step.id}`)}
                target="_blank"
                rel="noopener noreferrer"
                onClick={step.onOpen}
                className="group flex items-center gap-2.5 rounded-md px-2 py-1.5 text-sm hover:bg-background/60"
              >
                {step.done ? (
                  <CheckCircle className="size-4 shrink-0 text-primary" weight="fill" aria-hidden="true" />
                ) : (
                  <Circle className="size-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                )}
                <span className={step.done ? "text-muted-foreground line-through" : ""}>
                  {t(`help.onboarding.${step.id}`)}
                </span>
                <span className="sr-only">
                  {step.done ? t("help.onboarding.done") : t("help.onboarding.todo")}
                </span>
                <ArrowSquareOut
                  className="ml-auto size-3.5 shrink-0 text-muted-foreground opacity-0 transition-opacity group-hover:opacity-100"
                  aria-hidden="true"
                />
              </a>
            </li>
          ))}
        </ol>

        <Button
          variant="ghost"
          size="icon"
          className="absolute right-2 top-2 size-7 text-muted-foreground hover:text-foreground"
          onClick={handleDismiss}
          aria-label={t("help.onboarding.dismiss")}
        >
          <X className="size-3.5" aria-hidden="true" />
        </Button>
      </CardContent>
    </Card>
  )
}
