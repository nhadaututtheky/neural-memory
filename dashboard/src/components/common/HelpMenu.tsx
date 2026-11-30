import { useCallback, useEffect, useRef, useState } from "react"
import type { KeyboardEvent as ReactKeyboardEvent } from "react"
import { useNavigate } from "react-router-dom"
import { useTranslation } from "react-i18next"
import {
  Question,
  ArrowSquareOut,
  Sparkle,
  Bug,
  ListChecks,
} from "@phosphor-icons/react"
import { Button } from "@/components/ui/button"
import { useIsPro } from "@/api/hooks/useDashboard"
import { docsUrl, GITHUB_ISSUES_URL } from "@/lib/docs-links"
import { HELP_ENTRIES } from "@/lib/help-links"
import { reopenOnboarding } from "@/lib/onboarding"

const itemClass =
  "flex w-full items-start gap-3 rounded-md px-3 py-2 text-left text-sm outline-none hover:bg-accent focus-visible:bg-accent"

/**
 * TopBar "?" menu: the docs pages people actually need, the changelog,
 * an issue link, the getting-started checklist, and — for free users only —
 * one quiet line about Pro.
 */
export function HelpMenu() {
  const [open, setOpen] = useState(false)
  const rootRef = useRef<HTMLDivElement>(null)
  const buttonRef = useRef<HTMLButtonElement>(null)
  const menuRef = useRef<HTMLDivElement>(null)
  const isPro = useIsPro()
  const navigate = useNavigate()
  const { t } = useTranslation()

  const close = useCallback((returnFocus = false) => {
    setOpen(false)
    if (returnFocus) buttonRef.current?.focus()
  }, [])

  // Close on outside click
  useEffect(() => {
    if (!open) return
    const onPointerDown = (e: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false)
      }
    }
    document.addEventListener("pointerdown", onPointerDown)
    return () => document.removeEventListener("pointerdown", onPointerDown)
  }, [open])

  // Focus the first item when the menu opens
  useEffect(() => {
    if (open) {
      menuRef.current?.querySelector<HTMLElement>("[role='menuitem']")?.focus()
    }
  }, [open])

  const onMenuKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    const items = Array.from(
      menuRef.current?.querySelectorAll<HTMLElement>("[role='menuitem']") ?? [],
    )
    const index = items.indexOf(document.activeElement as HTMLElement)
    if (e.key === "Escape") {
      e.preventDefault()
      close(true)
    } else if (e.key === "ArrowDown") {
      e.preventDefault()
      items[(index + 1) % items.length]?.focus()
    } else if (e.key === "ArrowUp") {
      e.preventDefault()
      items[(index - 1 + items.length) % items.length]?.focus()
    } else if (e.key === "Home") {
      e.preventDefault()
      items[0]?.focus()
    } else if (e.key === "End") {
      e.preventDefault()
      items[items.length - 1]?.focus()
    } else if (e.key === "Tab") {
      setOpen(false)
    }
  }

  return (
    <div ref={rootRef} className="relative">
      <Button
        ref={buttonRef}
        variant="ghost"
        size="icon"
        aria-label={t("help.menu")}
        title={t("help.menu")}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls="help-menu"
        data-testid="help-menu-button"
        onClick={() => setOpen((v) => !v)}
      >
        <Question className="size-4" />
      </Button>

      {open && (
        <div
          id="help-menu"
          ref={menuRef}
          role="menu"
          aria-label={t("help.menu")}
          onKeyDown={onMenuKeyDown}
          className="absolute right-0 top-full z-50 mt-2 w-80 rounded-xl border border-border bg-popover p-1.5 text-popover-foreground shadow-xl"
        >
          <p className="px-3 pb-1 pt-1.5 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
            {t("help.docs")}
          </p>
          {HELP_ENTRIES.map(({ key, labelKey, hintKey }) => (
            <a
              key={key}
              role="menuitem"
              href={docsUrl(key, "help-menu")}
              target="_blank"
              rel="noopener noreferrer"
              className={itemClass}
              onClick={() => close()}
            >
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-1.5 font-medium">
                  {t(labelKey)}
                  <ArrowSquareOut className="size-3 text-muted-foreground" aria-hidden="true" />
                </span>
                <span className="block text-xs text-muted-foreground">{t(hintKey)}</span>
              </span>
            </a>
          ))}

          <div className="my-1 h-px bg-border" role="separator" />

          <button
            type="button"
            role="menuitem"
            className={itemClass}
            onClick={() => {
              close()
              reopenOnboarding()
              navigate("/")
            }}
          >
            <ListChecks className="mt-0.5 size-4 text-muted-foreground" aria-hidden="true" />
            <span className="font-medium">{t("help.checklist")}</span>
          </button>
          <a
            role="menuitem"
            href={GITHUB_ISSUES_URL}
            target="_blank"
            rel="noopener noreferrer"
            className={itemClass}
            onClick={() => close()}
          >
            <Bug className="mt-0.5 size-4 text-muted-foreground" aria-hidden="true" />
            <span className="font-medium">{t("help.reportIssue")}</span>
          </a>

          <div className="my-1 h-px bg-border" role="separator" />

          {isPro ? (
            <a
              role="menuitem"
              href={docsUrl("proQuickstart", "help-menu")}
              target="_blank"
              rel="noopener noreferrer"
              className={itemClass}
              onClick={() => close()}
            >
              <Sparkle className="mt-0.5 size-4 text-primary" weight="fill" aria-hidden="true" />
              <span className="font-medium">{t("help.proQuickstart")}</span>
            </a>
          ) : (
            <a
              role="menuitem"
              href={docsUrl("pro", "help-menu")}
              target="_blank"
              rel="noopener noreferrer"
              className={itemClass}
              onClick={() => close()}
              data-testid="help-menu-pro"
            >
              <Sparkle className="mt-0.5 size-4 text-primary" weight="fill" aria-hidden="true" />
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-1.5 font-medium">
                  {t("help.pro")}
                  <ArrowSquareOut className="size-3 text-muted-foreground" aria-hidden="true" />
                </span>
                <span className="block text-xs text-muted-foreground">{t("help.proHint")}</span>
              </span>
            </a>
          )}
        </div>
      )}
    </div>
  )
}
