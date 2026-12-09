import { SidebarSimple, Sun, Moon, Monitor, Globe, Sparkle } from "@phosphor-icons/react"
import { Button } from "@/components/ui/button"
import { useLayoutStore } from "@/stores/useLayoutStore"
import { useStats, useHealthCheck, useLicense, useSwitchBrain } from "@/api/hooks/useDashboard"
import { Badge } from "@/components/ui/badge"
import { useTranslation } from "react-i18next"
import { useMediaQuery } from "@/lib/use-media-query"
import { CommandPalette } from "@/components/common/CommandPalette"
import { HelpMenu } from "@/components/common/HelpMenu"
import { openUpgradeModal } from "@/components/common/UpgradeModal"

const themeIcons = {
  light: Sun,
  dark: Moon,
  system: Monitor,
} as const

const themeKeys = {
  light: "common.lightMode",
  dark: "common.darkMode",
  system: "common.systemTheme",
} as const

export function TopBar() {
  const { sidebarOpen, navOpen, toggleSidebar, setNavOpen, theme, cycleTheme } = useLayoutStore()
  const switchBrain = useSwitchBrain()
  const narrow = useMediaQuery("(max-width: 767px)")
  const { data: stats } = useStats()
  const { data: healthCheck } = useHealthCheck()
  const { data: license } = useLicense()
  const { t, i18n } = useTranslation()

  const ThemeIcon = themeIcons[theme]
  const currentLang = i18n.language?.startsWith("vi") ? "vi" : "en"

  const toggleLanguage = () => {
    const next = currentLang === "vi" ? "en" : "vi"
    i18n.changeLanguage(next)
  }

  return (
    <header className="sticky top-0 z-20 flex h-14 items-center gap-1 overflow-x-auto border-b border-border bg-background/80 px-2 backdrop-blur-sm sm:gap-4 sm:px-4">
      {/* Sidebar toggle */}
      <Button
        variant="ghost"
        size="icon"
        onClick={() => {
          if (narrow) setNavOpen(!navOpen)
          else toggleSidebar()
        }}
        aria-label={
          narrow
            ? navOpen
              ? t("common.closeMenu")
              : t("common.openMenu")
            : sidebarOpen
              ? t("common.collapseSidebar")
              : t("common.expandSidebar")
        }
      >
        {sidebarOpen ? (
          <SidebarSimple className="size-5" weight="bold" />
        ) : (
          <SidebarSimple className="size-5" />
        )}
      </Button>

      {/* Active brain indicator */}
      {stats?.brains && stats.brains.length > 0 && (
        <label className="flex min-w-0 items-center gap-2">
          <span className="hidden text-sm text-muted-foreground sm:inline">{t("common.brain")}</span>
          <select
            aria-label={t("common.switchBrain")}
            className="h-11 max-w-[5.5rem] truncate rounded-lg border border-input bg-background px-2 font-mono text-sm sm:max-w-xs"
            value={stats.active_brain ?? ""}
            onChange={(event) => {
              const name = event.target.value
              if (!name || name === stats.active_brain) return
              switchBrain.mutate(name)
            }}
          >
            {stats.brains.map((brain) => (
              <option key={brain.id} value={brain.name}>
                {brain.name}
              </option>
            ))}
          </select>
        </label>
      )}

      {/* Command palette trigger */}
      <CommandPalette />

      {/* Spacer */}
      <div className="flex-1" />

      {/* Pro: a quiet chip for free users, a plain badge once activated */}
      {license && !license.is_pro && (
        <Button
          variant="outline"
          size="sm"
          onClick={openUpgradeModal}
          className="h-7 gap-1.5 border-primary/30 px-2 text-xs font-medium text-primary hover:bg-primary/10"
          title={t("help.upgradeTitle")}
          aria-label={t("help.upgrade")}
          data-testid="topbar-upgrade"
        >
          <Sparkle className="size-3.5" weight="fill" aria-hidden="true" />
          <span className="hidden sm:inline">{t("help.upgrade")}</span>
        </Button>
      )}
      {license?.is_pro && (
        <Badge variant="secondary" className="gap-1 text-xs" title={t("help.proActive")}>
          <Sparkle className="size-3" weight="fill" aria-hidden="true" />
          {license.tier === "team" ? t("license.team") : t("license.pro")}
        </Badge>
      )}

      {/* Help menu: docs, FAQ, changelog, checklist, Pro */}
      <HelpMenu />

      {/* Language toggle */}
      <Button
        variant="ghost"
        size="sm"
        onClick={toggleLanguage}
        className="gap-1.5 px-2 text-xs font-medium"
        aria-label="Switch language"
      >
        <Globe className="size-3.5" />
        {currentLang === "vi" ? "VI" : "EN"}
      </Button>

      {/* Theme toggle */}
      <Button
        variant="ghost"
        size="icon"
        onClick={cycleTheme}
        aria-label={t(themeKeys[theme])}
        title={t(themeKeys[theme])}
        data-testid="theme-toggle"
      >
        <ThemeIcon className="size-4" />
      </Button>

      {/* Version */}
      {healthCheck?.version && (
        <span className="hidden font-mono text-xs text-muted-foreground md:inline">
          v{healthCheck.version}
        </span>
      )}
    </header>
  )
}
