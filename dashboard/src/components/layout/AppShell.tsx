import { useEffect } from "react"
import { Outlet, useLocation } from "react-router-dom"
import { Sidebar } from "./Sidebar"
import { TopBar } from "./TopBar"
import { useLayoutStore } from "@/stores/useLayoutStore"
import { useMediaQuery } from "@/lib/use-media-query"
import { cn } from "@/lib/utils"
import { UpgradeModal } from "@/components/common/UpgradeModal"
import { useTranslation } from "react-i18next"

export function AppShell() {
  const { t } = useTranslation()
  const sidebarOpen = useLayoutStore((s) => s.sidebarOpen)
  const navOpen = useLayoutStore((s) => s.navOpen)
  const setNavOpen = useLayoutStore((s) => s.setNavOpen)
  const narrow = useMediaQuery("(max-width: 767px)")
  const location = useLocation()

  useEffect(() => {
    setNavOpen(false)
  }, [location.pathname, setNavOpen])

  return (
    <div className="h-screen overflow-hidden bg-background">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-3 focus:z-50 focus:rounded-md focus:bg-card focus:px-3 focus:py-2"
      >
        {t("common.skipToContent")}
      </a>
      <Sidebar />
      {narrow && navOpen && (
        <button
          type="button"
          className="fixed inset-0 z-30 bg-foreground/40"
          aria-label={t("common.closeMenu")}
          onClick={() => setNavOpen(false)}
        />
      )}
      <div
        className={cn(
          "flex h-full flex-col transition-all duration-[250ms]",
          narrow ? "ml-0" : sidebarOpen ? "ml-56" : "ml-16",
        )}
        style={{ transitionTimingFunction: "var(--ease-out)" }}
      >
        <TopBar />
        <main id="main" className="flex-1 overflow-auto">
          <Outlet />
        </main>
      </div>
      <UpgradeModal />
    </div>
  )
}
