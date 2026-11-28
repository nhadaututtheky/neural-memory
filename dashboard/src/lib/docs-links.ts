/**
 * Every link from the dashboard to the docs site or the Pro page.
 *
 * One list, so a moved page is fixed in one place. The dashboard used to
 * hard-code `nhadaututtheky.github.io/...` in several components; that host
 * only redirects to the current domain, and some of the paths no longer
 * existed. All links carry UTM params so the docs analytics can tell which
 * dashboard entry point people actually use, without the dashboard itself
 * collecting anything.
 */

export const DOCS_BASE_URL = "https://neuralmemory.theio.vn"

/** The existing Pro page. Keep in sync with PRO_LANDING_URL in mcp/sync_handler.py. */
export const PRO_PAGE_PATH = "/landing/pro-landing.html"

export const DOCS_PATHS = {
  home: "/",
  quickstart: "/guides/quickstart-guide/",
  faq: "/FAQ/",
  troubleshooting: "/FAQ/#troubleshooting",
  concepts: "/concepts/how-it-works/",
  neuronsSynapses: "/concepts/neurons-synapses/",
  memoryTypes: "/concepts/memory-types/",
  brainHealth: "/guides/brain-health/",
  embeddingSetup: "/guides/embedding-setup/",
  cloudSync: "/guides/cloud-sync/",
  brainSharing: "/guides/brain-sharing/",
  multiBrain: "/guides/multi-brain-setup/",
  mcpServer: "/guides/mcp-server/",
  mcpTools: "/api/mcp-tools/",
  temporalRecipes: "/guides/temporal-recipes/",
  learningHabits: "/guides/learning-habits/",
  changelog: "/changelog/",
  proQuickstart: "/guides/pro-quickstart/",
  pro: PRO_PAGE_PATH,
} as const

export type DocsKey = keyof typeof DOCS_PATHS

export const GITHUB_ISSUES_URL =
  "https://github.com/nhadaututtheky/neural-memory/issues/new/choose"

/**
 * Absolute URL for a docs page. `campaign` names the entry point
 * (help-menu, empty-state, palette…) and lands in utm_campaign.
 */
export function docsUrl(key: DocsKey, campaign = "help"): string {
  const raw = DOCS_PATHS[key]
  const hashAt = raw.indexOf("#")
  const path = hashAt === -1 ? raw : raw.slice(0, hashAt)
  const hash = hashAt === -1 ? "" : raw.slice(hashAt)
  const params = new URLSearchParams({
    utm_source: "dashboard",
    utm_medium: "app",
    utm_campaign: campaign,
  })
  return `${DOCS_BASE_URL}${path}?${params.toString()}${hash}`
}
