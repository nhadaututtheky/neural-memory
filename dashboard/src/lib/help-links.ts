import type { DocsKey } from "@/lib/docs-links"

/**
 * The docs entries offered by the Help menu and the command palette.
 * `labelKey` / `hintKey` are i18n keys under `help.*`.
 */
export interface HelpEntry {
  key: DocsKey
  labelKey: string
  hintKey: string
}

export const HELP_ENTRIES: readonly HelpEntry[] = [
  { key: "quickstart", labelKey: "help.quickstart", hintKey: "help.quickstartHint" },
  { key: "concepts", labelKey: "help.guide", hintKey: "help.guideHint" },
  { key: "faq", labelKey: "help.faq", hintKey: "help.faqHint" },
  { key: "troubleshooting", labelKey: "help.troubleshooting", hintKey: "help.troubleshootingHint" },
  { key: "mcpTools", labelKey: "help.mcpTools", hintKey: "help.mcpToolsHint" },
  { key: "changelog", labelKey: "help.changelog", hintKey: "help.changelogHint" },
] as const
