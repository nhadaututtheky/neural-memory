/**
 * Getting-started checklist state (localStorage only — nothing leaves the
 * browser). The Help menu can bring a dismissed checklist back.
 */

export const ONBOARDING_DISMISSED_KEY = "nmem-onboarding-dismissed"
export const ONBOARDING_VISITED_KEY = "nmem-onboarding-read-concepts"
/** Old GuideCard flag: people who dismissed that card stay opted out. */
export const LEGACY_GUIDE_DISMISSED_KEY = "nmem-guide-card-dismissed"

export const ONBOARDING_REOPEN_EVENT = "nmem:onboarding-reopen"

export function readFlag(key: string): boolean {
  try {
    return localStorage.getItem(key) === "1"
  } catch {
    return false
  }
}

export function writeFlag(key: string, value: boolean): void {
  try {
    if (value) localStorage.setItem(key, "1")
    else localStorage.removeItem(key)
  } catch {
    // storage unavailable (private mode) — state just won't persist
  }
}

export function reopenOnboarding(): void {
  writeFlag(ONBOARDING_DISMISSED_KEY, false)
  writeFlag(LEGACY_GUIDE_DISMISSED_KEY, false)
  window.dispatchEvent(new Event(ONBOARDING_REOPEN_EVENT))
}
