import { test, expect } from "@playwright/test"

const DOCS = "https://neuralmemory.theio.vn"

test.describe("Help & docs entry points", () => {
  test("help menu lists docs links on the live docs domain", async ({ page }) => {
    await page.goto("/")
    const button = page.getByTestId("help-menu-button")
    await button.click()
    const menu = page.getByRole("menu")
    await expect(menu).toBeVisible()

    const links = menu.locator("a[role='menuitem']")
    const count = await links.count()
    expect(count).toBeGreaterThanOrEqual(6)
    for (let i = 0; i < count; i++) {
      const href = (await links.nth(i).getAttribute("href")) ?? ""
      expect(href.startsWith(DOCS) || href.startsWith("https://github.com/nhadaututtheky/neural-memory")).toBe(true)
      expect(href).not.toContain("github.io")
      if (href.startsWith(DOCS)) expect(href).toContain("utm_source=dashboard")
    }

    // Escape closes the menu and returns focus to the button
    await page.keyboard.press("Escape")
    await expect(menu).toBeHidden()
    await expect(button).toBeFocused()
  })

  test("free users see one Pro entry pointing at the Pro page", async ({ page }) => {
    await page.goto("/")
    // The TopBar shows "Get Pro" only once the backend reports a free tier
    const upgrade = page.getByTestId("topbar-upgrade")
    await upgrade.waitFor({ timeout: 5000 }).catch(() => {})
    test.skip(!(await upgrade.isVisible()), "needs a free-tier backend")
    await page.getByTestId("help-menu-button").click()
    const pro = page.getByTestId("help-menu-pro")
    await expect(pro).toHaveAttribute("href", /\/landing\/pro-landing\.html\?utm_source=dashboard/)
  })

  test("command palette has a Docs group", async ({ page }) => {
    await page.goto("/")
    await page.getByRole("button", { name: /search pages/i }).click()
    await page.keyboard.type("FAQ")
    await expect(page.getByRole("option", { name: /FAQ/ }).first()).toBeVisible()
  })
})
