import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

const FRAME = "Accident--Town12_Rep0_1000_route0--0000";
const PAGES = ["/", "/explore", `/frame/${FRAME}?method=apt&rho=0.5&path=1`, `/compare/${FRAME}`, `/lab/${FRAME}?op=NEGATE`, `/lab/${FRAME}?op=DARK`, "/results", "/results?data=demo", "/about"];

for (const theme of ["light", "dark"]) {
  for (const url of PAGES) {
    test(`WCAG AA: ${url} (${theme})`, async ({ page }) => {
      await page.addInitScript((t) => localStorage.setItem("theme", t), theme);
      await page.goto(url);
      await page.waitForLoadState("networkidle");
      await expect(page.locator(".skeleton")).toHaveCount(0);
      const { violations } = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa", "wcag22aa"]).analyze();
      expect(violations.flatMap((v) => v.nodes.map((n) => `${v.id}: ${n.target} ${n.failureSummary}`))).toEqual([]);
    });
  }
}

for (const width of [360, 768, 1280]) {
  test(`nothing scrolls sideways at ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 720 });
    for (const url of PAGES) {
      await page.goto(url);
      await page.waitForLoadState("networkidle");
      expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), url).toBeLessThanOrEqual(0);
    }
  });
}

test("reduced motion: the hero scene stands still", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/");
  await page.waitForLoadState("networkidle");
  await page.waitForTimeout(500);
  const shot = () => page.locator("canvas").first().evaluate((c) => (c as HTMLCanvasElement).toDataURL());
  const first = await shot();
  await page.waitForTimeout(600);
  expect(await shot()).toBe(first);
});
