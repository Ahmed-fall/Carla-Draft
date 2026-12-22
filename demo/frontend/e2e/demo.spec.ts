import { expect, test, type Page } from "@playwright/test";

const FRAME = "Accident--Town12_Rep0_1000_route0--0000";
const live = !!process.env.E2E_API_URL;
const tokens = (page: Page) => page.getByTestId("tokens");
const budget = (page: Page) => page.getByRole("slider", { name: "Token budget" });

let problems: string[];
test.beforeEach(({ page }) => {
  problems = [];
  page.on("pageerror", (e) => problems.push(e.message));
  page.on("console", (m) => m.type() === "error" && problems.push(m.text()));
});
const expectQuiet = () => expect(problems).toEqual([]);

test("explorer, viewer, budget, lab, results", async ({ page }) => {
  await page.goto("/explore");
  await expect(page.getByText("40 frames")).toBeVisible();
  await page.getByLabel("Scenario").selectOption("PedestrianCrossing");
  await expect(page.getByText(/^\d of 40 frames$/)).toBeVisible();
  await page.getByRole("link", { name: /Pedestrian crossing/ }).first().click();

  await expect(page.getByRole("heading", { level: 1, name: "Pedestrian crossing" })).toBeVisible();
  await expect(tokens(page)).toContainText("257");
  await budget(page).press("ArrowLeft");
  await expect(page).toHaveURL(/rho=0\.35/);
  await expect(tokens(page)).toContainText("179");
  await budget(page).press("End");
  await expect(tokens(page)).toContainText("359");
  await page.getByRole("button", { name: "Vanilla" }).click();
  await expect(tokens(page)).toContainText("512");

  await page.getByRole("link", { name: "Intervene" }).click();
  await page.getByRole("button", { name: "Swap speed" }).click();
  await expect(page).toHaveURL(/op=ES_SWAP_SPEED/);
  await expect(page.getByTestId("diff").locator("ins")).toBeVisible();
  await expect(page.getByTestId("drift")).toContainText(" m");

  await page.getByRole("link", { name: "Results", exact: true }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Results" })).toBeVisible();
  await page.getByRole("button", { name: "Demo database" }).click();
  await expect(page.getByRole("heading", { name: /Path drift \(simulated\)/ })).toBeVisible();
  expectQuiet();
});

test("mask blocks land on the right part of the image", async ({ page }) => {
  await page.goto(`/frame/${FRAME}?method=apt&rho=0.5`);
  const mask = page.getByTestId("mask");
  await expect(mask).toBeVisible();
  const stage = (await mask.locator("xpath=ancestor::*[name()='svg']").boundingBox())!;
  const box = async (block: string) => (await mask.locator(`[data-block="${block}"] rect`).first().boundingBox())!;
  const left = await box("0,0,0");
  const right = await box("1,0,0");
  const last = await box("1,7,7");
  expect(Math.abs(left.x - stage.x)).toBeLessThan(1);
  expect(Math.abs(left.y - stage.y)).toBeLessThan(1);
  expect(Math.abs(right.x - (stage.x + stage.width / 2))).toBeLessThan(1);
  expect(Math.abs(right.y - stage.y)).toBeLessThan(1);
  // The grid stops where the crop starts: row 359 of 512.
  expect(Math.abs(last.y + last.height - (stage.y + (stage.height * 359) / 512))).toBeLessThan(1);
  await expect(mask.locator('[data-merged="true"]')).toHaveCount(85); // 512 - 3 x 85 = 257 tokens
});

test("a link restores the whole view", async ({ page }) => {
  await page.goto(`/frame/${FRAME}?method=tome&rho=0.35&crop=0`);
  await expect(page.getByRole("button", { name: "ToMe" })).toHaveAttribute("aria-pressed", "true");
  await expect(budget(page)).toHaveAttribute("aria-valuetext", "ρ 0.35");
  await expect(page.getByRole("button", { name: "Cropped rows" })).toHaveAttribute("aria-pressed", "false");
  await expect(page.getByTestId("mask")).toHaveCount(0); // ToMe has no block map
  await expect(page.getByRole("button", { name: /DriveSPLIT/ })).toBeDisabled();
  expectQuiet();
});

test("compare keeps two to four methods and shares the pointer", async ({ page }) => {
  await page.goto(`/compare/${FRAME}?m=vanilla,random_split,apt&rho=0.35`);
  const columns = page.getByTestId("column");
  await expect(columns).toHaveCount(3);
  await expect(page.getByTestId("mask")).toHaveCount(3);
  await columns.nth(1).getByTestId("mask").hover({ position: { x: 30, y: 20 } });
  await expect(page.getByText(/^This block: /)).toHaveCount(3);
  await page.getByRole("button", { name: "LoFi" }).click();
  await expect(columns).toHaveCount(4);
  await expect(page.getByRole("button", { name: "ToMe" })).toBeDisabled();
  expectQuiet();
});

test("presentation mode walks the six views", async ({ page }) => {
  await page.goto("/explore");
  await expect(page.getByText("40 frames")).toBeVisible();
  await page.keyboard.press("p");
  const html = page.locator("html");
  await expect(html).toHaveClass(/presenting/);
  await expect(page.getByRole("banner")).toBeHidden();
  for (const url of [/\/$/, /\/frame\/.*rho=0\.5/, /\/compare\//, /op=CAM_BLANK/, /op=ES_SWAP_SPEED/, /\/results$/]) {
    await page.keyboard.press("ArrowRight");
    await expect(page).toHaveURL(url);
  }
  await page.keyboard.press("ArrowLeft");
  await expect(page).toHaveURL(/op=ES_SWAP_SPEED/);
  await expect(html).toHaveClass(/idle/, { timeout: 5000 });
  await page.keyboard.press("p");
  await expect(html).not.toHaveClass(/presenting/);
  expectQuiet();
});

test("empty, unknown and simulated states say so", async ({ page }) => {
  await page.goto("/explore?q=zzzz");
  await expect(page.getByRole("heading", { name: "No frame matches those filters" })).toBeVisible();
  await page.getByRole("button", { name: "Clear filters" }).click();
  await expect(page.getByText("40 frames")).toBeVisible();
  await expect(page.getByText("Simulated data.")).toBeVisible();
  await page.goto("/frame/nope--1--2");
  await expect(page.getByRole("heading", { name: "Not in the demo set" })).toBeVisible();
  await page.goto("/nowhere");
  await expect(page.getByRole("link", { name: "Pick a frame" })).toBeVisible();
});

test("falls back to the bundled copy when the API is down", async ({ page }) => {
  test.skip(!live, "needs a build that points at an API");
  await page.route(`${process.env.E2E_API_URL}/**`, (r) => r.abort());
  await page.goto("/explore");
  await expect(page.getByText("The demo API isn’t answering. Showing the bundled copy.")).toBeVisible();
  await expect(page.getByText("40 frames")).toBeVisible();
});

test("reads from the API when there is one", async ({ page }) => {
  test.skip(!live, "needs a live API");
  const hit = page.waitForResponse((r) => r.url().startsWith(process.env.E2E_API_URL!) && r.url().includes("/predictions") && r.ok());
  await page.goto(`/frame/${FRAME}?method=apt&rho=0.5`);
  await hit;
  await expect(tokens(page)).toContainText("257");
  await expect(page.getByText("isn’t answering")).toHaveCount(0);
});

test("the camera and the map play one drive", async ({ page }) => {
  await page.goto("/explore");
  await page.locator('a[href^="/frame/"]').first().click();
  const stage = page.getByTestId("stage");
  const picture = stage.locator("canvas");
  await expect(page.getByTestId("mask")).toBeVisible();
  const map = page.getByRole("img", { name: /^Plan from above/ }).locator("g[transform^=translate]").last();
  const [still, parked] = [await picture.screenshot(), await map.getAttribute("transform")];
  // The button on the map starts both.
  await page.getByRole("button", { name: "Drive it" }).last().click();
  await expect(stage).toHaveAttribute("data-playing", "true");
  await expect(stage).toBeInViewport({ ratio: 0.7 });
  await expect(page.getByTestId("drive-path")).toBeVisible();
  await expect.poll(() => map.getAttribute("transform")).not.toBe(parked);
  expect((await picture.screenshot()).equals(still)).toBe(false);
  await expect(stage).toHaveAttribute("data-playing", "false", { timeout: 8000 });
  await expect.poll(() => map.getAttribute("transform")).toBe(parked);
  await expect(page.getByTestId("drive-path")).toHaveCount(0);
});

test("the architecture drawing explains each part and follows the budget", async ({ page }) => {
  await page.goto("/");
  const section = page.getByRole("region", { name: "How the whole system fits together" });
  await section.getByRole("button", { name: /^Baselines, M4/ }).click();
  await expect(section.getByTestId("part")).toContainText("Noureldin Atef Ragab");
  await section.getByRole("button", { name: /^Vision encoder/ }).press("Enter");
  await expect(section.getByTestId("part")).toContainText("InternViT-300M");
  await section.getByRole("button", { name: "35%" }).click();
  await expect(section.getByTestId("patches")).toContainText("358");
  await expect(section.getByRole("button", { name: /^Patch splitter/ })).toContainText("358 patches a tile");
  expectQuiet();
});
