# DriveSPLIT demo site

The project's public page and interactive demo (issue #20): Next.js, TypeScript, Tailwind. It reads the API in
[`demo/backend`](../backend/README.md), and falls back to a bundled copy of the same responses when the API isn't there.

## Run it

```bash
npm ci
npm run dev                                                   # bundled data, no backend: http://localhost:3000
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev         # live API (start demo/backend first)
```

PowerShell: `$env:NEXT_PUBLIC_API_URL="http://localhost:8000"; npm run dev`. Keep port 3000: the API's CORS only allows
that one unless you set `DEMO_CORS_ORIGINS`.

Both together, from `demo/`: `DEMO_SEED_FAKE=1 docker compose up --build`. The variable is only needed while there is no
real `demo/data/demo.db`.

| Variable | Effect |
|---|---|
| `NEXT_PUBLIC_API_URL` | Address of the API as the browser sees it. Empty: bundled data. Read at **build** time. |
| `NEXT_PUBLIC_API=mock` | Bundled data, whatever the address says. |
| `NEXT_PUBLIC_SITE_URL` | Public address, for link previews. |
| `BUILD_STANDALONE=1` | Standalone server output, used by the Dockerfile. |

## Pages

| Route | What it shows | State kept in the URL |
|---|---|---|
| `/` | The story: live quadtree, latency, pipeline, audit, system architecture | |
| `/explore` | The 40 frames, with filters | `q`, `command`, `label`, `scenario` |
| `/frame/[id]` | Token blocks on the image, plan from above, prompt and commentary | `method`, `rho`, `blocks`, `path`, `crop` |
| `/compare/[id]` | Two to four methods at one budget, with a shared pointer | `m`, `rho` |
| `/lab/[id]` | One intervention: what changed and how far the plan moved | `op`, `mode` |
| `/results` | Measured results, or the API's own metrics | `data`, `metric`, `rho` |
| `/about` | Pipeline, limits, team | |

Press **P** for presentation mode, then the arrow keys. [DEMO_SCRIPT.md](DEMO_SCRIPT.md) is the five-minute talk.

## Which numbers are real

- **Landing page and Results → Measured:** from the committed experiment log and the final report. `lib/content.ts` and
  `lib/data/measured.json` name the source of each one.
- **Demo pages and Results → Demo database:** whatever the API holds. When its `source_run` is `seed_fake`, every page
  says "Simulated data", and the pictures are drawn in the browser. With a real run, the notice goes away and the
  API's own camera images appear. No code change is needed.
- **Camera frames are never committed.** The SimLingo dataset's licence doesn't allow it. Don't deploy a build publicly
  against an API that serves real frames.

## Regenerate the data files

From the repository root:

```bash
uv run --no-project --python 3.11 --with-requirements demo/backend/requirements-dev.txt \
  python demo/frontend/scripts/export_mock.py          # public/mock: the API's responses over seed_fake
uv run --no-project --python 3.11 python demo/frontend/scripts/build_report_data.py   # lib/data
```

Design tokens live in [`demo/design/tokens.json`](../design/tokens.json). After an edit, run `npm run tokens`.

## Checks

```bash
npm run lint && npm run typecheck && npm test
npx playwright install chromium-headless-shell           # once
npm run e2e                                              # production build on bundled data
E2E_API_URL=http://localhost:8000 npm run e2e            # the same tests against the live API
```

The e2e suite covers the main flow, the position of the mask blocks, presentation mode, WCAG AA in both themes (axe),
sideways scrolling at 360, 768 and 1280 px, and reduced motion.
