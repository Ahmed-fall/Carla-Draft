// tokens.json -> tokens.css, written next to the source and into the app (the Docker build context stops at frontend/).
import { readFileSync, writeFileSync } from "node:fs";

const src = new URL("../../design/tokens.json", import.meta.url);
const t = JSON.parse(readFileSync(src, "utf8"));
const vars = (o, p) => Object.entries(o).map(([k, v]) => `  --${p}${k}: ${v};`).join("\n");
const text = Object.entries(t.text).map(([k, [s, l]]) => `  --fs-${k}: ${s};\n  --lh-${k}: ${l};`).join("\n");

const css = `/* Generated from demo/design/tokens.json by \`npm run tokens\`. Do not edit. */
:root {
  color-scheme: light;
${vars(t.color.light, "c-")}
${text}
${vars(t.radius, "r-")}
${vars(t.shadow, "sh-")}
${vars(t.ease, "e-")}
}
.dark {
  color-scheme: dark;
${vars(t.color.dark, "c-")}
}
`;
for (const out of ["../../design/tokens.css", "../app/tokens.css"]) writeFileSync(new URL(out, import.meta.url), css);
