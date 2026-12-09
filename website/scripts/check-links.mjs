/**
 * Fail if a built HTML page points at a local URL that was not emitted.
 * Hashes are ignored. External URLs are ignored.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const dist = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../dist");
const htmlFiles = [];

function walk(dir) {
  for (const name of fs.readdirSync(dir)) {
    const abs = path.join(dir, name);
    if (fs.statSync(abs).isDirectory()) walk(abs);
    else if (name.endsWith(".html")) htmlFiles.push(abs);
  }
}
walk(dist);

function exists(urlPath) {
  const clean = decodeURIComponent(urlPath.split("?")[0].split("#")[0]);
  if (!clean.startsWith("/")) return true;
  const rel = clean.replace(/^\//, "");
  const candidates = [
    path.join(dist, rel),
    path.join(dist, rel, "index.html"),
    path.join(dist, `${rel.replace(/\/$/, "")}.html`),
  ];
  return candidates.some((file) => fs.existsSync(file));
}

const missing = [];
const hrefRe = /\s(?:href|src)="([^"]+)"/g;
for (const file of htmlFiles) {
  const html = fs.readFileSync(file, "utf8");
  let m;
  while ((m = hrefRe.exec(html))) {
    const href = m[1];
    if (!href || href.startsWith("#") || href.startsWith("mailto:") || href.startsWith("tel:") || href.startsWith("data:") || href.startsWith("http://") || href.startsWith("https://") || href.startsWith("//")) {
      continue;
    }
    const pathOnly = href.startsWith("/") ? href : `/${href}`;
    if (!exists(pathOnly)) missing.push(`${path.relative(dist, file)} -> ${href}`);
  }
}

const required = ["/", "/landing/pro/", "/landing/pro-landing.html", "/faq/", "/FAQ/", "/guides/quickstart-guide/", "/guides/clients/", "/llms.txt", "/llms-full.txt", "/robots.txt", "/sitemap-index.xml", "/changelog/", "/changelog.md"];
for (const url of required) {
  if (!exists(url)) missing.push(`required ${url}`);
}

if (missing.length) {
  console.error(missing.slice(0, 80).join("\n"));
  console.error(`\n${missing.length} missing local targets`);
  process.exit(1);
}
console.log(`Checked ${htmlFiles.length} HTML files.`);
