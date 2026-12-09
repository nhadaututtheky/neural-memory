/**
 * Build the Starlight collection from docs/*.md.
 * The changelog page is generated from the repo-root CHANGELOG.md (never copied).
 * Material-for-MkDocs syntax becomes Starlight markdown. URLs keep MkDocs slugs
 * except where Astro's slugger lowercases a filename; those get redirect pages.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { slug as githubSlug } from "github-slugger";
import sharp from "sharp";
import { nav, navSlugs } from "../src/site-nav.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(here, "..");
const repoRoot = path.resolve(webRoot, "..");
const docsRoot = path.join(repoRoot, "docs");
const outDocs = path.join(webRoot, "src/content/docs");
const outProse = path.join(webRoot, "src/content/prose");
const publicDir = path.join(webRoot, "public");
const SITE = "https://neuralmemory.theio.vn";
const REPO = "https://github.com/nhadaututtheky/neural-memory";

const EXCLUDE_DIR = new Set(["promo", "audits", "plans", "overrides", "assets", "screenshots", "grafana"]);
const EXCLUDE_FILE = new Set([
  "packaging-free-paid.md",
  "index.md",
  "landing/pro.md",
  "changelog.md",
]);

const FALLBACK_DESC = {
  "api/mcp-tools.md":
    "Reference for every NeuralMemory MCP tool: parameters, types and defaults, generated from the server's tool schemas.",
  "getting-started/cli-reference.md":
    "Reference for every nmem CLI command and option, generated from the CLI itself.",
  "changelog.md": "Release notes for every NeuralMemory version.",
};

const BANNER =
  '<strong>Neural Memory Pro</strong> — HNSW vector search, cone queries and Smart Merge on top of the free core. <a href="/landing/pro/">See what Pro adds</a>';

const ASIDE = {
  note: "note",
  info: "note",
  abstract: "note",
  example: "note",
  quote: "note",
  tip: "tip",
  hint: "tip",
  success: "tip",
  question: "tip",
  warning: "caution",
  caution: "caution",
  danger: "danger",
  failure: "danger",
  bug: "danger",
  error: "danger",
};

function walk(dir, rel = "") {
  const out = [];
  for (const name of fs.readdirSync(dir)) {
    if (name.startsWith(".")) continue;
    const abs = path.join(dir, name);
    const next = rel ? `${rel}/${name}` : name;
    const stat = fs.statSync(abs);
    if (stat.isDirectory()) {
      if (EXCLUDE_DIR.has(name) && rel === "") continue;
      out.push(...walk(abs, next));
    } else if (name.endsWith(".md") && !EXCLUDE_FILE.has(next)) {
      out.push(next);
    }
  }
  return out;
}

function fileToSlug(rel) {
  let p = rel.replace(/\\/g, "/").replace(/\.md$/i, "");
  if (p.endsWith("/index")) p = p.slice(0, -"/index".length);
  if (p === "index" || p === "") return "";
  return p
    .split("/")
    .filter(Boolean)
    .map((seg) => githubSlug(seg))
    .join("/");
}

function mkdocsPath(rel) {
  let p = rel.replace(/\\/g, "/").replace(/\.md$/i, "");
  if (p.endsWith("/index")) p = p.slice(0, -"/index".length);
  if (p === "index") return "";
  return p;
}

/** Same rewrite as mkdocs_hooks/changelog.py: repo-root docs/ links become docs-relative. */
export function renderChangelog(rootText) {
  return rootText.replace(/\]\(docs\//g, "](");
}

function parseFrontmatter(raw) {
  if (!raw.startsWith("---\n")) return { data: {}, body: raw };
  const end = raw.indexOf("\n---\n", 3);
  if (end < 0) return { data: {}, body: raw };
  const yaml = raw.slice(4, end);
  const body = raw.slice(end + 5);
  const data = {};
  for (const line of yaml.split("\n")) {
    const m = line.match(/^([A-Za-z0-9_]+):\s*(.*)$/);
    if (!m) continue;
    let val = m[2].trim();
    if (
      (val.startsWith('"') && val.endsWith('"')) ||
      (val.startsWith("'") && val.endsWith("'"))
    ) {
      val = val.slice(1, -1);
    }
    if (m[1] === "title" || m[1] === "description" || m[1] === "howto_time") data[m[1]] = val;
  }
  const howto = [];
  const howtoRe = /- name:\s*(.+)\n\s+text:\s*"([^"]*)"/g;
  let hm;
  while ((hm = howtoRe.exec(yaml))) howto.push({ name: hm[1].trim(), text: hm[2] });
  if (howto.length) data.howto = howto;
  return { data, body };
}

function replaceMermaid(md) {
  return md.replace(/```mermaid\n([\s\S]*?)```/g, (block, body) => {
    if (body.includes("What did Alice suggest")) return recallFlow();
    if (body.includes("SchemaIntrospector")) return schemaFlow();
    if (body.includes("HAPPENED_AT")) return fiberTable();
    if (body.includes("co-activated")) {
      return "**Co-activation:** Tuesday and Alice both connect to Meeting, and that meeting is the best result.\n";
    }
    return body
      .split("\n")
      .filter((l) => l.trim() && !l.trim().startsWith("class"))
      .map((l) => l.replace(/<br\s*\/?>/g, " ").replace(/<[^>]+>/g, ""))
      .join("\n");
  });
}

function recallFlow() {
  return `<ol class="nm-flow">
<li class="nm-flow__io">What did Alice suggest?</li>
<li><strong>1 · Decompose the query</strong><span>time hints, entities, intent</span></li>
<li><strong>2 · Find anchors</strong><span>the Alice neuron</span></li>
<li class="nm-flow__focus"><strong>3 · Spread activation</strong><span>energy flows along synapses</span></li>
<li><strong>4 · Find the intersection</strong><span>the most activated subgraph</span></li>
<li class="nm-flow__io">Alice suggested rate limiting</li>
</ol>
`;
}

function schemaFlow() {
  return `<ol class="nm-flow">
<li class="nm-flow__io">SQLite database<span>tables already on disk</span></li>
<li><strong>SchemaIntrospector</strong><span>tables, columns, foreign keys, indexes</span></li>
<li><strong>KnowledgeExtractor</strong><span>foreign keys become synapse types</span></li>
<li class="nm-flow__focus"><strong>DBTrainer</strong><span>batch-encode neurons and synapses. Rows are not imported.</span></li>
</ol>
`;
}

function fiberTable() {
  return `| From | Relation | To |
| --- | --- | --- |
| Tuesday 3pm | HAPPENED_AT | Meeting |
| Alice | DISCUSSED | API design |
| Coffee shop | AT_LOCATION | Meeting |
| Rate limiting | SUGGESTED_BY | Alice |
| Meeting | same fiber | API design |
`;
}

function convertTabs(md) {
  const lines = md.split("\n");
  const out = [];
  let i = 0;
  let inFence = false;
  while (i < lines.length) {
    const line = lines[i];
    if (line.startsWith("```")) {
      inFence = !inFence;
      out.push(line);
      i++;
      continue;
    }
    const tab = !inFence && line.match(/^===\s+"([^"]+)"\s*$/);
    if (!tab) {
      out.push(line);
      i++;
      continue;
    }
    while (i < lines.length && lines[i].match(/^===\s+"([^"]+)"\s*$/)) {
      const label = lines[i].match(/^===\s+"([^"]+)"\s*$/)[1];
      i++;
      const body = [];
      while (i < lines.length && !lines[i].match(/^===\s+"/)) {
        if (lines[i].trim() === "") {
          let j = i + 1;
          while (j < lines.length && lines[j].trim() === "") j++;
          if (j < lines.length && (lines[j].startsWith("    ") || lines[j].match(/^===\s+"/))) {
            body.push("");
            i++;
            continue;
          }
          break;
        }
        if (!lines[i].startsWith("    ")) break;
        body.push(lines[i].slice(4));
        i++;
      }
      out.push(`#### ${label}`, "", body.join("\n").replace(/\n+$/, ""), "");
    }
  }
  return out.join("\n");
}

function convertAdmonitions(md) {
  const lines = md.split("\n");
  const out = [];
  let i = 0;
  let inFence = false;
  while (i < lines.length) {
    const line = lines[i];
    if (line.startsWith("```")) {
      inFence = !inFence;
      out.push(line);
      i++;
      continue;
    }
    const m = !inFence && line.match(/^(?:!!!|\?\?\?|\?\?\?\+)\s+(\w+)(?:\s+"([^"]*)")?\s*$/);
    if (!m) {
      out.push(line);
      i++;
      continue;
    }
    const kind = ASIDE[m[1]] || "note";
    const title = m[2];
    i++;
    const body = [];
    while (i < lines.length) {
      if (lines[i].trim() === "") {
        let j = i + 1;
        while (j < lines.length && lines[j].trim() === "") j++;
        if (j < lines.length && lines[j].startsWith("    ")) {
          body.push("");
          i++;
          continue;
        }
        break;
      }
      if (!lines[i].startsWith("    ")) break;
      body.push(lines[i].slice(4));
      i++;
    }
    out.push(`:::${kind}${title ? `[${title}]` : ""}`, "", body.join("\n").trim(), "", ":::", "");
  }
  return out.join("\n");
}

function unwrapMarkdownDivs(md) {
  const lines = md.split("\n");
  const out = [];
  let skip = 0;
  let inFence = false;
  for (const line of lines) {
    if (line.startsWith("```")) inFence = !inFence;
    if (!inFence && skip === 0 && /^<div\b[^>]*\bmarkdown\b[^>]*>\s*$/.test(line)) {
      skip = 1;
      continue;
    }
    if (!inFence && skip > 0 && /^<\/div>\s*$/.test(line)) {
      skip--;
      continue;
    }
    out.push(line);
  }
  return out.join("\n");
}

function mapOutsideFences(md, fn) {
  const parts = md.split(/(```[\s\S]*?```)/g);
  return parts.map((part, i) => (i % 2 === 1 ? part : fn(part))).join("");
}

function rewriteHref(href, currentRel) {
  const raw = href.trim();
  if (!raw || raw.startsWith("mailto:") || raw.startsWith("tel:")) return href;
  if (/^https?:\/\//.test(raw)) {
    let u;
    try {
      u = new URL(raw);
    } catch {
      return href;
    }
    if (u.origin !== SITE) return href;
    if (u.pathname.includes("pro-landing")) return `/landing/pro/${u.search}${u.hash}`;
    const old = u.pathname.replace(/\/$/, "").replace(/^\//, "");
    if (!old) return href;
    const slug = old
      .split("/")
      .map((s) => githubSlug(s))
      .join("/");
    if (slug !== old) return `/${slug}/${u.search}${u.hash}`;
    return href;
  }
  let pathPart = raw;
  let hash = "";
  const hi = pathPart.indexOf("#");
  if (hi >= 0) {
    hash = pathPart.slice(hi);
    pathPart = pathPart.slice(0, hi);
  }
  if (!pathPart || pathPart.startsWith("#")) return href;
  if (pathPart.includes("pro-landing.html")) return `/landing/pro/${hash}`;
  if (pathPart.endsWith(".md")) {
    const dir = path.posix.dirname(currentRel);
    const resolved = path.posix.normalize(path.posix.join(dir, pathPart));
    const slug = fileToSlug(resolved);
    return (slug ? `/${slug}/` : "/") + hash;
  }
  return href;
}

function rewriteLinks(text, currentRel) {
  const linked = text
    .replace(/\]\(([^)\s]+)\)/g, (full, dest) => `](${rewriteHref(dest, currentRel)})`)
    .replace(/href="([^"]+)"/g, (full, dest) => `href="${rewriteHref(dest, currentRel)}"`);
  return linked;
}

function cleanOutside(text) {
  let t = text.replace(/^(#{1,6}\s+.+?)\s+\{#([A-Za-z0-9_-]+)\}\s*$/gm, '<a id="$2"></a>\n\n$1');
  t = t.replace(/:material-[a-z0-9-]+:/g, "");
  t = t.replace(/:octicons-[a-z0-9-]+:/g, "");
  t = t.replace(/\{:\s*[^}]+\}/g, "");
  t = t.replace(/\{\s*\.[^}]+\}/g, "");
  return t;
}

function transformBody(body, currentRel) {
  let md = replaceMermaid(body);
  md = convertTabs(md);
  md = convertAdmonitions(md);
  md = unwrapMarkdownDivs(md);
  md = mapOutsideFences(md, (text) => rewriteLinks(cleanOutside(text), currentRel));
  return md.replace(/\n{3,}/g, "\n\n").trim() + "\n";
}

function yamlQuote(value) {
  return JSON.stringify(value ?? "");
}

function frontmatter({ title, description, editUrl, hidden }) {
  const lines = ["---", `title: ${yamlQuote(title)}`, `description: ${yamlQuote(description)}`, `editUrl: ${yamlQuote(editUrl)}`];
  if (hidden) lines.push("sidebar:", "  hidden: true");
  lines.push("banner:", `  content: ${yamlQuote(BANNER)}`, "---", "");
  return lines.join("\n");
}

function firstParagraph(body) {
  const plain = body
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/^#+\s+/gm, "")
    .replace(/[*_`>#-]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (!plain) return "";
  return plain.length > 160 ? plain.slice(0, 157).replace(/\s+\S*$/, "") + "…" : plain;
}

function extractFaq(body) {
  const chunks = body.split(/\n(?=### )/);
  const out = [];
  for (const chunk of chunks) {
    const m = chunk.match(/^###\s+(?:Q:\s*)?(.+)\n([\s\S]*)$/);
    if (!m) continue;
    const question = m[1].replace(/\{#[^}]+\}/, "").trim();
    if (!question.endsWith("?")) continue;
    let answer = m[2]
      .split(/\n(?=### )/)[0]
      .replace(/```[\s\S]*?```/g, " ")
      .replace(/!\[[^\]]*\]\([^)]*\)/g, " ")
      .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
      .replace(/<[^>]+>/g, " ")
      .replace(/[#>*_`]/g, " ")
      .replace(/\s+/g, " ")
      .trim();
    if (!answer) continue;
    if (answer.length > 900) answer = answer.slice(0, 900).replace(/\s+\S*$/, "") + " …";
    out.push({ q: question, a: answer });
  }
  return out;
}

function rmTree(dir) {
  fs.rmSync(dir, { recursive: true, force: true });
}

function rmPublicMd(dir) {
  if (!fs.existsSync(dir)) return;
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, ent.name);
    if (ent.isDirectory()) rmPublicMd(p);
    else if (ent.name.endsWith(".md")) fs.unlinkSync(p);
  }
}

function redirectPage(to) {
  const dest = to.startsWith("/") ? to : `/${to}`;
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<link rel="canonical" href="${SITE}${dest}">
<meta name="robots" content="noindex">
<meta http-equiv="refresh" content="0; url=${dest}">
<title>Redirect</title>
<script>location.replace(${JSON.stringify(dest)})</script>
</head>
<body>
<p><a href="${dest}">Continue</a></p>
</body>
</html>
`;
}

function writeOg() {
  const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
  <rect width="1200" height="630" fill="#14151c"/>
  <rect x="72" y="72" width="64" height="64" rx="16" fill="#e6a15a"/>
  <circle cx="92" cy="104" r="5" fill="#1a120c"/>
  <circle cx="112" cy="92" r="5" fill="#1a120c"/>
  <circle cx="120" cy="116" r="6" fill="#1a120c"/>
  <text x="156" y="116" fill="#f3f1ea" font-family="sans-serif" font-size="32" font-weight="600">NeuralMemory</text>
  <text x="72" y="250" fill="#f3f1ea" font-family="sans-serif" font-size="68" font-weight="650">Memory for AI agents</text>
  <text x="72" y="340" fill="#e6a15a" font-family="sans-serif" font-size="68" font-weight="650">that remembers why.</text>
  <text x="72" y="430" fill="#c2c0b8" font-family="sans-serif" font-size="28">Open-source MCP memory. Offline. No embedding bill. MIT.</text>
  <text x="72" y="520" fill="#7ddec8" font-family="ui-monospace, monospace" font-size="24">pip install neural-memory</text>
</svg>`;
  return sharp(Buffer.from(svg)).png().toFile(path.join(publicDir, "og-card.png"));
}

async function main() {
  rmTree(outDocs);
  rmTree(outProse);
  fs.mkdirSync(outDocs, { recursive: true });
  fs.writeFileSync(path.join(outDocs, ".gitkeep"), "");
  fs.mkdirSync(outProse, { recursive: true });
  fs.mkdirSync(path.join(webRoot, "src/data"), { recursive: true });
  rmPublicMd(publicDir);

  const files = walk(docsRoot);
  const pages = [];
  const redirects = [];
  let faq = [];
  let howto = null;

  for (const rel of files) {
    const raw = fs.readFileSync(path.join(docsRoot, rel), "utf8");
    const { data, body } = parseFrontmatter(raw);
    const slug = fileToSlug(rel);
    const oldPath = mkdocsPath(rel);
    const h1 = body.match(/^\s*#\s+([^\n]+)\n+/);
    const title = (data.title || (h1 ? h1[1].trim() : "") || slug).replace(/\s+/g, " ");
    let description = data.description || FALLBACK_DESC[rel] || "";
    const stripped = h1 ? body.replace(/^\s*#\s+[^\n]+\n+/, "") : body;
    const transformed = transformBody(stripped, rel);
    if (!description) description = firstParagraph(transformed);
    const editUrl = `${REPO}/edit/main/docs/${rel}`;
    const hidden = !navSlugs.has(slug);
    const doc = frontmatter({ title, description, editUrl, hidden }) + transformed;
    const outPath = path.join(outDocs, rel);
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, doc);
    if (slug) {
      const mdPath = path.join(publicDir, `${slug}.md`);
      fs.mkdirSync(path.dirname(mdPath), { recursive: true });
      fs.writeFileSync(
        mdPath,
        `---\ntitle: ${yamlQuote(title)}\ndescription: ${yamlQuote(description)}\ncanonical: ${SITE}/${slug}/\n---\n\n# ${title}\n\n${transformed}`,
      );
    }
    pages.push({ slug, title, description, rel });
    if (oldPath !== slug) redirects.push({ from: oldPath, to: `/${slug}/` });
    if (rel === "FAQ.md") faq = extractFaq(body);
    if (data.howto) howto = { slug, title, description, time: data.howto_time || "PT2M", steps: data.howto };
  }

  const changelogRaw = fs.readFileSync(path.join(repoRoot, "CHANGELOG.md"), "utf8");
  const rendered = renderChangelog(changelogRaw);
  const releaseCount = (rendered.match(/\n## \[/g) || []).length;
  const rootCount = (changelogRaw.match(/\n## \[/g) || []).length;
  if (releaseCount !== rootCount) {
    throw new Error(`changelog render dropped releases (${releaseCount} vs ${rootCount})`);
  }
  const changeBody = transformBody(rendered.replace(/^\s*#\s+[^\n]+\n+/, ""), "changelog.md");
  const changeTitle = "Changelog";
  const changeDesc = FALLBACK_DESC["changelog.md"];
  const changeDoc =
    frontmatter({
      title: changeTitle,
      description: changeDesc,
      editUrl: `${REPO}/edit/main/CHANGELOG.md`,
      hidden: !navSlugs.has("changelog"),
    }) + changeBody;
  fs.writeFileSync(path.join(outDocs, "changelog.md"), changeDoc);
  fs.writeFileSync(
    path.join(publicDir, "changelog.md"),
    `---\ntitle: ${yamlQuote(changeTitle)}\ndescription: ${yamlQuote(changeDesc)}\ncanonical: ${SITE}/changelog/\nsource: ${REPO}/blob/main/CHANGELOG.md\n---\n\n${changeBody}`,
  );
  pages.push({ slug: "changelog", title: changeTitle, description: changeDesc, rel: "CHANGELOG.md" });

  const proRaw = fs.readFileSync(path.join(docsRoot, "landing/pro.md"), "utf8");
  const proParsed = parseFrontmatter(proRaw);
  const proBody = transformBody(proParsed.body.replace(/^\s*#\s+[^\n]+\n+/, ""), "landing/pro.md");
  const proTitle = "Neural Memory Pro";
  const proDesc = proParsed.data.description || "What Neural Memory Pro adds to the free core.";
  fs.writeFileSync(
    path.join(outProse, "pro.md"),
    `---\ntitle: ${yamlQuote(proTitle)}\ndescription: ${yamlQuote(proDesc)}\n---\n\n${proBody}`,
  );
  fs.mkdirSync(path.join(publicDir, "landing"), { recursive: true });
  fs.writeFileSync(
    path.join(publicDir, "landing/pro.md"),
    `---\ntitle: ${yamlQuote(proTitle)}\ndescription: ${yamlQuote(proDesc)}\ncanonical: ${SITE}/landing/pro/\n---\n\n# ${proTitle}\n\n${proBody}`,
  );

  const bySlug = new Map(pages.map((p) => [p.slug, p]));
  const llms = [];
  llms.push("# NeuralMemory");
  llms.push("");
  llms.push(
    "> Open-source (MIT) persistent memory for AI agents. An MCP server that stores memories as a neural graph and recalls them by spreading activation. No embedding API, works offline, one SQLite file.",
  );
  llms.push("");
  llms.push(
    "Install: `pip install neural-memory` then `nmem init --full`. MCP server: `nmem-mcp`, or `uvx --from neural-memory nmem-mcp`, or `npx neural-memory-mcp`. Package `neural-memory` on PyPI and `neural-memory-mcp` on npm. Registry id `io.github.nhadaututtheky/neural-memory`. 63 MCP tools. 17 agent clients. Pro adds InfinityDB (HNSW), cone queries, Smart Merge and 5-tier vector compression; the free core is complete.",
  );
  llms.push("");
  llms.push(`- [Home](${SITE}/): product overview and install`);
  llms.push(`- [Neural Memory Pro](${SITE}/landing/pro/): what Pro adds, pricing, checkout`);
  llms.push("");
  for (const group of nav) {
    llms.push(`## ${group.label}`);
    llms.push("");
    for (const [label, slug, isLink] of group.items) {
      const href = isLink ? `${SITE}${slug}` : `${SITE}/${slug}/`;
      const page = bySlug.get(isLink ? "" : slug);
      const desc = page?.description ? `: ${page.description}` : "";
      llms.push(`- [${label}](${href})${desc}`);
    }
    llms.push("");
  }
  fs.writeFileSync(path.join(publicDir, "llms.txt"), llms.join("\n"));

  const full = [llms.join("\n"), ""];
  for (const page of pages) {
    const file = page.slug === "changelog" ? path.join(publicDir, "changelog.md") : path.join(publicDir, `${page.slug}.md`);
    if (!fs.existsSync(file)) continue;
    full.push(`\n\n# ${SITE}/${page.slug}/\n\n`);
    full.push(fs.readFileSync(file, "utf8"));
  }
  const proMd = fs.readFileSync(path.join(publicDir, "landing/pro.md"), "utf8");
  full.push(`\n\n# ${SITE}/landing/pro/\n\n`, proMd);
  fs.writeFileSync(path.join(publicDir, "llms-full.txt"), full.join(""));

  fs.writeFileSync(
    path.join(publicDir, "index.md"),
    `---
title: NeuralMemory
description: Open-source persistent memory for AI agents. An MCP server that recalls by spreading activation.
canonical: ${SITE}/
---

# NeuralMemory

Your AI agent forgets everything between sessions. NeuralMemory gives it a brain.

Open-source (MIT) MCP server. Stores memories as a graph of neurons and synapses in one local SQLite file and recalls them by spreading activation. No vector database and no embedding API for the free core. Python 3.11+.

## Install

\`\`\`bash
pip install neural-memory
nmem init --full
\`\`\`

Alternatives: \`uvx --from neural-memory nmem-mcp\` and \`npx neural-memory-mcp\`.

Day to day the agent uses \`nmem_remember\`, \`nmem_recall\` and \`nmem_recap\`. 63 tools exist; a fresh install lists 10.

\`nmem_recall\` spreads activation. A question can surface a memory that shares no words with the question, because the path is synapses such as CAUSED_BY and SUGGESTED_BY.

\`nmem_remember\` reads a sentence and detects a type, tags, and links to neurons that already exist.

\`nmem_recap(level=2)\` loads project context, the current task, and recent decisions at session start.

A memory is remembered, encoded, recalled, reinforced, and decayed. Each pass writes back into the same local graph. That write-back is consolidation.

Pro ($9/month, 219,000 VND, or $89/year) adds cone queries, Smart Merge, directional compression, a 5-tier lifecycle, and InfinityDB. Measured p50 at about 5.5K neurons: 134ms free, 47ms Pro. The free core stays complete. You never have to pay.

- [Quickstart](${SITE}/guides/quickstart-guide/)
- [Agent clients](${SITE}/guides/clients/)
- [MCP server config](${SITE}/guides/mcp-server/)
- [FAQ](${SITE}/faq/)
- [Pro](${SITE}/landing/pro/)
- [Full text for agents](${SITE}/llms-full.txt)
`,
  );
  fs.appendFileSync(
    path.join(publicDir, "llms-full.txt"),
    `\n\n# ${SITE}/\n\n${fs.readFileSync(path.join(publicDir, "index.md"), "utf8")}`,
  );

  for (const { from, to } of redirects) {
    const dest = path.join(publicDir, from, "index.html");
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.writeFileSync(dest, redirectPage(to));
  }
  fs.writeFileSync(path.join(publicDir, "landing/pro-landing.html"), redirectPage("/landing/pro/"));

  fs.writeFileSync(
    path.join(webRoot, "src/data/page-meta.json"),
    JSON.stringify({ pages, faq, howto, redirects }, null, 2),
  );

  const missing = [...navSlugs].filter((slug) => !bySlug.has(slug));
  if (missing.length) {
    console.error("Nav slugs with no page:", missing.join(", "));
    process.exit(1);
  }
  console.log(`Prepared ${pages.length} docs, ${redirects.length} redirects, changelog releases ${releaseCount}.`);
  await writeOg();
}

const isDirectRun =
  process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isDirectRun) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
