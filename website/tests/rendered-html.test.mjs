import assert from "node:assert/strict";
import { access, readFile, readdir } from "node:fs/promises";
import test from "node:test";

const siteRoot = new URL("../", import.meta.url);

test("exports the SCOPE-Bench project page", async () => {
  const html = await readFile(new URL("dist/client/index.html", siteRoot), "utf8");
  assert.match(html, /SCOPE-Bench/);
  assert.match(html, /Rethinking the attention economy/i);
  assert.match(html, /Content Depth Score/);
  assert.match(html, /<span>ICLR 2027<\/span>/);
  assert.match(html, /taking our <em>attention<\/em>/);
  assert.match(html, /huggingface\.co\/datasets\/LiweiDeng\/SCOPE-Bench/);
  assert.match(html, /A natural extension of the current attention-centric recommendation system/);
  assert.match(html, /List-wise CDS \(LCDS\)/);
  assert.doesNotMatch(html, /A-LCDS@20|82,980|Federated Multimodal|five settings/);
  assert.doesNotMatch(html, /available at the link below/);
  assert.doesNotMatch(html, /To tackle this challenge/);
  assert.match(html, /More work is on the way/);
  assert.match(html, /Liwei Deng/);
  assert.match(html, /https:\/\/liweidengdavid\.github\.io\//);
  assert.match(html, /https:\/\/zhw\.li\//);
  assert.match(html, /~Yang_Wang134/);
  assert.match(html, /University of Technology Sydney/);
  assert.match(html, /13 representative RSs/);
  assert.match(html, /Cite this work/);
  assert.match(html, /deng2026contentdepthmattersshortvideo/);
  assert.match(html, /https:\/\/arxiv\.org\/abs\/2608\.13990/);
  assert.match(html, /https:\/\/arxiv\.org\/pdf\/2608\.13990/);
  assert.doesNotMatch(html, /If SCOPE-Bench supports your research|citation-actions|Coming soon|Paper soon|14 representative paper-facing baselines/);
  assert.match(html, /v1\.0/);
  assert.doesNotMatch(html, /v2\.0|v3\.0|Coming next|On the roadmap/);
  assert.doesNotMatch(html, /codex-preview|react-loading-skeleton/);
});

test("includes required public assets", async () => {
  await Promise.all([
    access(new URL("dist/client/.nojekyll", siteRoot)),
    access(new URL("public/favicon.svg", siteRoot)),
    access(new URL("public/figures/overview-b.png", siteRoot)),
    access(new URL("public/og.png", siteRoot)),
    access(new URL("public/branding/uts-logo-wide.png", siteRoot)),
  ]);

  const publishedCss = await readdir(
    new URL("dist/client/_next/static/css/", siteRoot),
  );
  assert.ok(publishedCss.some((file) => file.endsWith(".css")));
});
