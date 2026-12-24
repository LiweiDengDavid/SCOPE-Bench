"use client";

import { useState } from "react";
import { Scene } from "./scene";

const REPOSITORY = "https://github.com/LiweiDengDavid/SCOPE-Bench";
const DATASET = "https://huggingface.co/datasets/LiweiDeng/SCOPE-Bench";
const PAPER_ABSTRACT = "https://arxiv.org/abs/2608.13990";
const PAPER_PDF = "https://arxiv.org/pdf/2608.13990";
const BIBTEX = `@misc{deng2026contentdepthmattersshortvideo,
      title={Content Depth Matters in Short-Video Recommendation: Rethinking the Attention Economy},
      author={Liwei Deng and Jing Jiang and Zhiwei Li and Yang Wang and Guodong Long},
      year={2026},
      eprint={2608.13990},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2608.13990},
}`;

const NAV = [
  ["Findings", "#findings"],
  ["Depth score", "#depth-score"],
  ["Benchmark", "#benchmark"],
  ["Quick start", "#quickstart"],
  ["Cite", "#cite"],
];

const AUTHORS: [string, number, string][] = [
  ["Liwei Deng", 1, "https://liweidengdavid.github.io/"],
  ["Jing Jiang", 1, "https://scholar.google.com.au/citations?hl=en&user=XFtCe08AAAAJ"],
  ["Zhiwei Li", 1, "https://zhw.li/"],
  ["Allison Clarke", 2, "https://openreview.net/profile?id=~Allison_Clarke2"],
  ["Yang Wang", 2, "https://openreview.net/profile?id=~Yang_Wang134"],
  ["Guodong Long", 1, "https://scholar.google.com.au/citations?user=Pl8m7hMAAAAJ&hl=en"],
];

const FACTS = [
  ["153,561", "short videos"],
  ["10,000", "users"],
  ["1,007,746", "interactions"],
];

function External({ href, className, children }: { href: string; className?: string; children: React.ReactNode }) {
  return <a href={href} className={className} target="_blank" rel="noreferrer">{children}</a>;
}

export default function Home() {
  const [menuOpen, setMenuOpen] = useState(false);
  const [copied, setCopied] = useState("");

  async function copyCitation() {
    try {
      await navigator.clipboard.writeText(BIBTEX);
      setCopied("Copied");
    } catch {
      setCopied("Select the text to copy");
    }
    window.setTimeout(() => setCopied(""), 2000);
  }

  return (
    <>
      <header className="site-header">
        <div className="wrap">
          <a className="brand" href="#top">SCOPE-Bench</a>
          <button
            className="menu-button"
            type="button"
            aria-expanded={menuOpen}
            aria-controls="site-nav"
            onClick={() => setMenuOpen((open) => !open)}
          >
            {menuOpen ? "Close" : "Menu"}
          </button>
          <nav id="site-nav" className={menuOpen ? "open" : ""} aria-label="Primary">
            {NAV.map(([label, href]) => (
              <a key={href} href={href} onClick={() => setMenuOpen(false)}>{label}</a>
            ))}
            <External href={`${REPOSITORY}/tree/main/docs`}>Docs</External>
          </nav>
        </div>
      </header>

      <main id="top">
        <section className="hero">
          <div className="wrap">
            <p className="badge"><span>SCOPE-Bench</span><span>Accepted to ICLR 2027</span></p>
            <h1>Content Depth Matters in Short-Video Recommendation</h1>
            <p className="subtitle">Rethinking the Attention Economy</p>
            <p className="authors">
              {AUTHORS.map(([name, affiliation, href]) => (
                <span key={name} className={name === "Liwei Deng" ? "lead" : undefined}><External href={href}>{name}</External><sup>{affiliation}</sup></span>
              ))}
            </p>
            <p className="affiliations">
              <span><sup>1</sup> University of Technology Sydney</span>
              <span><sup>2</sup> Department of Health, Disability and Ageing</span>
            </p>
            <div className="actions">
              <External className="button primary" href={PAPER_PDF}>Paper</External>
              <External className="button" href={REPOSITORY}>Code</External>
              <External className="button" href={DATASET}>Dataset</External>
            </div>
          </div>
          <div className="scene-crop"><Scene /></div>
        </section>

        <section className="sea" id="abstract">
          <div className="wrap">
            <h2 className="question">Where are recommender systems taking our <em>attention</em>?</h2>
            <p className="lede"><strong>It’s not your self-control.</strong> Algorithms optimize clicks, completion and watch time, so shallow content gets over-recommended.</p>
            <article className="sheet">
              <h2>Abstract</h2>
              <div>
                <p>Driven by the attention economy, short-video Recommender Systems (RSs) are primarily optimized to maximize user engagement by promoting videos that capture attention within seconds. These systems inherently favor shallow-content videos that are effective at attracting immediate attention. However, growing evidence suggests that prolonged exposure to such content may negatively affect users’ cognitive engagement and mental well-being, raising concerns about the long-term societal impact of the short-video platform. A natural extension of the current attention-centric recommendation system is to incorporate additional metrics that promote user well-being. Toward this goal, this paper introduces a new metric, the <strong>Content Depth Score (CDS)</strong>, to quantify the content depth of short videos. It measures the extent to which a video is expected to stimulate higher-order cognitive processes, using a seven-level scale grounded in established theories of cognitive psychology and learning. As an initial step toward this vision, we present <strong>SCOPE-Bench</strong>, the first benchmark for content-depth evaluation in short-video recommendation. Built upon a large-scale open-source short-video dataset, SCOPE-Bench provides CDS annotations for 150K videos, enabling systematic evaluation of RSs from a cognitive-content perspective. Leveraging SCOPE-Bench, we evaluate 13 representative RSs and reveal a consistent preference for shallow-content videos. Moreover, we find that these algorithms recommending cognitively deep content are only marginally better than random selection, highlighting a previously overlooked limitation of existing recommendation objectives.</p>
              </div>
            </article>
          </div>
          <svg className="wave" viewBox="0 0 1600 40" preserveAspectRatio="none" aria-hidden="true"><path d="M0 18Q200 2 400 16T800 14T1200 22T1600 12V40H0Z" /></svg>
        </section>

        <section className="deep" id="findings">
          <div className="wrap">
            <h2 className="question">Strong engagement, but content depth about the same as <em>random</em></h2>
            <div className="pair">
              <div>
                <h3>What we found</h3>
                <p>All 13 recommenders we tested are far better than random selection at finding videos people engage with. The depth of what they recommend stays close to a random list.</p>
              </div>
              <div>
                <h3>Why it happens</h3>
                <p>Mainly popularity bias. Models learn to favor popular videos, and those are mostly shallow. Among similarly popular videos, the preference is no longer significant for most models.</p>
              </div>
            </div>
          </div>
        </section>

        <section className="paper" id="depth-score">
          <div className="wrap">
            <h2>Content Depth Score</h2>
            <p className="lede">CDS rates a video from 0 to 6 by how far it develops a topic from isolated information into structured understanding. The scale is grounded in theories of cognition and learning.</p>
            <div className="scale" role="img" aria-label="Content Depth Score scale: 0 is low, 1 to 3 is medium, 4 to 6 is high.">
              <span className="tier">Low</span><span className="tier">Medium</span><span className="tier">High</span>
              {[0, 1, 2, 3, 4, 5, 6].map((level) => <b key={level}>{level}</b>)}
            </div>
          </div>
        </section>

        <section className="paper" id="benchmark">
          <div className="wrap">
            <h2>How <span className="nowrap">SCOPE-Bench</span> works</h2>
            <article className="workflow">
              <h3>How deep is a video?</h3>
              <p>People rate a gold-standard set. The LLM that agrees with them best then scores the full collection.</p>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <figure><img src="./figures/overview-a.png" width="2057" height="554" loading="lazy" alt="Workflow of item-level Content Depth Score annotation" /></figure>
            </article>
            <article className="workflow">
              <h3>How deep is a recommendation list?</h3>
              <p>List-wise CDS (LCDS) extends the score to whole top-k lists and is reported next to engagement metrics.</p>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <figure><img src="./figures/overview-b.png" width="2557" height="339" loading="lazy" alt="Workflow of content-depth-aware evaluation for recommendation lists" /></figure>
            </article>
            <dl className="facts">{FACTS.map(([value, label]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
            <p className="source">Built on the open-source <External href="https://github.com/tsinghua-fib-lab/ShortVideo_dataset">ShortVideo dataset</External>, with corrected transcript alignment. A smaller Sampled version is also available. <External href={DATASET}>Download the data and CDS scores</External>.</p>
          </div>
        </section>

        <section className="sea flat" id="quickstart">
          <div className="wrap split">
            <div>
              <h2>Run your first model</h2>
              <p className="lede">Pick a model and a dataset. Engagement and content-depth metrics land in the same result files.</p>
              <p><External href={`${REPOSITORY}/blob/main/docs/Tutorial/01-quick-start.md`}>Read the full tutorial</External></p>
            </div>
            <pre><code><i># install</i>{`
git clone ${REPOSITORY}.git
cd SCOPE-Bench
pip install -e ".[torch,multimodal,hpo]"

`}<i># download the data bundle first, then train and evaluate</i>{`
python main.py \\
  --model LightGCN \\
  --dataset ShortVideoSampled \\
  --gpu_id 0`}</code></pre>
          </div>
        </section>

        <section className="paper" id="cite">
          <div className="wrap">
            <div className="cite-head">
              <h2>Cite this work</h2>
              <button className="button" type="button" onClick={copyCitation}><span aria-live="polite">{copied || "Copy BibTeX"}</span></button>
            </div>
            <pre><code>{BIBTEX}</code></pre>
          </div>
        </section>
      </main>

      <footer>
        <div className="wrap">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="./branding/uts-logo-wide.png" alt="University of Technology Sydney" loading="lazy" />
          <p>SCOPE-Bench v1.0. More work is on the way; follow the repository for updates.</p>
          <p className="links"><External href={PAPER_ABSTRACT}>arXiv</External><External href={REPOSITORY}>GitHub</External><External href={DATASET}>Hugging Face</External><External href={`${REPOSITORY}/blob/main/CONTRIBUTING.md`}>Contribute</External></p>
        </div>
      </footer>
    </>
  );
}
