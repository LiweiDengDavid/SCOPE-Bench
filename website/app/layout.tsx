import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  metadataBase: new URL("https://liweidengdavid.github.io/SCOPE-Bench/"),
  title: "SCOPE-Bench: Content Depth Matters (ICLR 2027)",
  description:
    "SCOPE-Bench is the first benchmark for content depth in short-video recommendation, from individual videos to top-k lists. Accepted to ICLR 2027.",
  keywords: [
    "SCOPE-Bench",
    "short-video recommendation",
    "content depth",
    "recommender systems",
    "benchmark",
    "ICLR 2027",
  ],
  authors: [
    { name: "Liwei Deng" },
    { name: "Jing Jiang" },
    { name: "Zhiwei Li" },
    { name: "Allison Clarke" },
    { name: "Yang Wang" },
    { name: "Guodong Long" },
  ],
  icons: {
    icon: "./favicon.svg",
    shortcut: "./favicon.svg",
  },
  openGraph: {
    title: "SCOPE-Bench: Content Depth Matters (ICLR 2027)",
    description:
      "We tested 13 recommenders: strong engagement, but content depth about the same as random. Accepted to ICLR 2027.",
    type: "website",
    images: [{ url: "og.png", width: 1200, height: 630, alt: "SCOPE-Bench, ICLR 2027: Where are recommender systems taking our attention?" }],
  },
  twitter: {
    card: "summary_large_image",
    title: "SCOPE-Bench: Content Depth Matters (ICLR 2027)",
    description:
      "We tested 13 recommenders: strong engagement, but content depth about the same as random. Accepted to ICLR 2027.",
    images: ["og.png"],
  },
  other: {
    citation_title:
      "Content Depth Matters in Short-Video Recommendation: Rethinking the Attention Economy",
    citation_author: [
      "Liwei Deng",
      "Jing Jiang",
      "Zhiwei Li",
      "Yang Wang",
      "Guodong Long",
    ],
    citation_publication_date: "2026/08/14",
    citation_arxiv_id: "2608.13990",
    citation_pdf_url: "https://arxiv.org/pdf/2608.13990",
  },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
