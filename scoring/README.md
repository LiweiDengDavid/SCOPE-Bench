# CDS annotation

This directory contains the code used to annotate the full SCOPE-Bench video catalog with a **Cognitive Depth Score (CDS)**. The rubric assigns an integer score from 0 to 6; `null` is reserved for items with insufficient evidence.

The seven paper-defined levels are **Affect, Point, Concept, Procedure, Mechanism, Judgment,** and **Model**.

| File | Purpose |
| --- | --- |
| `prompts.py` | System prompt with the seven-level rubric, and construction of the per-video user prompt from caption, category, and ASR text |
| `evaluate_videos.py` | Concurrent, resumable annotation through an OpenAI-compatible chat completions API (OpenRouter, OpenAI, or SiliconFlow), with strict JSON parsing of each response |
| `run_qwen_full.sh` | Launcher that reproduces the paper's Qwen annotation run |

## Run

```bash
export OPENROUTER_API_KEY="your-key"
bash scoring/run_qwen_full.sh
```

The default run reads `datasets/ShortVideoFull/items_final_fixed.json` and uses `qwen/qwen3.7-max`, temperature `0.3`, seed `42`, a 4,096-token output budget, and prompt caching. Override any setting through environment variables, for example:

```bash
CONCURRENCY=8 LIMIT=100 bash scoring/run_qwen_full.sh
```

`evaluate_videos.py` reads the API key from the environment and never persists it. Existing valid output rows are skipped when a run is resumed. Run `python scoring/evaluate_videos.py --help` for all options.

## Output

Each line of `results/Qwen3_7_Max_CDS_scores.jsonl` is one video: the video id, the resolved caption/category/ASR inputs, `score`, `level_name`, a concise `reason`, `evidence`, `confidence`, provider metadata, token usage, and the raw model response.

Full outputs live in `scoring/results/` and are intentionally ignored by Git. The LCDS evaluator reads this JSONL file; see [`results/README.md`](results/README.md).

The released scores used in the paper are available in the `cds_scores/` folder of [LiweiDeng/SCOPE-Bench on Hugging Face](https://huggingface.co/datasets/LiweiDeng/SCOPE-Bench). That release keeps nine fields per video (`video_id`, `caption`, `title`, `category`, `asr_text`, `score`, `reason`, `evidence`, `confidence`) and omits provider metadata, token usage, and raw responses; the LCDS evaluator only needs `video_id` and `score`.
