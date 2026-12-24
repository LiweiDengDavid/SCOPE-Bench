# Scoring artifacts

Place the downloaded or locally generated Qwen CDS scores here:

- `Qwen3_7_Max_CDS_scores.jsonl`

This file is excluded from Git because of its size. Download it from the `cds_scores/` folder of [LiweiDeng/SCOPE-Bench on Hugging Face](https://huggingface.co/datasets/LiweiDeng/SCOPE-Bench); see [`datasets/README.md`](../../datasets/README.md) for the command.

This JSONL file is required by the default ShortVideo evaluator. Without it, a run fails early with a missing LCDS artifact error instead of silently omitting A-LCDS/E-LCDS.
