# Prepared datasets

The repository expects one or both prepared bundles below:

```text
datasets/
├── ShortVideoSampled/
│   ├── inter.csv
│   ├── image_features.npy
│   ├── text_features.npy
│   ├── id_mappings.json
│   ├── items_final_fixed.json
│   ├── metadata.json
│   └── missing_image_feature_raw_pids.txt
└── ShortVideoFull/
    └── ... same contract ...
```

| Bundle | Users | Items | Interactions | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ShortVideoSampled | 4,450 | 25,534 | 74,869 | 57,383 | 8,041 | 9,445 |
| ShortVideoFull | 9,324 | 132,166 | 626,747 | 497,175 | 62,762 | 66,810 |

The split is chronological per user (80/10/10) after click-positive filtering and a minimum of four positive interactions. Visual features have 256 dimensions and SentenceTransformer text features have 384 dimensions.

Dataset files are excluded from Git. Both prepared bundles, the alignment-corrected item metadata file `items_final_fixed.json`, and the full Qwen CDS scores are available at [LiweiDeng/SCOPE-Bench on Hugging Face](https://huggingface.co/datasets/LiweiDeng/SCOPE-Bench). Both bundles use the same item catalog, so `items_final_fixed.json` is stored once at the Hugging Face repository root and must be copied into each bundle folder. Download everything from the repository root with:

```bash
hf download LiweiDeng/SCOPE-Bench --repo-type dataset --include "ShortVideo*/*" --local-dir datasets
hf download LiweiDeng/SCOPE-Bench items_final_fixed.json --repo-type dataset --local-dir datasets
cp datasets/items_final_fixed.json datasets/ShortVideoSampled/
mv datasets/items_final_fixed.json datasets/ShortVideoFull/
hf download LiweiDeng/SCOPE-Bench --repo-type dataset --include "cds_scores/*" --local-dir .
mv cds_scores/* scoring/results/ && rmdir cds_scores
```

Bundles rebuilt locally with `scripts/prepare_short_video.py` also contain an `items.json`; the evaluator uses it only when `items_final_fixed.json` is absent. To rebuild from the raw WWW2025 files, follow [`docs/dataset_repair.md`](../docs/dataset_repair.md).

Validate one downloaded bundle with `python scripts/validate_short_video_bundle.py --datasets ShortVideoFull`, or omit `--datasets` to validate both.

Default evaluation also requires the full Qwen CDS JSONL under `scoring/results/`. The evaluator maps each internal item through `source_pid -> video_id`, then appends A-LCDS and E-LCDS at the same `topk` cutoffs as the ranking metrics.
