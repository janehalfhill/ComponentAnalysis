# Geologist Guide (Simple Steps)

This guide is for labeling grains, not coding.

You will work mostly in the `geology_dataset` folder.

## What You Will Receive

After processing is run, you should have:

- `geology_dataset/unlabeled/<sample_id>/` with grain images
- `geology_dataset/labeled/` with class folders:
  - `ash`, `pumice`, `lithic`, `crystal`, `glass`, `unknown`
- `geology_dataset/review/manifest_unlabeled.csv` (reference sheet)
- `geology_dataset/review/labels_template.csv` (optional manual log)

## Quick Labeling Workflow

1. Open one sample folder in `geology_dataset/unlabeled/<sample_id>/`.
2. Look at files named like `grain_0001_n0001.png`.
3. Decide the class for each grain.
4. Copy that grain image into the matching folder in `geology_dataset/labeled/`.
5. If unsure, place it in `geology_dataset/labeled/unknown/`.

## Important Tips

- The number in the center of each image helps trace the grain to overlays and review files.
- Use `unknown` whenever confidence is low.
- Do not rename class folders.
- Do not edit the filename of grain images.

## Suggested Quality Routine

- Label one sample at a time.
- After every 50-100 grains, do a quick consistency check.
- Keep notes in `labels_template.csv` (recommended) if a grain is ambiguous.

## If You Need A Fresh Unlabeled Set

Ask the developer/operator to regenerate the dataset from latest outputs with:

```powershell
.\.venv\Scripts\python.exe .\tools\dataset_tools\build_geologist_dataset.py --outputs-root .\rock_outputs --dataset-root .\geology_dataset
```

That command refreshes `unlabeled/` from pipeline outputs.
