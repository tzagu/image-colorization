# Presentation figures — curation checklist

No source photographs or montages are bundled in this folder. Copy only images whose reuse/redistribution is permitted and preserve source attribution and ID/rights information.

Recommended candidates from existing work:

- Six-model comparison: `~/cv-dataset-check/final-results/six-model-comparison.png` (eight COCO Pilot002 examples; diagnostic, not independent test; source rights need review).
- Pretrained DDColor-L versus step 600: Nibi `$SCRATCH/cv-colourization/ddcolor-reference/outputs/coco50k-v2-check-256-b2/preview_step_000000.png` and `preview_step_000600.png` (COCO 2017 validation; document original-image licenses and provenance).
- Historical six-model comparison: **outstanding**. Include six original model colourizations of each selected image plus grayscale reference, along with verified source and context. No ground-truth colour metrics when only monochrome historical photographs exist.

Each figure caption should give: dataset/source, image ID, model/checkpoint name, original versus generated colour, target resolution, and whether the examples were used in training/model selection. Include both successes and mistakes; never describe a speculative colour as historically verified.
