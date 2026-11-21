# Plant disease: from lab photos to field photos

**Question.** Plant disease classifiers trained on PlantVillage report 99% accuracy. How much of that survives on photos taken in real fields, how much of it is an artefact of how the data is split, and what actually closes the gap?

**Status.** Work in progress. Code and tests for the leakage-free split and the training loop are in place; results will follow once the data is downloaded.

## Plan

1. **Split honestly.** PlantVillage photographed most leaves several times. Group near-duplicate photos by perceptual hash, check the grouping against the authors' own leaf map, and compare accuracy under a random split and a grouped split.
2. **Lab to field.** Fine-tune EfficientNet-B0 on the 28 classes shared with PlantDoc (field photos), then test on PlantDoc.
3. **Why it fails, and fixes.** Grad-CAM on lab vs field images; heavy augmentation, background cropping, a frozen DINOv2/CLIP linear probe, and fine-tuning with 5/10/20 field images per class.
4. **On a phone.** Int8 quantisation or Core ML export: size, latency, accuracy.

## Data

| Dataset | Images | Licence |
|---|---|---|
| [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) (Hughes & Salathé 2015; Mohanty et al. 2016) | 54,306 lab photos, 38 classes | CC BY-SA 3.0 |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) (Singh et al. 2020) | about 2,600 field photos, 28 classes | CC BY 4.0 |

All 28 PlantDoc classes have a PlantVillage counterpart (`plantlab/classes.py`). The ten PlantVillage-only classes are left out.

## Running it

```bash
pip install -r requirements.txt
python scripts/fetch_data.py   # roughly 1-2 GB into data/
pytest -q
```

## License

MIT for the code. The datasets keep their own licences.
