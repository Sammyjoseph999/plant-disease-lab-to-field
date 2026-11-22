# Plant disease: from lab photos to field photos

**Question.** Plant disease classifiers trained on PlantVillage report 99% accuracy. How much of that is real, and how much survives on photos taken outside the lab?

![Accuracy](images/accuracy.png)

## Results (part A)

EfficientNet-B0 from ImageNet weights, fine-tuned for 3 epochs on the 28 classes PlantVillage shares with PlantDoc. Settings were fixed in advance and nothing was tuned on a test set. Intervals are 95% bootstrap; on PlantVillage they resample whole leaves, because photos of one leaf succeed or fail together.

| Trained on PlantVillage, split by | Tested on | Images | Accuracy | 95% interval |
|---|---|---|---|---|
| random images | PlantVillage | 7,707 | 99.3% | 99.1–99.6% |
| leaf | PlantVillage | 7,818 | 98.3% | 96.9–99.2% |
| leaf | PlantDoc field photos | 2,543 | 25.1% | 23.4–26.7% |

Chance is 3.6% (uniform) or 7.4% (always the commonest class).

## Findings

- **A random split leaks, but the lab score barely moves.** PlantVillage photographed each leaf about 5 times (median 4). Under a random split, over 99.5% of test images whose leaf is known (five seeds) have a photo of the same leaf in training. Splitting by leaf moves accuracy from 99.3% to 98.3%: the error rate goes up 2.5 times, but the honest lab score is still very high.
- **The usual near-duplicate check fails here.** Photos of one leaf are rotated and flipped, and perceptual hashes (pHash) change under rotation. Scored against the dataset authors' own leaf map, pHash never finds same-leaf pairs without joining unrelated leaves first. What works is the file names: photos of one leaf are consecutive camera shots, and runs of 100 shot numbers keep 96% of same-leaf pairs together.
- **In the field the model fails.** On PlantDoc it gets 25% right. It names the wrong crop 52% of the time, and two lab classes (grape black rot, tomato late blight) take 37% of all its field answers. Nine of the 28 classes are almost never right (under 10% recall), five never.
- **It is confidently wrong.** When wrong on field photos it is 63% confident on average; calibration error is 0.41, against 0.006 in the lab. A confidence threshold would not rescue it.
- **Leakage flatters the test, not the model.** The leaky and the leaf-split models do the same in the field (24.2% vs 25.1%).
- **PlantDoc has its own problems.** 14 of its 236 test images are exact copies of its training images, 34 of 71 near-identical pairs carry different labels, and at least 6% of its images are stock photos by file name.

![Field recall by class](images/field_by_class.png)

## Coming next

- **Part B.** Grad-CAM on lab vs field images, and fixes: heavier augmentation, background cropping, frozen DINOv2/CLIP features with a linear probe, and fine-tuning with 5/10/20 field images per class.
- **Part C.** Int8 quantisation or Core ML export: size, latency and accuracy on a phone-sized budget.

## Method

- **Classes.** All 28 PlantDoc classes map to a PlantVillage class (`plantlab/classes.py`); the ten PlantVillage-only classes are dropped.
- **Split by leaf.** The authors' leaf id where their map has one (22 of 28 classes); otherwise the run of 100 consecutive shots. About 20% of each class goes to test (`plantlab/dedup.py`).
- **Training.** AdamW (lr 3e-4, weight decay 1e-4), cosine decay, batch 64, random resized crops and flips, 224 px, on Apple MPS (`scripts/part_a.py`, about 13 minutes per model).
- **Scoring.** PlantDoc train and test images together, after dropping 29 exact duplicate files (`scripts/summarise_a.py`). Crop accuracy counts a prediction as right if the crop matches, whatever the disease.

## Data

| Dataset | Images | Licence |
|---|---|---|
| [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) (Hughes & Salathé 2015; Mohanty et al. 2016) | 54,305 lab photos, 38 classes (38,542 in the 28 shared) | CC BY-SA 3.0 |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) (Singh et al. 2020) | 2,572 field and web photos, 28 classes | CC BY 4.0 |

The exact commits used are written to `data/sources.txt` by the download script.

## Running it

```bash
pip install -r requirements.txt
python scripts/fetch_data.py                   # about 3.5 GB on disk, into data/
PYTHONPATH=. python scripts/build_index.py     # file index, leaf ids, hashes
PYTHONPATH=. python scripts/part_a.py          # trains two models
PYTHONPATH=. python scripts/summarise_a.py
pytest -q
```

Then run `notebook.ipynb`.

## Limits

- One architecture, one seed, three epochs. The lab-vs-field gap is far larger than any of these would move, but the 1-point split effect could shift with other settings.
- The leaf split relies on file names where the authors' map is missing (6 classes); about 4% of same-leaf pairs straddle a block edge there.
- PlantDoc images often show several leaves or whole plants, while PlantVillage shows one leaf on a plain background. Part of the gap is framing, which part B tests with cropping.

## License

MIT for the code. The datasets keep their own licences.
