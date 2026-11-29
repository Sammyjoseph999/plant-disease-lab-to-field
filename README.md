# Plant disease: from lab photos to field photos

**Question.** Plant disease classifiers trained on PlantVillage report 99% accuracy. How much of that is real, how much survives on photos taken outside the lab, what closes the gap, and does it still work once shrunk for a phone?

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

## Results (part B): what closes the gap?

All scored on the same 222 clean PlantDoc test images (its test set minus anything within 4 hash bits of a PlantDoc training image). Few-shot rows are the mean of 3 random draws of field photos, with the range.

| Method | Field labels per class | Field accuracy |
|---|---|---|
| Part A model | 0 | 27.0% |
| Linear probe on frozen ImageNet features, trained on lab photos | 0 | 32.4% |
| Heavy augmentation | 0 | 33.8% |
| Heavy augmentation + averaged test-time crops | 0 | 36.9% |
| Linear probe on frozen DINOv2-small features, trained on lab photos | 0 | **46.4%** |
| Fine-tune from ImageNet | 5 | 34.8% (31.5–37.8) |
| Fine-tune the lab model | 5 | 45.5% (41.9–49.1) |
| Linear probe on frozen DINOv2-small features | 5 | 50.0% (44.1–53.2) |
| Fine-tune the lab model | 10 | 49.5% (46.8–52.3) |
| Linear probe on frozen DINOv2-small features | 10 | 58.0% (55.9–59.9) |
| Fine-tune from ImageNet | 20 | 58.3% (55.4–60.8) |
| Fine-tune the lab model | 20 | 62.3% (60.8–63.5) |
| Linear probe on frozen DINOv2-small features | 20 | 62.9% (61.3–65.8) |

![Few-shot](images/few_shot.png)

- **Self-supervised features transfer best.** DINOv2-small, pre-trained without labels on a broad image collection, with only a linear probe on top: 46.4% in the field from lab photos alone, against 36.9% for the best other label-free method. With 5 or 10 field photos per class it beats fine-tuning the whole lab model on the same photos; at 20 per class the two are level.
- **Heavy augmentation and test-time crops help, for free.** Together they add 9.9 points in the field (paired 95% interval 4.1–16.2) and cost nothing in the lab (98.1% vs 98.3%). The model is still wrong about two times in three.
- **Fine-tuning on lab photos makes the features worse for the field.** A linear probe on frozen ImageNet features trained on lab photos beats the fine-tuned lab model (32.4% vs 27.0%, not tested for significance); a probe on the fine-tuned model's own features does worst (23.0%).
- **Field labels add the most.** Fine-tuning the lab model on 5 field photos per class (about 140 in all) adds 12.2 points over heavy augmentation with crops (seed 0; paired interval 4.5–19.8). With 20 per class it reaches 62%.
- **The lab model is still a good starting point when labels are scarce:** 10.7 points ahead of ImageNet at 5 per class, 4.0 at 20.
- **Grad-CAM shows some right answers for the wrong reason.** In the notebook's examples, correct field answers for tomato late blight and grape black rot have their heat on the fruit, not the diseased leaf. A dozen heat maps are anecdotes, so the fixes are judged by accuracy.

![Grad-CAM](images/gradcam.png)

## Results (part C): on a phone

Core ML conversions, scored on the lab test set (7,818 images) and the clean field test set (222). Agreement is the share of images where the compressed model gives the same answer as the original. Latency is the median of 100 single-image runs on an Apple M5 Pro laptop (GPU/Neural Engine), not on a phone.

| Model | Format | Size | Lab | Field | Agreement (lab / field) | Latency |
|---|---|---|---|---|---|---|
| Heavy augmentation | PyTorch, 32-bit | 16.4 MB | 98.1% | 36.9% | | 7.5 ms (MPS) |
| | Core ML, 16-bit | 8.2 MB | 98.0% | 38.3% | 99.7% / 96.4% | 0.43 ms |
| | Core ML, 8-bit | 4.3 MB | 98.0% | 37.4% | 99.8% / 97.3% | 0.42 ms |
| | Core ML, 4-bit palette | 2.2 MB | 8.1% | 7.2% | 7.9% / 10.4% | 0.42 ms |
| 20 field photos per class | PyTorch, 32-bit | 16.5 MB | 69.4% | 63.1% | | 7.4 ms (MPS) |
| | Core ML, 8-bit | 4.3 MB | 69.0% | 61.7% | 96.4% / 96.8% | 0.42 ms |
| 20 field photos + 200 lab photos per class | PyTorch, 32-bit | | 98.1% | 62.6% | | |

- **8-bit Core ML is the format to ship:** a quarter of the size, under half a millisecond per image, the same answer as the original on 96–100% of images.
- **4-bit compression after training breaks EfficientNet-B0.** A palette sweep: 8 bits agrees with the original on 95% of field images, 6 bits on 78%, 4 bits on 10%, and 18% even with a separate palette per 16 channels. Going that small would need compression-aware training.
- **Fine-tuning on field photos alone makes the model forget the lab (98% to 69%).** Mixing 200 lab photos per class into the same run keeps the lab at 98.1% with no loss in the field (62.6% vs 63.1%). That replay model is the one to ship.
- **Preprocessing moves field accuracy by several points.** Part C feeds full-size photos to the model; part B shrank them first. The part A model scores 31.5% on the clean field set one way and 27.0% the other, so comparisons are only made within one pipeline.

## Coming next

- Compression-aware training for 4-bit weights, and timing on an actual phone.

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
PYTHONPATH=.:scripts python scripts/train_heavy.py   # part B
PYTHONPATH=.:scripts python scripts/part_b.py
PYTHONPATH=.:scripts python scripts/lab_check.py
PYTHONPATH=.:scripts python scripts/dinov2_probe.py   # downloads facebook/dinov2-small (Apache 2.0)
PYTHONPATH=.:scripts python scripts/part_c.py         # part C, macOS only (Core ML)
PYTHONPATH=.:scripts python scripts/part_c_extra.py
pytest -q
```

Then run `notebook.ipynb`.

## Limits

- One architecture, one training seed, three epochs (few-shot runs use three draws). The lab-vs-field gap is far larger than any of these would move, but the 1-point split effect could shift with other settings.
- The leaf split relies on file names where the authors' map is missing (6 classes); about 4% of same-leaf pairs straddle a block edge there.
- PlantDoc images often show several leaves or whole plants, while PlantVillage shows one leaf on a plain background. Test-time crops recover only part of the gap (3 points on top of heavy augmentation, not significant on its own).
- Latency is measured on a laptop, not a phone; the PyTorch CPU figure (about 92 ms) is untuned eager PyTorch and is left out of the table.
- The clean field test set is small (222 images, 3–12 per class), so per-class field numbers are noisy.

## License

MIT for the code. The datasets keep their own licences. Figures that show dataset photos (`images/gradcam.png` and the notebook's Grad-CAM cell) contain PlantVillage photos (CC BY-SA 3.0) and PlantDoc photos (CC BY 4.0, collected from the web by its authors), and are shared under CC BY-SA 3.0 with attribution to both datasets.
