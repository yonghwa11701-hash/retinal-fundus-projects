# Fundus photography: diabetic retinopathy grading and retinal vessel segmentation

Two projects on public colour fundus photographs, trained on a Linux cloud GPU (Modal, NVIDIA L4). Analysis plans, metrics and decision rules were fixed in [PROTOCOL.md](PROTOCOL.md) before training. Test sets were used once.

## C. Diabetic retinopathy grading (classification)
**Data:** RetinaMNIST (MedMNIST v2, 224 px, CC BY 4.0), from the DeepDRiD challenge. Train 1,080, validation 120, test 400 (grades 0–4: 174 / 46 / 92 / 68 / 20).
**Models:** DINOv2 ViT-S/14 (self-supervised vision transformer) and ResNet-18 (ImageNet), fully fine-tuned for 30 epochs; checkpoint chosen on validation quadratic weighted kappa.

| Model | Quadratic weighted kappa (95% CI) | Accuracy | Macro F1 | Referable DR (grade ≥ 2) AUROC | Sensitivity | Specificity | Precision | F1 |
|---|---|---|---|---|---|---|---|---|
| DINOv2 ViT-S/14 | 0.782 (0.733–0.825) | 0.630 | 0.562 | **0.938** | 0.833 | 0.895 | 0.867 | 0.850 |
| ResNet-18 | **0.791** (0.741–0.833) | 0.598 | 0.524 | 0.916 | 0.806 | 0.895 | 0.863 | 0.833 |

The two models agree with the reference grades about equally (kappa CIs overlap almost completely); DINOv2 ranks referable disease slightly better. Exact-grade accuracy is modest for both: neighbouring grades are often confused, and 224 px images lose microaneurysms. With only 120 validation images, checkpoint selection is noisy: the first run (before the augmentation fix below) had DINOv2 0.793 and ResNet-18 0.758, so the ranking between the two models should not be over-read.

## D. Retinal vessel segmentation
**Data:** FIVES (Jin et al., *Scientific Data* 2022, https://doi.org/10.1038/s41597-022-01564-3, CC BY 4.0): 2048 × 2048 fundus photographs with manual vessel annotations. Official test set: 200 images, 50 each from normal, AMD, diabetic retinopathy and glaucoma eyes.
**Model:** U-Net with an ImageNet-pretrained ResNet-34 encoder (`segmentation_models_pytorch`), trained on 512 px crops of 1024 px images, Dice + BCE loss, 40 epochs (15 min on an L4); checkpoint chosen on validation Dice.

Test set (200 images; per-image metrics averaged, 95% bootstrap CI over images; scored at full 2048 px):

| Dice | Sensitivity | Specificity | Accuracy | Pixel AUROC |
|---|---|---|---|---|
| **0.904** (0.889–0.915) | 0.893 (0.877–0.907) | 0.995 (0.994–0.995) | 0.989 | 0.984 (0.977–0.988) |

By group (Dice): AMD 0.929, normal 0.914, diabetic retinopathy 0.908, **glaucoma 0.864**. In the saved examples, most misses are thin peripheral vessels. (First run, before the augmentation fix: Dice 0.902.)

![example](results/example_0_AMD.png)
*Left to right: fundus image (greyscale), manual annotation, model prediction.*

**Correction (30 Nov 2026):** the first run's random rotation/flip matrix left the vertical flip off the −sin term, so vertically flipped samples were also sheared. This was fixed (`rotation @ diag(fx, fy)`) and both projects were re-run; the tables show the corrected runs. First-run outputs are kept in `results/v1_before_aug_fix/`.

**Deviation from protocol:** one training image in the official archive (`train/Original/447_G.png`) is truncated and could not be read, so 599 of 600 training images were used (539 train / 60 validation). The test set is complete.

## What this does and does not show
- Both datasets come from single sources; there is no external validation, and no wide-field (Optos/CLARUS) images.
- Vessel specificity, accuracy and pixel AUROC are computed over the whole image, including the black area outside the circular field of view, so they are optimistic; Dice and sensitivity do not use true negatives and are unaffected.
- RetinaMNIST is small and downsampled; grades 3–4 are rare, so per-grade estimates are noisy.
- Learning exercises on public data, not clinical tools.

## Reproduce
```bash
modal run modal_app.py::dr        # downloads RetinaMNIST, trains both models
modal run modal_app.py::vessels   # downloads FIVES (1.8 GB), trains the U-Net
modal volume get retinal-fundus results ./results
```
To run locally instead: `pip install -r requirements.txt`, then `python dr_grading.py ...` / `python vessels.py ...` (usage at the top of each file). Quick checks on synthetic data: `python tests/test_core.py`.

Test-set predictions and full metrics (including per-image vessel scores) are in `results/`. Model weights are not included.

Built with an AI coding assistant.
