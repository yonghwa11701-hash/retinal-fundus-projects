# Fundus photography: diabetic retinopathy grading and retinal vessel segmentation

Two projects on public colour fundus photographs, trained on a Linux cloud GPU (Modal, NVIDIA L4). Analysis plans, metrics and decision rules were fixed in [PROTOCOL.md](PROTOCOL.md) before training. Test sets were used once.

## C. Diabetic retinopathy grading (classification)
**Data:** RetinaMNIST (MedMNIST v2, 224 px, CC BY 4.0), from the DeepDRiD challenge. Train 1,080, validation 120, test 400 (grades 0–4: 174 / 46 / 92 / 68 / 20).
**Models:** DINOv2 ViT-S/14 (self-supervised vision transformer) and ResNet-18 (ImageNet), fully fine-tuned for 30 epochs; checkpoint chosen on validation quadratic weighted kappa.

| Model | Quadratic weighted kappa (95% CI) | Accuracy | Macro F1 | Referable DR (grade ≥ 2) AUROC | Sensitivity | Specificity | Precision | F1 |
|---|---|---|---|---|---|---|---|---|
| DINOv2 ViT-S/14 | **0.793** (0.744–0.837) | 0.627 | 0.562 | **0.932** | 0.822 | 0.895 | 0.865 | 0.843 |
| ResNet-18 | 0.758 (0.698–0.810) | 0.635 | 0.557 | 0.931 | 0.783 | 0.900 | 0.865 | 0.822 |

The vision transformer agrees better with the reference grades (kappa) and finds more referable disease at similar specificity. Exact-grade accuracy is modest for both: neighbouring grades are often confused, and 224 px images lose microaneurysms.

## D. Retinal vessel segmentation
**Data:** FIVES (Jin et al., *Scientific Data* 2022, https://doi.org/10.1038/s41597-022-01564-3, CC BY 4.0): 2048 × 2048 fundus photographs with manual vessel annotations. Official test set: 200 images, 50 each from normal, AMD, diabetic retinopathy and glaucoma eyes.
**Model:** U-Net with an ImageNet-pretrained ResNet-34 encoder (`segmentation_models_pytorch`), trained on 512 px crops of 1024 px images, Dice + BCE loss, 40 epochs (15 min on an L4); checkpoint chosen on validation Dice.

Test set (200 images; per-image metrics averaged, 95% bootstrap CI over images; scored at full 2048 px):

| Dice | Sensitivity | Specificity | Accuracy | Pixel AUROC |
|---|---|---|---|---|
| **0.902** (0.887–0.913) | 0.895 (0.879–0.908) | 0.994 (0.994–0.995) | 0.988 | 0.983 (0.977–0.988) |

By group (Dice): AMD 0.926, normal 0.912, diabetic retinopathy 0.906, **glaucoma 0.862**. In the saved examples, most misses are thin peripheral vessels.

![example](results/example_0_AMD.png)
*Left to right: fundus image (greyscale), manual annotation, model prediction.*

**Augmentation note:** in both projects the random rotation/flip matrix leaves the vertical flip off the −sin term, so on vertically flipped samples it adds a mild shear as well as rotating. It is applied identically to image and mask, so it is still a valid augmentation; the code is kept as run so the results reproduce (see the comment in `vessels.py` and `dr_grading.py`).

**Deviation from protocol:** one training image in the official archive (`train/Original/447_G.png`) is truncated and could not be read, so 599 of 600 training images were used (539 train / 60 validation). The test set is complete.

## What this does and does not show
- Both datasets come from single sources; there is no external validation, and no wide-field (Optos/CLARUS) images.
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
