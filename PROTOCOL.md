# Protocol: fundus photography projects (diabetic retinopathy grading and vessel segmentation)

Written and fixed before any model was trained (30 Nov 2026). Both run on a Linux cloud GPU (Modal, NVIDIA L4).

## C. Diabetic retinopathy grading from fundus photographs
- Data: **RetinaMNIST** (MedMNIST v2, 224 px, CC BY 4.0), from the DeepDRiD challenge. Official splits: train 1,080, validation 120, test 400. Labels: DR grade 0–4.
- Models: **DINOv2 ViT-S/14** (`timm`) and **ResNet-18** (ImageNet), full fine-tune, 5-class softmax.
- Training: AdamW (lr 5e-5 ViT, 3e-4 ResNet), weight decay 0.05, cosine schedule with warm-up, class-weighted cross-entropy, augmentation (random resized crop 0.85–1.0, horizontal and vertical flip, rotation ±15°, brightness/contrast ±10%), batch 32, 30 epochs, seed 42. Checkpoint chosen on validation quadratic weighted kappa.
- Outcomes (test set, used once): quadratic weighted kappa (primary) with 95% bootstrap CI; accuracy; macro F1; and **referable DR (grade ≥ 2)**: AUROC (score = P(grade ≥ 2)), sensitivity, specificity, precision and F1 at the arg-max decision.

## D. Retinal vessel segmentation
- Data: **FIVES** (Jin et al., Scientific Data 2022, doi:10.1038/s41597-022-01564-3; CC BY 4.0): 800 fundus photographs (2048 × 2048) with manual vessel annotations; official split 600 train / 200 test, across normal, AMD, diabetic retinopathy and glaucoma.
- Preprocessing: resize to 1024 × 1024; train on random 512 × 512 crops; predict on the full 1024 image; resize prediction back to 2048 for scoring.
- Model: **U-Net with an ImageNet-pretrained ResNet-34 encoder** (`segmentation_models_pytorch`).
- Training: 60 of the 600 training images held out for validation (seed 42); Dice + binary cross-entropy loss; AdamW lr 3e-4, cosine; flips and ±15° rotation; batch 8; 40 epochs. Checkpoint chosen on validation Dice.
- Outcomes (200 test images, used once): Dice, sensitivity, specificity, accuracy and AUROC at pixel level, per image then averaged (mean and 95% bootstrap CI over images), overall and by disease group. Threshold 0.5.

## Limitations stated in advance
- RetinaMNIST is small (1,080 training images) and downsampled to 224 px, which removes fine lesions such as microaneurysms; grades 3–4 are rare.
- FIVES comes from one centre and camera; no external test set.
- Neither dataset includes wide-field (Optos/CLARUS) images.
