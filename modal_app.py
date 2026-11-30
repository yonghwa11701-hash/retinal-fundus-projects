"""Run the fundus projects on a Linux cloud GPU with Modal.

  modal run modal_app.py::dr          # C: DR grading, DINOv2 + ResNet-18
  modal run modal_app.py::vessels     # D: vessel segmentation on FIVES
  modal volume get retinal-fundus results ./results   # copy results back
"""
import subprocess
from pathlib import Path

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("unar", "curl")
    .pip_install("torch==2.15.0", "torchvision==0.29.2", "timm==1.0.31", "numpy==2.5.5",
                 "scikit-learn==1.9.1", "pillow", "segmentation-models-pytorch==0.6.0")
    .add_local_file("dr_grading.py", "/root/dr_grading.py")
    .add_local_file("vessels.py", "/root/vessels.py")
)
vol = modal.Volume.from_name("retinal-fundus", create_if_missing=True)
app = modal.App("retinal-fundus-projects", image=image)
V = Path("/vol")

RETINA = "https://zenodo.org/records/10519652/files/retinamnist_224.npz?download=1"
FIVES = "https://ndownloader.figshare.com/files/34969398"


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=3600)
def dr():
    data = V / "data/retinamnist_224.npz"
    if not data.exists():
        data.parent.mkdir(parents=True, exist_ok=True)
        run(["curl", "-sSL", "-o", str(data), RETINA])
    for m in ["dinov2_vits14", "resnet18"]:
        run(["python", "/root/dr_grading.py", "--model", m, "--data", str(data), "--out", str(V / "results")])
    vol.commit()


@app.function(gpu="L4", volumes={"/vol": vol}, timeout=7200, memory=32768)
def vessels():
    root = V / "data/fives"
    have_images = root.exists() and any(root.rglob("*.png"))
    if not have_images:
        root.mkdir(parents=True, exist_ok=True)
        rar = V / "data/fives.rar"
        if not rar.exists():
            run(["curl", "-sSL", "-o", str(rar), FIVES])
        # 2 of ~1,600 archive members (an .xlsx and train/Original/447_G.png) fail to extract; logged, pair skipped
        subprocess.run(["unar", "-q", "-f", "-o", str(root), str(rar)], check=False)
        vol.commit()
    run(["python", "/root/vessels.py", "--root", str(root), "--out", str(V / "results")])
    vol.commit()
