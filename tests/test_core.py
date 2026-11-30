"""Quick checks with synthetic data (no dataset or GPU needed).

Run: python -m pytest tests  (or: python tests/test_core.py)
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vessels
from dr_grading import evaluate


def test_vessel_scores_perfect_mask():
    gt = np.zeros((64, 64), np.uint8); gt[20:40, 30:34] = 1
    s = vessels.scores(gt.astype(float), gt)
    assert s["dice"] == 1 and s["sensitivity"] == 1 and s["specificity"] == 1


def test_augment_keeps_mask_binary_and_crop_size():
    x = torch.rand(2, 3, vessels.CROP + 32, vessels.CROP + 32)
    y = (torch.rand(2, 1, vessels.CROP + 32, vessels.CROP + 32) > 0.9).float()
    xa, ya = vessels.augment(x, y, torch.device("cpu"))
    assert xa.shape[-1] == vessels.CROP and ya.shape[-1] == vessels.CROP
    assert set(torch.unique(ya).tolist()) <= {0.0, 1.0}


def test_dr_perfect_grades():
    y = np.repeat(np.arange(5), 20)
    p = np.eye(5)[y] * 0.95 + 0.01
    r = evaluate(y, p, B=50)
    assert r["qwk"] == 1 and r["referable_auroc"] == 1 and r["referable_sensitivity"] == 1


def test_doctests():
    import doctest, dr_grading
    for mod in (vessels, dr_grading):
        r = doctest.testmod(mod)
        assert r.failed == 0, (mod.__name__, r)


def test_bad_input_is_rejected():
    y = np.arange(5); bad = np.full((5, 5), 0.5)
    try:
        evaluate(y, bad, B=5)
    except AssertionError:
        return
    raise AssertionError("evaluate accepted non-probability input")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("passed", name)
