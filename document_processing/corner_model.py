"""SafeScan - AI page-corner finder (small neural network) + classic refinement.

CornerNet = MobileNetV3-Small (pretrained on ImageNet) with a small head that predicts:
  * 8 numbers: the 4 page corners (x, y) as fractions of the image size (0-1)
  * 1 number:  how sure it is that there is a document in the photo at all
Input: the photo resized to 224 x 224.

find_document_ai(..., refine=True) = "AI + classic": the network gives a rough page shape,
then the closest classic candidate (sharp edges) is used if it agrees, for pixel precision.
"""
import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image

from . import scanner as sc

INPUT = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
FLIP_ORDER = [1, 0, 3, 2]          # after a left-right flip: tl<->tr, bl<->br


class CornerNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = torchvision.models.mobilenet_v3_small(weights=weights).features   # -> 576 x 7 x 7
        self.reduce = nn.Sequential(nn.Conv2d(576, 64, 1), nn.BatchNorm2d(64), nn.Hardswish())
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, 256), nn.Hardswish(),
                                  nn.Dropout(0.2), nn.Linear(256, 9))

    def forward(self, x):
        out = self.head(self.reduce(self.features(x)))
        return torch.sigmoid(out[:, :8]), out[:, 8]          # corners in 0-1, document logit


def to_input(image):
    """PIL image -> normalised float array 3 x 224 x 224 (aspect ratio is not kept, corners are relative)."""
    a = np.asarray(image.convert('RGB').resize((INPUT, INPUT), Image.BILINEAR), np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1)


def load(path, device='cpu'):
    model = CornerNet(pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def predict(model, image, device='cpu'):
    """Return (corners in pixels as 4x2 array tl,tr,br,bl, probability that a document is present)."""
    x = torch.from_numpy(to_input(image))[None].to(device)
    corners, logit = model(x)
    w, h = image.size
    pts = corners[0].float().cpu().numpy().reshape(4, 2) * [w, h]
    return sc.order_corners(pts), float(torch.sigmoid(logit[0]))


def refine(image, rough, min_iou=0.80):
    """Snap the AI's rough shape to the best-agreeing classic candidate (sharp edges), if one is close."""
    best, best_iou = None, min_iou
    for quad, support, _ in sc.candidate_quads(image):
        if support < 0.35:
            continue
        iou = sc.quad_iou(quad, rough, image.size)
        if iou > best_iou:
            best, best_iou = quad, iou
    return best if best is not None else rough


def find_document_ai(image, model, device='cpu', refine_with_classic=True, min_prob=0.5):
    """AI page finder. Returns corners (4x2, pixels) or None if the network thinks there is no document."""
    corners, prob = predict(model, image, device)
    if prob < min_prob:
        return None
    return refine(image, corners) if refine_with_classic else corners
