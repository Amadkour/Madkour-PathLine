"""D131: lean inference preprocessing, numpy only (no torch, no Lines/collate), for every CPU speed claim.
prep_line(grey, height, prep) gives the same float32 [1, 1, height, W8] input as the training-side path
(resize -> invert -> data.preprocess -> Lines -> collate), bit for bit, plus the true width."""
import numpy as np
from PIL import Image
import data as D


def prep_line(grey, height=64, prep="d"):
    im = Image.fromarray(grey)
    im = im.resize((max(8, round(im.width * height / im.height)), height), Image.BILINEAR)
    a = D.preprocess(255 - np.asarray(im, dtype=np.uint8), prep)
    w = a.shape[1]
    x = np.zeros((1, 1, height, (w + 7) // 8 * 8), np.float32)
    x[0, 0, :, :w] = a.astype(np.float32) / 255.0
    return x, w
