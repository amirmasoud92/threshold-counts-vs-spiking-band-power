"""Decoding performance measures."""
import numpy as np


def dsnr(U, D):
    """Decoding signal-to-noise ratio: least-squares gain of the decoded direction D on the label U, divided by the
    robust SD (1.4826 x MAD, mean over the two axes) of the residual."""
    a = float((U * D).sum() / (U * U).sum())
    r = D - a * U
    sig = np.mean([1.4826 * np.median(np.abs(r[:, j] - np.median(r[:, j]))) for j in range(2)])
    return a / sig


def ang_err(U, D):
    """Median absolute angular error (degrees) and fraction of trials within 45 degrees."""
    e = np.abs(np.angle(np.exp(1j * (np.arctan2(D[:, 1], D[:, 0]) - np.arctan2(U[:, 1], U[:, 0])))))
    return float(np.degrees(np.median(e))), float(np.mean(e < np.pi / 4))
