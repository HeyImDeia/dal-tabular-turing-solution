"""Recover integer units of an affine-transformed, six-decimal measurement.

The spacing estimator in marginal.grid is fast but can miss a lattice when
few adjacent measurements occur. A Fourier peak in the distribution of
pairwise gaps estimates its period even when there are large missing spans.
Only real reference measurements are used for fitting.
"""

from dataclasses import dataclass

import numpy as np
from scipy.fft import rfft

from .marginal import grid


@dataclass(frozen=True)
class Lattice:
    step: float
    origin: float
    support: float

    def decode(self, values):
        if self.step <= 0:
            raise ValueError("No reliable spacing")
        z = np.rint(np.asarray(values, dtype=float) * 1e6) - self.origin
        units = np.rint(z / self.step)
        return units.astype(np.int64), np.abs(z - units * self.step)


def _peaks(points, limit=65536):
    gaps = np.concatenate([points[k:] - points[:-k] for k in range(1, min(len(points), 16))])
    gaps = gaps[gaps < limit]
    if len(gaps) < 19:
        return []
    spectrum = rfft(np.bincount(gaps, minlength=limit).astype(float), 4 * limit).real
    peaks = np.flatnonzero((spectrum[1:-1] >= spectrum[:-2]) & (spectrum[1:-1] > spectrum[2:])) + 1
    peaks = peaks[peaks > 6]
    top = peaks[np.argsort(-spectrum[peaks])[:14]]
    return (top / (4 * limit)).tolist()


def _slope(x, err, good):
    z = x[:, None] - np.sum(good * x[:, None], axis=0) / np.maximum(1, good.sum(0))
    return np.sum(good * z * err, axis=0) / np.maximum(1, np.sum(good * z**2, axis=0))


def estimate(values):
    """Estimate period and origin in millionths of displayed units."""
    u = np.unique(np.rint(np.asarray(values) * 1e6).astype(np.int64))
    missing = Lattice(0.0, 0.0, 0.0)
    if len(u) < 10:
        return missing
    confidence, step, origin = grid(values)
    if confidence > 0.998 and step > 0:
        period = step * 1e6
        z = (u - origin * 1e6) / period
        dist = np.abs(z - np.rint(z)) * period
        if np.quantile(dist, 0.998) < 0.57:
            return Lattice(period, origin * 1e6, float(np.mean(dist < 0.57)))
    candidates = ([1e-6 / step] if step > 0 else []) + _peaks(u)
    if not candidates:
        return missing
    f = np.array(candidates)
    center = np.median(u)
    x = u - center
    # Start near the median to avoid aliasing over long distances, then
    # gradually include the tails as the period estimate becomes more precise.
    for width in (0.6, 2, 6, 18, 54, 162, 486, np.inf):
        z = x[np.abs(x) < width * 65536]
        if len(z) < 8:
            continue
        for _ in range(2):
            cycles = z[:, None] * f
            phase = np.angle(np.exp(2j * np.pi * cycles).mean(0)) / (2 * np.pi)
            err = cycles - phase
            err -= np.rint(err)
            good = np.abs(err) < np.clip(f * 0.65, 0.19, 0.5)
            f = np.maximum(f - _slope(z, err, good), 1e-12)
    v = x[:, None] * f
    phase = np.angle(np.exp(2j * np.pi * v).mean(0)) / (2 * np.pi)
    err = v - phase
    err -= np.rint(err)
    for tolerance in (2.5, 1.2, 0.8, 0.59, 0.55):
        good = np.abs(err) < tolerance * f
        update = _slope(x, err, good) * (good.sum(0) > 5)
        f = np.maximum(f - update, 1e-12)
        v = x[:, None] * f
        phase = np.angle(np.sum(good * np.exp(2j * np.pi * v), axis=0)) / (2 * np.pi)
        err = v - phase
        err -= np.rint(err)
    # Penalise the fraction a uniform phase would match by chance.
    hit = (np.abs(err) <= 0.554 * f).mean(0)
    score = hit - 1.108 * f + 0.08 * np.abs(np.exp(2j * np.pi * v).mean(0))
    score[f < 1e-8] = -np.inf
    if not np.isfinite(score.max()):
        return missing
    j = np.argmax(score)
    return Lattice(float(1 / f[j]), float(center + phase[j] / f[j]), float(hit[j]))
