"""A small logistic regression (with a light ridge penalty) and the scores we judge it by.

Plain numpy, no black boxes: each variable gets one weight, so every pick can
say which variables pushed it which way.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Logit:
    names: list[str]
    ridge: float = 2.0
    intercept: bool = True
    mean: np.ndarray = field(default=None, repr=False)
    std: np.ndarray = field(default=None, repr=False)
    coef: np.ndarray = field(default=None, repr=False)  # [intercept, w1..wk] on standardized inputs

    def _prep(self, X: pd.DataFrame) -> np.ndarray:
        Z = (X[self.names].to_numpy(float) - self.mean) / self.std
        Z = np.where(np.isfinite(Z), Z, 0.0)  # missing -> average
        lead = np.ones((len(Z), 1)) if self.intercept else np.zeros((len(Z), 0))
        return np.column_stack([lead, Z])

    def fit(self, X: pd.DataFrame, y: np.ndarray, w: np.ndarray | None = None,
            offset: np.ndarray | None = None) -> "Logit":
        """offset: a starting log-odds per row (e.g. the betting line), so the
        weights learn only what to add to it."""
        A = X[self.names].to_numpy(float)
        self.mean = np.nanmean(A, axis=0) if len(self.names) else np.zeros(0)
        sd = np.nanstd(A, axis=0) if len(self.names) else np.zeros(0)
        self.mean = np.where(np.isfinite(self.mean), self.mean, 0.0)
        self.std = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
        Z = self._prep(X)
        y = np.asarray(y, float)
        w = np.ones(len(y)) if w is None else np.asarray(w, float)
        off = np.zeros(len(y)) if offset is None else np.asarray(offset, float)
        k = Z.shape[1]
        pen = np.full(k, self.ridge)
        if self.intercept:
            pen[0] = 0.0
        b = np.zeros(k)
        for _ in range(50):
            p = 1 / (1 + np.exp(-(off + Z @ b)))
            g = Z.T @ (w * (p - y)) + pen * b
            H = (Z * (w * p * (1 - p))[:, None]).T @ Z + np.diag(pen) + 1e-9 * np.eye(k)
            step = np.linalg.solve(H, g)
            b -= step
            if np.max(np.abs(step)) < 1e-7:
                break
        self.coef = b
        return self

    def predict(self, X: pd.DataFrame, offset: np.ndarray | None = None) -> np.ndarray:
        off = 0.0 if offset is None else np.asarray(offset, float)
        return 1 / (1 + np.exp(-(off + self._prep(X) @ self.coef)))

    def drivers(self, X: pd.DataFrame) -> np.ndarray:
        """Each variable's push on the log-odds for each row (positive = toward 'yes')."""
        k = 1 if self.intercept else 0
        return self._prep(X)[:, k:] * self.coef[k:]


def log_loss(y, p) -> float:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def accuracy(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p > 0.5) == (y > 0.5)))


def scores(y, p) -> dict:
    return {"n": int(len(y)), "acc": round(accuracy(y, p), 4), "brier": round(brier(y, p), 4),
            "logloss": round(log_loss(y, p), 4)}


def bands(y, p, cuts=(0.5, 0.55, 0.6, 0.7, 1.01)) -> list[dict]:
    """How often picks hit, grouped by how sure the model was (its chance for the side it picked)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    conf = np.maximum(p, 1 - p)
    hit = (p > 0.5) == (y > 0.5)
    out = []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.sum():
            out.append({"band": f"{int(lo * 100)}-{min(int(hi * 100), 100)}%", "n": int(m.sum()),
                        "expected": round(float(conf[m].mean()), 3), "hit": round(float(hit[m].mean()), 3)})
    return out
