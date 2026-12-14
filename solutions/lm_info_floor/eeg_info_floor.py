"""Empirical audit of the LM Information Floor on real EEG speech data (OpenNeuro ds003626).

Dataset: Nieto et al. (2022), "Thinking out loud, an open-access EEG-based BCI dataset
for inner speech recognition", Nature Scientific Data (OpenNeuro ds003626, CC0).
Conditions: Pronounced (overt) speech, Inner (imagined) speech, Visualized condition.
Classes (m = 4): Up (Arriba), Down (Abajo), Right (Derecha), Left (Izquierda).
Modalities: 128-ch ICA-cleaned scalp EEG + 8-ch EXG (EOG/EMG).

Tests four diagnostics derived from Theorem 1 (solutions/lm_info_floor/solution.md)
and Abrahao (arXiv:2607.09487):
  1. Exact Theorem 1 chain audit on Leave-One-Session-Out (LOSO) and Leave-One-Subject-Out
     (LOSO-subj) regularized softmax decoders:
         I_k <= (1/8) E[w(H - mu)^2] <= (L^2 / 8) D_k <= (R^2 / 2) D_k
     contrasted against held-out true decodable MI lower bound (Delta CE) and noise/permuted nulls.
  2. Three-level dimensionless variance decomposition (within-word W, within-condition
     word-identity B_k, between-condition C): naive vs. unbiased cross-session & cross-subject.
  3. Time-window and modality confound check: Pre-cue [-0.5, 0]s, Visual Cue [0, 0.5]s,
     Speech Action [0.5, 3.0]s, Rest [3.0, 4.0]s, for both 128-ch EEG and 8-ch EXG.
  4. Context-conditioned EEG + LM prior audit (Jo et al. noise-baseline lens):
     I(Y_hat; X | ctx) <= (1/8) E[w(h(X, ctx) - mu_ctx)^2] vs. Delta CE over LM-only.

Run from the repository root:
  OPENBLAS_NUM_THREADS=1 .venv/bin/python -B solutions/lm_info_floor/eeg_info_floor.py --data-dir <path>
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.signal import butter, filtfilt, welch
from scipy.special import log_softmax, softmax

COND_NAMES = {0: "Pronounced", 1: "Inner", 2: "Visualized"}
CLASS_NAMES = {0: "Up", 1: "Down", 2: "Right", 3: "Left"}
WINDOWS = {
    "precue": (-0.5, 0.0),
    "cue": (0.0, 0.5),
    "action": (0.5, 3.0),
    "rest": (3.0, 4.0),
}
BANDS = [
    ("delta", 1.0, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 80.0),
]


# ---------------------------------------------------------------------------
# Pure-Python MNE FIFF epoch reader (no mne dependency required)
# ---------------------------------------------------------------------------
def read_fif_epochs(path: Path) -> Tuple[np.ndarray, float, np.ndarray, List[str], np.ndarray]:
    """Read an MNE -epo.fif file -> (data[N,C,T] float32, sfreq, times, ch_names, fiff_events)."""
    raw = path.read_bytes()
    pos = 0
    sfreq = None
    first_samp = None
    last_samp = None
    ch_names: List[str] = []
    ch_scales: List[float] = []
    epochs = None
    fiff_events = None
    n_bytes = len(raw)

    while pos + 16 <= n_bytes:
        kind, dtype, size, next_pos = struct.unpack(">iiii", raw[pos : pos + 16])
        off = pos + 16
        if kind == 201:  # FIFF_SFREQ
            sfreq = struct.unpack(">f", raw[off : off + 4])[0]
        elif kind == 203:  # FIFF_CH_INFO
            _, _, _, rng, cal = struct.unpack(">iiiff", raw[off : off + 20])
            name = raw[off + 80 : off + 96].split(b"\x00")[0].decode("latin1")
            ch_names.append(name)
            ch_scales.append(float(rng * cal))
        elif kind == 208:  # FIFF_FIRST_SAMPLE
            first_samp = struct.unpack(">i", raw[off : off + 4])[0]
        elif kind == 209:  # FIFF_LAST_SAMPLE
            last_samp = struct.unpack(">i", raw[off : off + 4])[0]
        elif kind == 3561:  # FIFF_MNE_EVENTS
            fiff_events = np.frombuffer(raw, dtype=">i4", count=size // 4, offset=off).reshape(-1, 3).copy()
        elif kind == 302:  # FIFF_EPOCH
            base = dtype & 0xFFFF
            dt_str = ">f8" if base == 5 else ">f4"
            itemsize = 8 if base == 5 else 4
            ndim = struct.unpack(">i", raw[off + size - 4 : off + size])[0]
            dims = struct.unpack(f">{ndim}i", raw[off + size - 4 * (ndim + 1) : off + size - 4])
            count = (size - 4 * (ndim + 1)) // itemsize
            arr = np.frombuffer(raw, dtype=dt_str, count=count, offset=off).reshape(dims[::-1])
            epochs = arr.astype(np.float32, copy=True)

        if next_pos == 0:
            pos += 16 + size
        elif next_pos == -1:
            break
        else:
            pos = next_pos

    if epochs is None or sfreq is None or first_samp is None or last_samp is None:
        raise ValueError(f"Incomplete FIFF file: {path}")

    scales = np.asarray(ch_scales, dtype=np.float32)
    if len(scales) == epochs.shape[1] and not np.allclose(scales, 1.0):
        epochs *= scales[None, :, None]

    times = np.arange(first_samp, last_samp + 1, dtype=np.float64) / float(sfreq)
    assert len(times) == epochs.shape[2], (len(times), epochs.shape)
    return epochs, float(sfreq), times, ch_names, fiff_events


def load_session(ses_dir: Path, modality: str = "eeg") -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Load (X[N,C,T], labels[N], conds[N], sfreq, times) for one session."""
    events = np.load(ses_dir / "events.dat", allow_pickle=True)
    fif_path = ses_dir / f"{modality}-epo.fif"
    X, sfreq, times, _, fiff_events = read_fif_epochs(fif_path)
    assert len(events) == X.shape[0], (len(events), X.shape[0])
    if fiff_events is not None:
        assert np.array_equal(events[:, 0], fiff_events[:, 0]), "Event sample mismatch!"
    labels = events[:, 1].astype(np.int64)
    conds = events[:, 2].astype(np.int64)
    return X, labels, conds, sfreq, times


# ---------------------------------------------------------------------------
# EEG feature extractors (strictly per-trial, zero cross-trial leakage)
# ---------------------------------------------------------------------------
def extract_bandpower(X: np.ndarray, sfreq: float, times: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """Log bandpower across 5 canonical bands -> [N, C * 5]."""
    mask = (times >= t0) & (times <= t1)
    seg = X[:, :, mask].astype(np.float64)
    # Remove per-trial channel DC offset
    seg -= seg.mean(axis=-1, keepdims=True)
    nperseg = min(seg.shape[-1], 128)
    freqs, psd = welch(seg, fs=sfreq, nperseg=nperseg, axis=-1)
    feats = []
    for _, f_lo, f_hi in BANDS:
        fmask = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(fmask):
            idx = int(np.argmin(np.abs(freqs - 0.5 * (f_lo + f_hi))))
            bp = psd[:, :, idx]
        else:
            bp = psd[:, :, fmask].mean(axis=-1)
        feats.append(np.log(np.maximum(bp, 1e-24)))
    return np.concatenate(feats, axis=1)


def extract_erp(X: np.ndarray, sfreq: float, times: np.ndarray, t0: float, t1: float, n_bins: int = 8) -> np.ndarray:
    """Strictly within-window low-pass (<=15 Hz) downsampled ERP -> [N, C * n_bins].

    Slicing before filtering guarantees zero backward bleed from later action/EMG windows
    into earlier negative-control windows (such as pre-cue [-0.5, 0.0]s).
    """
    mask = (times >= t0) & (times <= t1)
    seg = X[:, :, mask].astype(np.float64).copy()
    if t0 >= 0.0:
        bmask = (times >= -0.5) & (times < 0.0)
        seg -= X[:, :, bmask].astype(np.float64).mean(axis=-1, keepdims=True)
    else:
        seg -= seg.mean(axis=-1, keepdims=True)
    b, a = butter(3, 15.0 / (0.5 * sfreq), btype="low")
    seg = filtfilt(b, a, seg, axis=-1)
    edges = np.linspace(0, seg.shape[-1], n_bins + 1, dtype=int)
    binned = [seg[:, :, edges[i] : edges[i + 1]].mean(axis=-1) for i in range(n_bins)]
    return np.concatenate(binned, axis=1)


def extract_cov_log(X: np.ndarray, sfreq: float, times: np.ndarray, t0: float, t1: float, f_hi: float = 40.0) -> np.ndarray:
    """Log-Euclidean regularized spatial covariance upper-triangle features (within-window filtered)."""
    mask = (times >= t0) & (times <= t1)
    seg = X[:, :, mask].astype(np.float64).copy()
    seg -= seg.mean(axis=-1, keepdims=True)
    b, a = butter(3, [1.0 / (0.5 * sfreq), f_hi / (0.5 * sfreq)], btype="band")
    seg = filtfilt(b, a, seg, axis=-1)
    n, c, t = seg.shape
    iu = np.triu_indices(c)
    scale = np.ones(len(iu[0]), dtype=np.float64)
    scale[iu[0] != iu[1]] = np.sqrt(2.0)  # Frobenius-norm-preserving vectorization
    out = np.empty((n, len(iu[0])), dtype=np.float64)
    eye = np.eye(c, dtype=np.float64)
    for i in range(n):
        cov = (seg[i] @ seg[i].T) / float(t)
        tr = np.trace(cov) / c
        cov = 0.95 * cov + 0.05 * max(tr, 1e-18) * eye
        evals, evecs = np.linalg.eigh(cov)
        log_cov = (evecs * np.log(np.maximum(evals, 1e-18))) @ evecs.T
        out[i] = log_cov[iu] * scale
    return out


# ---------------------------------------------------------------------------
# L2-regularized multinomial softmax readout + Theorem 1 audit
# ---------------------------------------------------------------------------
def fit_softmax(H: np.ndarray, y: np.ndarray, n_classes: int, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    """Fit centered-row L2-regularized multinomial logistic regression via L-BFGS-B."""
    n, d = H.shape
    Y = np.zeros((n, n_classes), dtype=np.float64)
    Y[np.arange(n), y] = 1.0

    def loss_grad(params):
        W = params[: n_classes * d].reshape(n_classes, d)
        b = params[n_classes * d :]
        logits = H @ W.T + b[None, :]
        log_p = log_softmax(logits, axis=1)
        p = np.exp(log_p)
        ce = -(Y * log_p).sum() / n
        reg = 0.5 * lam * np.sum(W * W)
        diff = (p - Y) / n
        gW = diff.T @ H + lam * W
        gb = diff.sum(axis=0)
        return float(ce + reg), np.concatenate([gW.ravel(), gb])

    x0 = np.zeros(n_classes * d + n_classes, dtype=np.float64)
    res = minimize(loss_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-12})
    W = res.x[: n_classes * d].reshape(n_classes, d)
    b = res.x[n_classes * d :]
    # Center rows (exact softmax invariance; matches Theorem 1 convention)
    W = W - W.mean(axis=0, keepdims=True)
    b = b - b.mean()
    return W, b


def theorem1_audit(W: np.ndarray, b: np.ndarray, H: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Evaluate Theorem 1 chain + true held-out cross-entropy gain & accuracy."""
    delta = W - W.mean(axis=0, keepdims=True)
    logits = H @ delta.T + b[None, :]
    log_q = log_softmax(logits, axis=1)
    q = np.exp(log_q)
    bar_q = q.mean(axis=0)
    # Model-realized MI: I_k = E[KL(q_H || bar_q)]
    I_real = float(np.mean(np.sum(q * (log_q - np.log(np.maximum(bar_q[None, :], 1e-30))), axis=1)))

    # Geometry quantities in Theorem 1
    mu = H.mean(axis=0)
    dH = H - mu[None, :]
    D_k = float(np.mean(np.sum(dH * dH, axis=1)))
    R = float(np.max(np.linalg.norm(delta, axis=1)))
    L = float(np.max(np.linalg.norm(delta[:, None, :] - delta[None, :, :], axis=-1)))
    # Directional width w(H - mu) = max_c delta_c^T (H - mu) - min_c delta_c^T (H - mu)
    proj = dH @ delta.T
    w_sq = float(np.mean(np.ptp(proj, axis=1) ** 2))

    width_bound = w_sq / 8.0
    diam_bound = (L ** 2) * D_k / 8.0
    rad_bound = (R ** 2) * D_k / 2.0

    # Verify Theorem 1 chain strictly (tolerance for floating point)
    tol = 1e-9 * (1.0 + rad_bound)
    assert I_real <= width_bound + tol, (I_real, width_bound)
    assert width_bound <= diam_bound + tol, (width_bound, diam_bound)
    assert diam_bound <= rad_bound + tol, (diam_bound, rad_bound)

    # True held-out decodable MI lower bound: H(p_test) - CE(y; q_H)
    n_classes = delta.shape[0]
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    p_emp = counts / counts.sum()
    p_emp_nz = p_emp[p_emp > 0]
    H_y = float(-np.sum(p_emp_nz * np.log(p_emp_nz)))
    ce = float(-np.mean(log_q[np.arange(len(y)), y]))
    delta_ce = H_y - ce
    acc = float(np.mean(np.argmax(logits, axis=1) == y))

    return {
        "I_real": I_real,
        "width_bound": width_bound,
        "diam_bound": diam_bound,
        "rad_bound": rad_bound,
        "D_k": D_k,
        "R": R,
        "L": L,
        "delta_ce": delta_ce,
        "ce": ce,
        "H_y": H_y,
        "acc": acc,
        "ratio_width": I_real / max(width_bound, 1e-18),
        "ratio_rad": I_real / max(rad_bound, 1e-18),
    }


def preprocess_fit_transform(
    H_tr: np.ndarray, H_te: np.ndarray, pca_dim: int | None = 64
) -> Tuple[np.ndarray, np.ndarray]:
    """Z-score + optional PCA fit strictly on H_tr."""
    mu = H_tr.mean(axis=0)
    sd = H_tr.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z_tr = (H_tr - mu) / sd
    Z_te = (H_te - mu) / sd
    if pca_dim is not None:
        k = min(pca_dim, Z_tr.shape[0] - 1, Z_tr.shape[1])
        if k > 0 and k < Z_tr.shape[1]:
            _, _, vt = np.linalg.svd(Z_tr, full_matrices=False)
            V = vt[:k].T
            Z_tr = Z_tr @ V
            Z_te = Z_te @ V
    return Z_tr, Z_te


def eval_loso_condition(
    feats_by_ses: List[np.ndarray],
    labels_by_ses: List[np.ndarray],
    conds_by_ses: List[np.ndarray],
    cond_id: int,
    lam_grid: Tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
    pca_dim: int | None = 48,
    seed: int = 0,
) -> Dict[str, Dict[str, float]]:
    """Leave-One-Session-Out evaluation for one condition (4-class word decoding).

    Returns aggregated metrics across folds for:
      - 'real_test': real held-out session EEG
      - 'real_train': training sessions (shows overfitting / train I_real)
      - 'noise_test': covariance-matched Gaussian noise fed to the REAL trained decoder
      - 'perm_test': decoder trained with permuted labels on training sessions
    """
    rng = np.random.default_rng(seed)
    n_ses = len(feats_by_ses)
    # Filter to cond_id and session-center each session (removes session impedance drift, no label leak)
    Xs, ys = [], []
    for X, y, c in zip(feats_by_ses, labels_by_ses, conds_by_ses):
        m = c == cond_id
        Xc = X[m].copy()
        Xc -= Xc.mean(axis=0, keepdims=True)
        Xs.append(Xc)
        ys.append(y[m])

    buckets = {k: [] for k in ("real_test", "real_train", "noise_test", "perm_test")}
    for test_s in range(n_ses):
        tr_idx = [s for s in range(n_ses) if s != test_s]
        # Inner validation across the remaining sessions to pick lambda (zero test leakage)
        best_lam = lam_grid[0]
        best_ce = float("inf")
        if len(tr_idx) >= 2:
            for lam in lam_grid:
                ces = []
                for val_s in tr_idx:
                    in_tr = [s for s in tr_idx if s != val_s]
                    H_in_tr = np.concatenate([Xs[s] for s in in_tr], axis=0)
                    y_in_tr = np.concatenate([ys[s] for s in in_tr], axis=0)
                    Z_in_tr, Z_val = preprocess_fit_transform(H_in_tr, Xs[val_s], pca_dim=pca_dim)
                    W_in, b_in = fit_softmax(Z_in_tr, y_in_tr, 4, lam)
                    ces.append(theorem1_audit(W_in, b_in, Z_val, ys[val_s])["ce"])
                if np.mean(ces) < best_ce:
                    best_ce = float(np.mean(ces))
                    best_lam = lam
        else:
            best_lam = 10.0

        H_tr = np.concatenate([Xs[s] for s in tr_idx], axis=0)
        y_tr = np.concatenate([ys[s] for s in tr_idx], axis=0)
        Z_tr, Z_te = preprocess_fit_transform(H_tr, Xs[test_s], pca_dim=pca_dim)

        W, b = fit_softmax(Z_tr, y_tr, 4, best_lam)
        buckets["real_test"].append(theorem1_audit(W, b, Z_te, ys[test_s]))
        buckets["real_train"].append(theorem1_audit(W, b, Z_tr, y_tr))

        # Covariance-matched Gaussian noise fed to the REAL trained decoder (Jo et al. noise baseline)
        mu_te = Z_te.mean(axis=0)
        cov_te = np.cov(Z_te, rowvar=False) + 1e-6 * np.eye(Z_te.shape[1])
        Z_noise = rng.multivariate_normal(mu_te, cov_te, size=len(Z_te))
        buckets["noise_test"].append(theorem1_audit(W, b, Z_noise, ys[test_s]))

        # Label-permuted training control
        y_perm = rng.permutation(y_tr)
        Wp, bp = fit_softmax(Z_tr, y_perm, 4, best_lam)
        buckets["perm_test"].append(theorem1_audit(Wp, bp, Z_te, ys[test_s]))

    out = {}
    for k, rows in buckets.items():
        keys = rows[0].keys()
        out[k] = {m: float(np.mean([r[m] for r in rows])) for m in keys}
    return out


# ---------------------------------------------------------------------------
# Three-level variance decomposition: naive vs. unbiased cross-session
# ---------------------------------------------------------------------------
def variance_decomposition(
    feats_by_ses: List[np.ndarray],
    labels_by_ses: List[np.ndarray],
    conds_by_ses: List[np.ndarray],
) -> Dict[str, float]:
    """Compute naive and unbiased cross-session 3-level variance shares.

    Hierarchy: Grand mean -> Condition (Pronounced/Inner/Visualized) -> Word (Up/Down/Right/Left) -> Trial.
    Each session is z-scored independently (no label info) to remove session impedance drift.
    """
    Z_ses = []
    for X in feats_by_ses:
        mu = X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, keepdims=True)
        sd[sd < 1e-12] = 1.0
        Z_ses.append((X - mu) / sd)

    # Pooled naive decomposition (Abrahao measurement.tex exact law of total variance)
    Z_all = np.concatenate(Z_ses, axis=0)
    y_all = np.concatenate(labels_by_ses, axis=0)
    c_all = np.concatenate(conds_by_ses, axis=0)
    N = len(Z_all)
    grand_mu = Z_all.mean(axis=0)
    V_tot = float(np.mean(np.sum((Z_all - grand_mu) ** 2, axis=1)))

    C_naive = 0.0
    B_naive_total = 0.0
    W_naive_total = 0.0
    B_naive_cond = {}
    V_cond = {}

    for k in (0, 1, 2):
        mk = c_all == k
        Zk = Z_all[mk]
        yk = y_all[mk]
        Nk = len(Zk)
        m_k = Zk.mean(axis=0)
        C_naive += (Nk / N) * float(np.sum((m_k - grand_mu) ** 2))
        V_cond[k] = float(np.mean(np.sum((Zk - m_k) ** 2, axis=1)))
        Bk = 0.0
        Wk = 0.0
        for c in range(4):
            mc = yk == c
            Zkc = Zk[mc]
            mu_kc = Zkc.mean(axis=0)
            Bk += (len(Zkc) / Nk) * float(np.sum((mu_kc - m_k) ** 2))
            Wk += (len(Zkc) / Nk) * float(np.mean(np.sum((Zkc - mu_kc) ** 2, axis=1)))
        B_naive_cond[k] = Bk / V_cond[k]
        B_naive_total += (Nk / N) * Bk
        W_naive_total += (Nk / N) * Wk

    assert abs((C_naive + B_naive_total + W_naive_total) - V_tot) < 1e-6 * V_tot

    # Unbiased cross-session estimator: inner product of mean deviations across distinct sessions
    S = len(Z_ses)
    # Precompute per-session grand mean, condition means, condition-word means
    g_s = [Z.mean(axis=0) for Z in Z_ses]
    m_sk = {}
    mu_skc = {}
    for s in range(S):
        for k in (0, 1, 2):
            mk = conds_by_ses[s] == k
            Zk = Z_ses[s][mk]
            yk = labels_by_ses[s][mk]
            m_sk[(s, k)] = Zk.mean(axis=0)
            for c in range(4):
                mu_skc[(s, k, c)] = Zk[yk == c].mean(axis=0)

    pairs = [(s1, s2) for s1 in range(S) for s2 in range(s1 + 1, S)]
    # Between-condition unbiased share (weighted by condition mass)
    cond_weights = {k: float(np.mean(c_all == k)) for k in (0, 1, 2)}
    C_unb = 0.0
    B_unb_cond = {}
    B_unb_total = 0.0
    for k in (0, 1, 2):
        ck = np.mean([float(np.dot(m_sk[(s1, k)] - g_s[s1], m_sk[(s2, k)] - g_s[s2])) for s1, s2 in pairs])
        C_unb += cond_weights[k] * ck
        bk_terms = []
        for s1, s2 in pairs:
            bk_pair = np.mean([
                float(np.dot(mu_skc[(s1, k, c)] - m_sk[(s1, k)], mu_skc[(s2, k, c)] - m_sk[(s2, k)]))
                for c in range(4)
            ])
            bk_terms.append(bk_pair)
        bk = float(np.mean(bk_terms))
        B_unb_cond[k] = bk / V_cond[k]
        B_unb_total += cond_weights[k] * bk

    return {
        "naive_C_share": C_naive / V_tot,
        "naive_B_share": B_naive_total / V_tot,
        "naive_W_share": W_naive_total / V_tot,
        "unb_C_share": C_unb / V_tot,
        "unb_B_share": B_unb_total / V_tot,
        "naive_B_Pronounced": B_naive_cond[0],
        "naive_B_Inner": B_naive_cond[1],
        "naive_B_Visualized": B_naive_cond[2],
        "unb_B_Pronounced": B_unb_cond[0],
        "unb_B_Inner": B_unb_cond[1],
        "unb_B_Visualized": B_unb_cond[2],
    }


# ---------------------------------------------------------------------------
# Context-conditioned LM + EEG fusion audit (Angle A)
# ---------------------------------------------------------------------------
def lm_fusion_audit(
    feats_by_ses: List[np.ndarray],
    labels_by_ses: List[np.ndarray],
    conds_by_ses: List[np.ndarray],
    cond_id: int,
    lm_prior_acc: float = 0.70,
    pca_dim: int | None = 48,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Simulate fusing the LOSO EEG softmax logits with a contextual LM prior.

    In each test trial, the LM assigns probability `lm_prior_acc` to the contextually
    expected word (which matches the true word with probability `lm_prior_acc`, i.e. a
    calibrated LM prior) and splits the remainder equally across the other 3 words.
    We then evaluate:
      - LM-only accuracy & CE
      - LM + real EEG: overall acc, Delta CE over LM-only, context-conditioned I(Y_hat; X | ctx),
        and Theorem 1 directional-width ceiling (1/8) E[w(h(X) - mu)^2]
      - LM + covariance-matched noise EEG (Jo et al. noise baseline)
    """
    rng = np.random.default_rng(seed)
    n_ses = len(feats_by_ses)
    Xs, ys = [], []
    for X, y, c in zip(feats_by_ses, labels_by_ses, conds_by_ses):
        m = c == cond_id
        Xc = X[m].copy()
        Xc -= Xc.mean(axis=0, keepdims=True)
        Xs.append(Xc)
        ys.append(y[m])

    # Precompute LM prior log-probs for a calibrated context predicting class k_ctx
    p_hi = lm_prior_acc
    p_lo = (1.0 - p_hi) / 3.0
    lm_log_table = np.full((4, 4), np.log(p_lo))
    np.fill_diagonal(lm_log_table, np.log(p_hi))

    res = {k: [] for k in ("lm_only", "lm_plus_real", "lm_plus_noise")}
    lam_grid = (0.1, 1.0, 10.0, 100.0)
    for test_s in range(n_ses):
        tr_idx = [s for s in range(n_ses) if s != test_s]
        # Inner CV to select lambda identically to eval_loso_condition
        best_lam, best_ce = 10.0, float("inf")
        if len(tr_idx) >= 2:
            for lam in lam_grid:
                ces = []
                for val_s in tr_idx:
                    in_tr = [s for s in tr_idx if s != val_s]
                    H_in = np.concatenate([Xs[s] for s in in_tr], axis=0)
                    y_in = np.concatenate([ys[s] for s in in_tr], axis=0)
                    Z_in, Z_val = preprocess_fit_transform(H_in, Xs[val_s], pca_dim=pca_dim)
                    W_in, b_in = fit_softmax(Z_in, y_in, 4, lam)
                    ces.append(theorem1_audit(W_in, b_in, Z_val, ys[val_s])["ce"])
                if np.mean(ces) < best_ce:
                    best_ce = float(np.mean(ces))
                    best_lam = lam
        H_tr = np.concatenate([Xs[s] for s in tr_idx], axis=0)
        y_tr = np.concatenate([ys[s] for s in tr_idx], axis=0)
        Z_tr, Z_te = preprocess_fit_transform(H_tr, Xs[test_s], pca_dim=pca_dim)
        W, b = fit_softmax(Z_tr, y_tr, 4, lam=best_lam)
        delta = W - W.mean(axis=0, keepdims=True)
        y_te = ys[test_s]
        n_te = len(y_te)

        # Sample calibrated LM context label k_ctx: equals y_te w.p. p_hi, else uniform other
        match = rng.random(n_te) < p_hi
        k_ctx = y_te.copy()
        for i in range(n_te):
            if not match[i]:
                others = [c for c in range(4) if c != y_te[i]]
                k_ctx[i] = rng.choice(others)
        lm_logits = lm_log_table[k_ctx]

        # Covariance-matched noise EEG
        cov_te = np.cov(Z_te, rowvar=False) + 1e-6 * np.eye(Z_te.shape[1])
        Z_noise = rng.multivariate_normal(Z_te.mean(axis=0), cov_te, size=n_te)

        # LM-only baseline
        log_q_lm = log_softmax(lm_logits, axis=1)
        ce_lm = float(-np.mean(log_q_lm[np.arange(n_te), y_te]))
        acc_lm = float(np.mean(np.argmax(lm_logits, axis=1) == y_te))
        res["lm_only"].append({"acc": acc_lm, "ce": ce_lm, "delta_ce_vs_lm": 0.0, "I_cond": 0.0, "width_ceil": 0.0})

        for tag, Z_eval in (("lm_plus_real", Z_te), ("lm_plus_noise", Z_noise)):
            eeg_logits = Z_eval @ delta.T + b[None, :]
            tot_logits = lm_logits + eeg_logits
            log_q = log_softmax(tot_logits, axis=1)
            ce = float(-np.mean(log_q[np.arange(n_te), y_te]))
            acc = float(np.mean(np.argmax(tot_logits, axis=1) == y_te))

            # Context-conditioned realized MI I(Y_hat; X | ctx) & Theorem 1 directional-width ceiling:
            # For each fixed context k in {0,1,2,3}, average over ALL test EEG inputs X
            I_cond_terms = []
            width_terms = []
            dZ = Z_eval - Z_eval.mean(axis=0, keepdims=True)
            w_sq = float(np.mean(np.ptp(dZ @ delta.T, axis=1) ** 2))
            for k in range(4):
                l_k = lm_log_table[k][None, :] + eeg_logits
                lq_k = log_softmax(l_k, axis=1)
                q_k = np.exp(lq_k)
                bar_k = q_k.mean(axis=0)
                I_k = float(np.mean(np.sum(q_k * (lq_k - np.log(np.maximum(bar_k[None, :], 1e-30))), axis=1)))
                assert I_k <= w_sq / 8.0 + 1e-9
                I_cond_terms.append(I_k)
                width_terms.append(w_sq / 8.0)

            res[tag].append({
                "acc": acc,
                "ce": ce,
                "delta_ce_vs_lm": ce_lm - ce,
                "I_cond": float(np.mean(I_cond_terms)),
                "width_ceil": float(np.mean(width_terms)),
            })

    return {
        tag: {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}
        for tag, rows in res.items()
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--subjects", nargs="+", default=["sub-01", "sub-02", "sub-03", "sub-04", "sub-05"])
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    # Discover available subjects/sessions for EEG and EXG
    summary = {"subjects": args.subjects, "modalities": {}}

    for modality in ("eeg", "exg"):
        print(f"\n==================== MODALITY: {modality.upper()} ====================")
        pca_dim = 48 if modality == "eeg" else None
        mod_res = {"windows": {}, "loso_action": {}, "cross_subject_action": {}, "lm_fusion_action": {}}

        # 1. Time-window x Condition unbiased 3-level variance decomposition + LOSO decoding
        for wname, (t0, t1) in WINDOWS.items():
            vd_rows = []
            loso_rows = {0: [], 1: [], 2: []}
            # Also store action-window features per subject for cross-subject & LM fusion
            subj_feats = {}
            subj_labels = {}
            subj_conds = {}

            for sub in args.subjects:
                sub_dir = args.data_dir / sub
                ses_dirs = sorted(p for p in sub_dir.glob("ses-*") if (p / f"{modality}-epo.fif").exists())
                if len(ses_dirs) < 2:
                    continue
                f_ses, y_ses, c_ses = [], [], []
                for sd in ses_dirs:
                    X, y, c, sfreq, times = load_session(sd, modality=modality)
                    # Combine Bandpower + ERP for rich spectral + temporal representation
                    F_bp = extract_bandpower(X, sfreq, times, t0, t1)
                    F_erp = extract_erp(X, sfreq, times, t0, t1, n_bins=8)
                    F = np.concatenate([F_bp, F_erp], axis=1)
                    f_ses.append(F)
                    y_ses.append(y)
                    c_ses.append(c)
                vd_rows.append(variance_decomposition(f_ses, y_ses, c_ses))
                for cid in (0, 1, 2):
                    loso_rows[cid].append(
                        eval_loso_condition(f_ses, y_ses, c_ses, cid, pca_dim=pca_dim, seed=100 + cid)
                    )
                if wname == "action":
                    subj_feats[sub] = (f_ses, y_ses, c_ses)

            if not vd_rows:
                continue
            vd_mean = {k: float(np.mean([r[k] for r in vd_rows])) for k in vd_rows[0]}
            mod_res["windows"][wname] = {
                "n_subjects": len(vd_rows),
                "variance_decomp": vd_mean,
                "loso": {
                    COND_NAMES[cid]: {
                        split: {m: float(np.mean([r[split][m] for r in loso_rows[cid]])) for m in loso_rows[cid][0][split]}
                        for split in loso_rows[cid][0]
                    }
                    for cid in (0, 1, 2)
                },
            }

            print(f"\n--- Window: {wname} [{t0:+.1f}, {t1:+.1f}]s (n={len(vd_rows)} subj) ---")
            print(
                f"  3-level shares (naive vs unbiased cross-ses): "
                f"Between-Cond C={vd_mean['naive_C_share']:.4f} (unb {vd_mean['unb_C_share']:+.4f}) | "
                f"Within-Cond Word B: Pron={vd_mean['naive_B_Pronounced']:.4f} (unb {vd_mean['unb_B_Pronounced']:+.4f}), "
                f"Inner={vd_mean['naive_B_Inner']:.4f} (unb {vd_mean['unb_B_Inner']:+.4f}), "
                f"Vis={vd_mean['naive_B_Visualized']:.4f} (unb {vd_mean['unb_B_Visualized']:+.4f})"
            )
            for cid in (0, 1, 2):
                rt = mod_res["windows"][wname]["loso"][COND_NAMES[cid]]["real_test"]
                nt = mod_res["windows"][wname]["loso"][COND_NAMES[cid]]["noise_test"]
                pt = mod_res["windows"][wname]["loso"][COND_NAMES[cid]]["perm_test"]
                print(
                    f"  LOSO {COND_NAMES[cid]:10s}: acc={rt['acc']:.3f} | "
                    f"DeltaCE={rt['delta_ce']:+.4f} nats | "
                    f"I_real={rt['I_real']:.4f} <= w^2/8={rt['width_bound']:.4f} <= L^2D/8={rt['diam_bound']:.3f} <= R^2D/2={rt['rad_bound']:.3f} | "
                    f"Noise(I={nt['I_real']:.4f}, dCE={nt['delta_ce']:+.4f}) | Perm(acc={pt['acc']:.3f}, dCE={pt['delta_ce']:+.4f})"
                )

            # Action-window extras: (a) Riemannian Cov-Log features, (b) Cross-Subject LOSO, (c) LM Fusion Audit
            if wname == "action" and len(subj_feats) >= 2:
                # LM Fusion Audit
                for cid in (0, 1, 2):
                    lm_rows = [
                        lm_fusion_audit(*subj_feats[sub], cond_id=cid, lm_prior_acc=0.70, pca_dim=pca_dim, seed=200 + cid)
                        for sub in subj_feats
                    ]
                    mod_res["lm_fusion_action"][COND_NAMES[cid]] = {
                        tag: {m: float(np.mean([r[tag][m] for r in lm_rows])) for m in lm_rows[0][tag]}
                        for tag in lm_rows[0]
                    }
                print("\n--- Context-Conditioned LM (70% prior) + Action-Window Fusion Audit ---")
                for cname, d in mod_res["lm_fusion_action"].items():
                    lm0 = d["lm_only"]
                    lr = d["lm_plus_real"]
                    ln = d["lm_plus_noise"]
                    print(
                        f"  {cname:10s}: LM-only acc={lm0['acc']:.3f} | "
                        f"LM+Real acc={lr['acc']:.3f}, dCE_vs_LM={lr['delta_ce_vs_lm']:+.4f}, "
                        f"I(Yhat;X|ctx)={lr['I_cond']:.4f} <= ceil={lr['width_ceil']:.4f} | "
                        f"LM+Noise acc={ln['acc']:.3f}, dCE_vs_LM={ln['delta_ce_vs_lm']:+.4f}, I_cond={ln['I_cond']:.4f}"
                    )

                # Cross-Subject LOSO (train on N-1 subjects, test on held-out subject)
                sub_list = sorted(subj_feats.keys())
                # Pool per subject (each session already z-scored inside eval)
                X_sub, y_sub, c_sub = {}, {}, {}
                for sub in sub_list:
                    f_ses, y_ses, c_ses = subj_feats[sub]
                    Z_s = []
                    for X in f_ses:
                        sd = X.std(axis=0, keepdims=True)
                        sd[sd < 1e-12] = 1.0
                        Z_s.append((X - X.mean(axis=0, keepdims=True)) / sd)
                    X_sub[sub] = np.concatenate(Z_s, axis=0)
                    y_sub[sub] = np.concatenate(y_ses, axis=0)
                    c_sub[sub] = np.concatenate(c_ses, axis=0)

                print(f"\n--- Cross-Subject LOSO (Action [0.5, 3.0]s, n={len(sub_list)} subjects) ---")
                for cid in (0, 1, 2):
                    cs_rows = []
                    for te_sub in sub_list:
                        tr_subs = [s for s in sub_list if s != te_sub]
                        H_tr = np.concatenate([X_sub[s][c_sub[s] == cid] for s in tr_subs], axis=0)
                        y_tr = np.concatenate([y_sub[s][c_sub[s] == cid] for s in tr_subs], axis=0)
                        H_te = X_sub[te_sub][c_sub[te_sub] == cid]
                        y_te = y_sub[te_sub][c_sub[te_sub] == cid]
                        Z_tr, Z_te = preprocess_fit_transform(H_tr, H_te, pca_dim=pca_dim)
                        W, b = fit_softmax(Z_tr, y_tr, 4, lam=10.0)
                        cs_rows.append(theorem1_audit(W, b, Z_te, y_te))
                    cs_mean = {m: float(np.mean([r[m] for r in cs_rows])) for m in cs_rows[0]}
                    mod_res["cross_subject_action"][COND_NAMES[cid]] = cs_mean
                    print(
                        f"  Cross-Subj {COND_NAMES[cid]:10s}: acc={cs_mean['acc']:.3f} | "
                        f"DeltaCE={cs_mean['delta_ce']:+.4f} nats | "
                        f"I_real={cs_mean['I_real']:.4f} <= w^2/8={cs_mean['width_bound']:.4f}"
                    )

                # Also run Riemannian Log-Covariance check on Action window for EEG
                if modality == "eeg":
                    print("\n--- Riemannian Log-Covariance (1-40 Hz) LOSO Audit (Action [0.5, 3.0]s) ---")
                    cov_vd_rows = []
                    cov_loso = {0: [], 1: [], 2: []}
                    for sub in sub_list:
                        sub_dir = args.data_dir / sub
                        ses_dirs = sorted(p for p in sub_dir.glob("ses-*") if (p / "eeg-epo.fif").exists())
                        f_ses, y_ses, c_ses = [], [], []
                        for sd in ses_dirs:
                            X, y, c, sfreq, times = load_session(sd, modality="eeg")
                            f_ses.append(extract_cov_log(X, sfreq, times, 0.5, 3.0, f_hi=40.0))
                            y_ses.append(y)
                            c_ses.append(c)
                        cov_vd_rows.append(variance_decomposition(f_ses, y_ses, c_ses))
                        for cid in (0, 1, 2):
                            cov_loso[cid].append(
                                eval_loso_condition(f_ses, y_ses, c_ses, cid, pca_dim=64, seed=300 + cid)
                            )
                    cvd = {k: float(np.mean([r[k] for r in cov_vd_rows])) for k in cov_vd_rows[0]}
                    mod_res["cov_log_action"] = {
                        "variance_decomp": cvd,
                        "loso": {
                            COND_NAMES[cid]: {
                                split: {m: float(np.mean([r[split][m] for r in cov_loso[cid]])) for m in cov_loso[cid][0][split]}
                                for split in cov_loso[cid][0]
                            }
                            for cid in (0, 1, 2)
                        },
                    }
                    print(
                        f"  Cov-Log 3-level: Between-Cond C={cvd['naive_C_share']:.4f} (unb {cvd['unb_C_share']:+.4f}) | "
                        f"Word B: Pron={cvd['naive_B_Pronounced']:.4f} (unb {cvd['unb_B_Pronounced']:+.4f}), "
                        f"Inner={cvd['naive_B_Inner']:.4f} (unb {cvd['unb_B_Inner']:+.4f}), "
                        f"Vis={cvd['naive_B_Visualized']:.4f} (unb {cvd['unb_B_Visualized']:+.4f})"
                    )
                    for cid in (0, 1, 2):
                        rt = mod_res["cov_log_action"]["loso"][COND_NAMES[cid]]["real_test"]
                        nt = mod_res["cov_log_action"]["loso"][COND_NAMES[cid]]["noise_test"]
                        print(
                            f"  Cov-Log LOSO {COND_NAMES[cid]:10s}: acc={rt['acc']:.3f} | "
                            f"DeltaCE={rt['delta_ce']:+.4f} nats | "
                            f"I_real={rt['I_real']:.4f} <= w^2/8={rt['width_bound']:.4f} | "
                            f"Noise(I={nt['I_real']:.4f}, dCE={nt['delta_ce']:+.4f})"
                        )

        summary["modalities"][modality] = mod_res

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2))
        print(f"\nSaved JSON summary to {args.json_out}")
    print("\nAll Theorem 1 inequality assertions passed.")


if __name__ == "__main__":
    main()
