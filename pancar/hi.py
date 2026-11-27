"""
hi.py - Neutral hydrogen (HI 21 cm) reduction.

    result = reduce_hi(on_spectrum, off_spectrum, site, tsys_k=150)

Steps
  1. Calibration: (on - off) / off  removes the receiver bandpass.
     Without an OFF spectrum the bandpass is estimated by a polynomial fit
     outside the line window (rougher, but works for a quick look).
  2. Optional scaling by Tsys -> antenna temperature T_A in K.
  3. Polynomial baseline removed outside the line window.
  4. Velocity axis: radio convention, corrected to the LSR with the pointing
     direction and time of the ON spectrum.
"""

from dataclasses import dataclass

import numpy as np

from . import dsp
from . import velocity as vel


@dataclass
class HIResult:
    v_lsr: np.ndarray          # km/s, per channel
    v_topo: np.ndarray
    signal: np.ndarray         # T_A (K) if tsys given, else fractional
    unit: str
    vlsr_corr: float           # km/s (0 if pointing unknown)
    lsr_ok: bool
    peak_v: float
    peak_value: float
    rms: float                 # noise outside the line window
    method: str


def reduce_hi(on, off=None, site=None, tsys_k=None, line_window_kms=(-150.0, 150.0),
              baseline_order=2, rebin_factor=1, rest_hz=vel.HI_FREQ_HZ):
    freqs = on.freqs
    p_on = on.power
    v_topo = vel.freq_to_velocity(freqs, rest_hz)

    vcorr, lsr_ok = 0.0, False
    p = on.pointing
    if site is not None and p is not None and p.ra_deg is not None:
        t = p.time_utc if on.start_utc is None else on.start_utc
        try:
            vcorr = vel.lsr_correction(p.ra_deg, p.dec_deg, t, site)
            lsr_ok = True
        except Exception:
            vcorr, lsr_ok = 0.0, False
    v_lsr = v_topo + vcorr

    # line window is given in LSR velocity
    lo, hi = line_window_kms
    excl = [(lo, hi)]

    if off is not None and off.power.shape == p_on.shape:
        sig = dsp.calibrate(p_on, off.power)
        method = "on/off"
    else:
        bp = dsp.fit_baseline(v_lsr, p_on, order=6, exclude=excl)
        sig = (p_on - bp) / np.where(bp > 0, bp, np.nan)
        method = "baseline only (no OFF)"

    sig = sig - dsp.fit_baseline(v_lsr, sig, order=baseline_order, exclude=excl)
    unit = "fraction of Tsys"
    if tsys_k:
        sig = sig * float(tsys_k)
        unit = "T_A [K]"

    if rebin_factor > 1:
        v_lsr = dsp.rebin(v_lsr, rebin_factor)
        v_topo = dsp.rebin(v_topo, rebin_factor)
        sig = dsp.rebin(sig, rebin_factor)

    # velocity axis decreases with frequency: return in increasing velocity
    order = np.argsort(v_lsr)
    v_lsr, v_topo, sig = v_lsr[order], v_topo[order], sig[order]

    n = sig.size
    k = int(n * 0.08)
    inner = np.zeros(n, bool)
    inner[k:n - k] = True
    sig = np.where(inner, sig, np.nan)      # band edges (filter roll-off) are not usable
    in_line = (v_lsr >= lo) & (v_lsr <= hi) & inner
    outside = (~in_line) & inner & np.isfinite(sig)
    rms = float(np.nanstd(sig[outside])) if outside.sum() > 3 else float("nan")
    if in_line.any() and np.isfinite(sig[in_line]).any():
        i = np.nanargmax(np.where(in_line, sig, -np.inf))
        peak_v, peak_val = float(v_lsr[i]), float(sig[i])
    else:
        peak_v, peak_val = float("nan"), float("nan")
    return HIResult(v_lsr, v_topo, sig, unit, vcorr, lsr_ok, peak_v, peak_val, rms, method)
