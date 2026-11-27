"""
dsp.py - Spectrometer signal processing (numpy only).

  welch_psd      averaged power spectrum of a block of IQ samples
  freq_axis      RF frequency of each channel
  remove_dc      patch the DC spike at the centre channel
  Integrator     running average of many spectra (long integrations)
  calibrate      on/off-source calibration -> antenna temperature
  fit_baseline   polynomial baseline, ignoring the line window
  rebin          average neighbouring channels
"""

import numpy as np

_WINDOWS = {}


def window(nfft, kind="hann"):
    key = (nfft, kind)
    if key not in _WINDOWS:
        if kind == "hann":
            w = np.hanning(nfft)
        elif kind == "blackman":
            w = np.blackman(nfft)
        elif kind == "rect":
            w = np.ones(nfft)
        else:
            raise ValueError("unknown window %r" % kind)
        _WINDOWS[key] = (w / np.sqrt(np.mean(w ** 2))).astype(np.float32)
    return _WINDOWS[key]


def welch_psd(iq, nfft=1024, win="hann", overlap=0.5):
    """Welch-averaged power spectrum, fftshifted (lowest frequency first).
    Returns (psd, n_frames). Units: relative power per channel."""
    iq = np.asarray(iq)
    nfft = int(nfft)
    step = max(1, int(nfft * (1.0 - overlap)))
    if iq.size < nfft:
        raise ValueError("need at least nfft samples")
    n_frames = 1 + (iq.size - nfft) // step
    idx = np.arange(nfft)[None, :] + step * np.arange(n_frames)[:, None]
    frames = iq[idx] * window(nfft, win)[None, :]
    spec = np.fft.fft(frames, axis=1)
    p = np.mean(spec.real ** 2 + spec.imag ** 2, axis=0) / nfft
    return np.fft.fftshift(p).astype(np.float64), n_frames


def freq_axis(center_hz, sample_rate, nfft):
    return center_hz + np.fft.fftshift(np.fft.fftfreq(int(nfft), 1.0 / sample_rate))


def remove_dc(p, width=1):
    """Replace the channels around the centre (DC spike) by interpolation."""
    p = np.array(p, dtype=float, copy=True)
    c = p.size // 2
    lo, hi = c - width, c + width
    if lo - 1 < 0 or hi + 1 >= p.size:
        return p
    p[lo:hi + 1] = np.linspace(p[lo - 1], p[hi + 1], hi - lo + 3)[1:-1]
    return p


def to_db(p, floor=1e-20):
    return 10.0 * np.log10(np.maximum(p, floor))


class Integrator:
    """Average of many spectra, with the effective integration time."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = None
        self.n = 0
        self.seconds = 0.0

    def add(self, psd, seconds):
        if self.sum is None or self.sum.shape != psd.shape:
            self.sum = np.zeros_like(psd, dtype=np.float64)
            self.n, self.seconds = 0, 0.0
        self.sum += psd
        self.n += 1
        self.seconds += seconds

    @property
    def mean(self):
        return None if self.n == 0 else self.sum / self.n

    def radiometer_noise(self, channel_bw_hz):
        """Expected fractional noise per channel: 1/sqrt(B*t)."""
        if self.seconds <= 0:
            return float("inf")
        return 1.0 / np.sqrt(channel_bw_hz * self.seconds)


def calibrate(on, off, tsys_k=None):
    """(on - off) / off. Multiplied by Tsys (K) if given -> antenna temperature.
    Removes the receiver bandpass, which is the same in both spectra."""
    on = np.asarray(on, float)
    off = np.asarray(off, float)
    ratio = (on - off) / np.where(off > 0, off, np.nan)
    return ratio * tsys_k if tsys_k else ratio


def fit_baseline(x, y, order=2, exclude=None, edge_frac=0.08):
    """Fit a polynomial baseline to y(x) ignoring the band edges and any
    (xmin, xmax) windows in `exclude` (e.g. the HI line). Returns the baseline."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(y)
    n = x.size
    k = int(n * edge_frac)
    if k:
        m[:k] = False
        m[n - k:] = False
    for lo, hi in (exclude or []):
        m &= ~((x >= min(lo, hi)) & (x <= max(lo, hi)))
    if m.sum() <= order + 1:
        return np.zeros_like(y)
    xs = (x - x.mean()) / (np.ptp(x) or 1.0)
    coef = np.polyfit(xs[m], y[m], order)
    return np.polyval(coef, xs)


def rebin(y, factor):
    """Average groups of `factor` channels (drops the remainder)."""
    factor = int(factor)
    if factor <= 1:
        return np.asarray(y)
    y = np.asarray(y)
    n = (y.size // factor) * factor
    return y[:n].reshape(-1, factor).mean(axis=1)
