"""
spectrometer.py - Acquisition engine (no GUI).

A background thread reads IQ blocks from a source (RtlTcpSource or
SimulatedSource), computes a Welch spectrum per block, feeds the waterfall
buffer and accumulates the long integration.

    eng = Spectrometer(source)
    eng.start()
    ...
    spec = eng.snapshot()      # current integrated spectrum
    eng.reset_integration()
    eng.stop()

The GUI and any other program (e.g. BERT) use only this class.
"""

import collections
import datetime as dt
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from . import dsp
from .velocity import HI_FREQ_HZ


@dataclass
class Settings:
    center_freq_hz: float = HI_FREQ_HZ
    sample_rate_hz: float = 2.4e6
    gain_db: float = 38.6           # None = automatic
    nfft: int = 1024
    window: str = "hann"
    ppm: int = 0
    bias_tee: bool = False
    block_s: float = 0.1            # length of one waterfall line
    remove_dc: bool = True


@dataclass
class Spectrum:
    freqs: np.ndarray
    power: np.ndarray
    start_utc: dt.datetime
    seconds: float
    n_spectra: int
    settings: Settings
    source: str = ""
    pointing: object = None

    @property
    def channel_bw(self):
        return self.settings.sample_rate_hz / self.settings.nfft


class Spectrometer:
    def __init__(self, source, pointing=None, waterfall_len=300):
        self.source = source
        self.pointing = pointing
        self.settings = Settings()
        self.integ = dsp.Integrator()
        self.waterfall = collections.deque(maxlen=waterfall_len)
        self.latest = None              # last single-block spectrum
        self.smooth = None              # live spectrum, exponential average (like SDR#)
        self.smooth_tau_s = 0.5         # time constant of the live average
        self.errors = collections.deque(maxlen=20)
        self.blocks = 0
        self.dropped = 0
        self.on_block = None            # optional callback(psd, t_utc)
        self._lock = threading.RLock()
        self._thread = None
        self._run = threading.Event()
        self._dirty = True
        self._integ_start = None

    # ------------------------------------------------------------- control
    def configure(self, **kw):
        """Change settings, e.g. configure(center_freq_hz=1420.4e6, nfft=2048).
        Changing anything resets the integration and the waterfall."""
        with self._lock:
            for k, v in kw.items():
                if not hasattr(self.settings, k):
                    raise AttributeError("unknown setting %r" % k)
                setattr(self.settings, k, v)
            self._dirty = True

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        if not self.source.is_open:
            self.source.open()
        self._dirty = True
        self._run.set()
        self._thread = threading.Thread(target=self._loop, name="spectrometer", daemon=True)
        self._thread.start()

    def stop(self):
        self._run.clear()
        if self._thread:
            self._thread.join(timeout=3)
        self._thread = None
        try:
            self.source.close()
        except Exception:
            pass

    @property
    def running(self):
        return bool(self._thread and self._thread.is_alive())

    def reset_integration(self):
        with self._lock:
            self.integ.reset()
            self._integ_start = None

    def freqs(self):
        s = self.settings
        return dsp.freq_axis(s.center_freq_hz, s.sample_rate_hz, s.nfft)

    def snapshot(self):
        """Current integrated spectrum, or None if nothing integrated yet."""
        with self._lock:
            mean = self.integ.mean
            if mean is None:
                return None
            s = Settings(**vars(self.settings))
            spec = Spectrum(freqs=dsp.freq_axis(s.center_freq_hz, s.sample_rate_hz, s.nfft),
                            power=mean.copy(), start_utc=self._integ_start,
                            seconds=self.integ.seconds, n_spectra=self.integ.n,
                            settings=s, source=getattr(self.source, "name", ""))
        if self.pointing is not None:
            try:
                spec.pointing = self.pointing.get()
            except Exception:
                spec.pointing = None
        return spec

    def waterfall_array(self):
        with self._lock:
            if not self.waterfall:
                return None
            return np.array(self.waterfall)

    # ---------------------------------------------------------------- loop
    def _apply(self):
        s = self.settings
        src = self.source
        src.set_sample_rate(s.sample_rate_hz)
        src.set_center_freq(s.center_freq_hz)
        src.set_gain(s.gain_db)
        src.set_ppm(s.ppm)
        try:
            src.set_bias_tee(s.bias_tee)
        except Exception:
            pass
        self.integ.reset()
        self.waterfall.clear()
        self.smooth = None
        self._integ_start = None

    def _loop(self):
        flush = 0
        while self._run.is_set():
            try:
                with self._lock:
                    if self._dirty:
                        self._apply()
                        self._dirty = False
                        flush = 2       # discard samples taken before retuning
                    s = Settings(**vars(self.settings))
                n = max(s.nfft, int(round(s.sample_rate_hz * s.block_s / s.nfft)) * s.nfft)
                t0 = dt.datetime.now(dt.timezone.utc)
                iq = self.source.read(n)
                if flush:
                    flush -= 1
                    continue
                psd, _ = dsp.welch_psd(iq, s.nfft, s.window)
                if s.remove_dc:
                    psd = dsp.remove_dc(psd)
                with self._lock:
                    if self._dirty:
                        continue
                    if self._integ_start is None:
                        self._integ_start = t0
                    self.integ.add(psd, n / s.sample_rate_hz)
                    self.waterfall.append(dsp.to_db(psd).astype(np.float32))
                    self.latest = psd
                    a = min(1.0, (n / s.sample_rate_hz) / max(self.smooth_tau_s, 1e-3))
                    if self.smooth is None or self.smooth.shape != psd.shape:
                        self.smooth = psd.copy()
                    else:
                        self.smooth = (1 - a) * self.smooth + a * psd
                    self.blocks += 1
                if self.on_block:
                    self.on_block(psd, t0)
            except Exception as e:      # keep the thread alive, report the error
                self.errors.append("%s: %s" % (type(e).__name__, e))
                if not getattr(self.source, "is_open", True):
                    self._run.clear()
                time.sleep(0.5)
                if "closed" in str(e) or isinstance(e, OSError):
                    self._run.clear()
