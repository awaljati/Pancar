"""
recorder.py - Save integrated spectra with time and pointing.

Each saved spectrum becomes
  * <session>/spec_0001.fits  - FITS image, WCS frequency axis, full header
  * <session>/spec_0001.csv   - optional plain-text copy (freq, power, ...)
and one row in <session>/log.csv, so a drift scan or a map can be rebuilt
from the log alone (time, pointing, exposure, total power).
"""

import csv
import datetime as dt
import os

import numpy as np

from . import __version__
from .velocity import HI_FREQ_HZ

LOG_FIELDS = [
    "index", "file", "time_utc", "exposure_s", "center_freq_hz", "sample_rate_hz",
    "nfft", "gain_db", "total_power", "target", "az_deg", "el_deg", "ra_deg",
    "dec_deg", "glon_deg", "glat_deg", "tracking", "pointing_source",
    "vlsr_corr_kms", "kind",
]


class Recorder:
    def __init__(self, base_dir="data", write_csv=True, telescope="", observer=""):
        self.base_dir = base_dir
        self.write_csv = write_csv
        self.telescope = telescope
        self.observer = observer
        self.session_dir = None
        self.index = 0

    def new_session(self, label=""):
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
        name = stamp + ("_" + "".join(c for c in label if c.isalnum() or c in "-_") if label else "")
        self.session_dir = os.path.join(self.base_dir, name)
        os.makedirs(self.session_dir, exist_ok=True)
        self.index = 0
        with open(self._log_path(), "w", newline="") as f:
            csv.writer(f).writerow(LOG_FIELDS)
        return self.session_dir

    def _log_path(self):
        return os.path.join(self.session_dir, "log.csv")

    def save(self, freqs, power, meta, pointing=None, extra_columns=None, kind="on"):
        """Save one spectrum.

        freqs, power : arrays (Hz, relative power)
        meta         : dict with time_utc (datetime, start of integration),
                       exposure_s, center_freq_hz, sample_rate_hz, nfft, gain_db,
                       optional vlsr_corr_kms, site (Site)
        pointing     : Pointing or None
        extra_columns: {name: array} added to the CSV (e.g. velocity, Ta)
        kind         : "on", "off", "cal" ... (stored in header and log)
        Returns the FITS path.
        """
        if self.session_dir is None:
            self.new_session()
        self.index += 1
        stem = "spec_%04d" % self.index
        fits_path = os.path.join(self.session_dir, stem + ".fits")
        p = pointing

        self._write_fits(fits_path, freqs, power, meta, p, kind)
        if self.write_csv:
            self._write_csv(os.path.join(self.session_dir, stem + ".csv"),
                            freqs, power, extra_columns)

        t = meta.get("time_utc")
        row = {
            "index": self.index,
            "file": stem + ".fits",
            "time_utc": t.isoformat() if t else "",
            "exposure_s": "%.3f" % meta.get("exposure_s", 0.0),
            "center_freq_hz": "%.1f" % meta.get("center_freq_hz", 0.0),
            "sample_rate_hz": "%.1f" % meta.get("sample_rate_hz", 0.0),
            "nfft": meta.get("nfft", ""),
            "gain_db": "" if meta.get("gain_db") is None else meta["gain_db"],
            "total_power": "%.6e" % float(np.nansum(power)),
            "vlsr_corr_kms": _fmt(meta.get("vlsr_corr_kms")),
            "kind": kind,
        }
        if p is not None:
            row.update({
                "target": p.target, "az_deg": _fmt(p.az_deg), "el_deg": _fmt(p.el_deg),
                "ra_deg": _fmt(p.ra_deg), "dec_deg": _fmt(p.dec_deg),
                "glon_deg": _fmt(p.glon_deg), "glat_deg": _fmt(p.glat_deg),
                "tracking": int(bool(p.tracking)), "pointing_source": p.source,
            })
        with open(self._log_path(), "a", newline="") as f:
            csv.DictWriter(f, LOG_FIELDS).writerow(row)
        return fits_path

    # ----------------------------------------------------------------- FITS
    def _write_fits(self, path, freqs, power, meta, p, kind):
        from astropy.io import fits

        freqs = np.asarray(freqs, float)
        hdu = fits.PrimaryHDU(np.asarray(power, dtype=np.float64))
        h = hdu.header
        n = freqs.size
        df = (freqs[-1] - freqs[0]) / (n - 1) if n > 1 else 0.0
        h["CTYPE1"] = ("FREQ", "topocentric RF frequency")
        h["CUNIT1"] = "Hz"
        h["CRPIX1"] = 1.0
        h["CRVAL1"] = float(freqs[0])
        h["CDELT1"] = float(df)
        h["SPECSYS"] = "TOPOCENT"
        h["RESTFRQ"] = (meta.get("rest_freq_hz", HI_FREQ_HZ), "Hz")
        h["BUNIT"] = meta.get("unit", "relative power")
        t = meta.get("time_utc")
        if t:
            h["DATE-OBS"] = (t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3], "UTC, start of integration")
        h["EXPOSURE"] = (float(meta.get("exposure_s", 0.0)), "s, integration time")
        h["OBSKIND"] = (kind, "on / off / cal")
        h["CENTFREQ"] = (float(meta.get("center_freq_hz", 0.0)), "Hz, tuner centre")
        h["SAMPRATE"] = (float(meta.get("sample_rate_hz", 0.0)), "Hz")
        h["NFFT"] = int(meta.get("nfft", n))
        h["NSPEC"] = (int(meta.get("n_spectra", 0)), "number of averaged spectra")
        g = meta.get("gain_db")
        h["GAIN"] = ("auto" if g is None else float(g), "dB")
        h["SOURCE"] = (meta.get("source", ""), "IQ source")
        if meta.get("vlsr_corr_kms") is not None:
            h["VLSRCORR"] = (float(meta["vlsr_corr_kms"]), "km/s, v_lsr = v_topo + VLSRCORR")
        site = meta.get("site")
        if site is not None:
            h["SITELAT"] = (site.lat_deg, "deg")
            h["SITELONG"] = (site.lon_deg, "deg")
            h["SITEELEV"] = (site.height_m, "m")
        if self.telescope:
            h["TELESCOP"] = self.telescope
        if self.observer:
            h["OBSERVER"] = self.observer
        if p is not None:
            h["OBJECT"] = p.target or ""
            for key, val, com in (("AZ", p.az_deg, "deg"), ("EL", p.el_deg, "deg"),
                                  ("RA", p.ra_deg, "deg ICRS"), ("DEC", p.dec_deg, "deg ICRS"),
                                  ("GLON", p.glon_deg, "deg"), ("GLAT", p.glat_deg, "deg")):
                if val is not None:
                    h[key] = (round(float(val), 5), com)
            h["TRACKING"] = bool(p.tracking)
            h["PNTSRC"] = (p.source, "pointing provider")
        h["SOFTWARE"] = "Pancar " + __version__
        hdu.writeto(path, overwrite=True)

    @staticmethod
    def _write_csv(path, freqs, power, extra):
        cols = {"freq_hz": np.asarray(freqs), "power": np.asarray(power)}
        for k, v in (extra or {}).items():
            cols[k] = np.asarray(v)
        names = list(cols)
        data = np.column_stack([cols[k] for k in names])
        np.savetxt(path, data, delimiter=",", header=",".join(names), comments="", fmt="%.10g")


def _fmt(v):
    return "" if v is None else "%.5f" % v
