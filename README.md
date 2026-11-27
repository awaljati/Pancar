# Pancar

**RTL-SDR spectrometer for small radio telescopes.** Live
spectrum and waterfall, long integrations, on/off calibration and FITS/CSV
recording tagged with the antenna's pointing, at any frequency the RTL-SDR
can tune (about 24 MHz–1.7 GHz). A dedicated mode reduces the neutral
hydrogen (HI) 21 cm line to an LSR velocity profile.

*Pancar* is Indonesian for "to emit" (as in *pancaran*, radiation).

Pancar is a standalone desktop app, and it is also built to drop into
mount-control software: the whole UI is a single `customtkinter` frame, and
the pointing comes from a small provider interface. A ready-made adapter for the
BERT mount software is included.

![HI mode](docs/screenshot_hi.png)

## Features

- **Plug and play**: with the input *RTL-SDR (USB)* Pancar connects as soon as
  a dongle is plugged in, and reconnects by itself if it is unplugged or busy.
- **Spectrum and waterfall**: Welch-averaged FFT (256–8192 channels), live
  scrolling waterfall, choice of *Live* (smoothed, like SDR#), *Integrated*
  or *Both* traces, steady axes, ~10 frames/s, zoom and pan. Double-click the
  spectrum or waterfall to tune there.
- **Long integration**: running average with the expected radiometer noise
  (1/√(B·t)). It can auto-save every *N* seconds for drift scans and maps.
- **HI 21 cm mode**:
  - on/off calibration `(ON − OFF)/OFF × Tsys` → antenna temperature T_A.
    Without an OFF spectrum, a polynomial bandpass fit is used instead.
  - polynomial baseline fitted outside a line window, plus channel smoothing.
  - radio-convention velocity corrected to the **LSR**: Earth rotation and orbit
    via astropy, plus the solar peculiar motion (Schönrich et al. 2010).
- **Recording**: each spectrum is saved as a FITS file (frequency WCS, time,
  exposure, receiver settings, Az/El, RA/Dec, l/b, target, LSR correction) and
  optionally as CSV. Every session also gets a `log.csv` with one row per
  spectrum.
- **Pointing**: typed by hand (RA/Dec, Galactic l/b or Az/El, with the missing
  systems computed) or read live from a mount.
- **Simulation mode**: a realistic fake dongle with a bandpass, a DC spike and
  Galactic HI from a flat rotation curve, Doppler-shifted to the topocentric
  frame. It lets you try everything without hardware.
- **Offline**: works in the field and never downloads IERS tables.

## How it talks to the RTL-SDR

Pancar does **not** link to `librtlsdr`. It uses the standard `rtl_tcp` program
(part of the rtl-sdr tools) and reads the IQ stream over a local TCP socket.
This keeps Pancar free of GPL code, so it can be distributed under any licence.

With the input **RTL-SDR (USB)** Pancar starts and stops `rtl_tcp` by itself,
hidden in the background, so you only press **Start**. `rtl_tcp` is found:

1. at the path you selected once (Pancar asks if it cannot find it),
2. next to Pancar as `rtl_tcp.exe`, `rtl_tcp/rtl_tcp.exe` or `rtl_tcp/x64/rtl_tcp.exe`,
3. on the system PATH.

On Windows, `rtl_tcp` (RTL-SDR Blog build, supports the V4) is **already
included** in the `rtl_tcp/` folder, so there is nothing to install. The
dongle needs the WinUSB driver (Zadig); if it already works in SDR#, it is
fine. On Linux/macOS install the rtl-sdr package (it provides `rtl_tcp`).
Close other SDR programs first, because only one program can use the dongle.

Other inputs:
- **rtl_tcp (network)**: connect to an `rtl_tcp` already running, e.g. on a
  Raspberry Pi at the dish: `rtl_tcp -a 0.0.0.0 -p 1234`.
- **Simulation**: no hardware needed. `python -m pancar.simulator -p 1234` also
  runs a fake `rtl_tcp` server.

## Install and run

Python 3.10+.

```bash
python -m venv venv
venv\Scripts\activate                # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python main.py                       # or: python -m pancar
```

## Observing HI

1. Choose **rtl_tcp**, press **Start**, then press **HI 1420.406** and **Apply**.
   Use the bias-tee if your LNA is powered through the coax.
2. Enter the site's latitude, longitude and height under **Pointing**.
3. **OFF**: point at a region with little HI, e.g. high Galactic latitude
   (b > 60°), and set that pointing. Integrate for 1–5 min, then press
   **Use as OFF**.
4. **ON**: point at the Galactic plane, e.g. l = 30°, b = 0°. Set the pointing
   and integrate. The HI plot shows T_A against v_LSR.
5. Press **Save spectrum**, or switch on **Auto-save** for drift scans.

The OFF and ON spectra must use the same frequency, sample rate and FFT size.
Changing any of these clears the OFF reference.

## Data format

```
data/20261125_143944_label/
  log.csv          index, file, time, exposure, total power, Az/El, RA/Dec, l/b, target, ...
  spec_0001.fits   power per channel; CRVAL1/CDELT1 give the frequency axis
  spec_0001.csv    freq_hz, power[, v_lsr_kms, hi_signal]
```

Read a spectrum with astropy:

```python
from astropy.io import fits
import numpy as np
h = fits.open("spec_0001.fits")[0]
f = h.header["CRVAL1"] + h.header["CDELT1"] * np.arange(h.data.size)
```

## Integrating with BERT

```python
from pancar.app import SpectrometerView
from pancar.bert_adapter import bert_pointing

provider = bert_pointing(self.mount, self.tracker, self.site)
view = SpectrometerView(tab, pointing=provider)   # tab = any CTk frame
view.pack(fill="both", expand=True)
```

Set the pointing mode to **External (mount)**. Every spectrum is then tagged
with the live mount position and the tracked target.

## Use from your own code

```python
from pancar.rtltcp import RtlTcpSource
from pancar.spectrometer import Spectrometer

eng = Spectrometer(RtlTcpSource("127.0.0.1", 1234))
eng.configure(center_freq_hz=1420.405e6, sample_rate_hz=2.4e6, gain_db=40.2, nfft=2048)
eng.start(); ...; spec = eng.snapshot(); eng.stop()
```

## Project layout

```
pancar/
  rtltcp.py        rtl_tcp network client
  simulator.py     simulated dongle + fake rtl_tcp server (tests)
  dsp.py           Welch PSD, integrator, calibration, baseline
  velocity.py      frequency <-> velocity, LSR correction
  hi.py            HI 21 cm reduction
  spectrometer.py  acquisition thread
  pointing.py      pointing providers, coordinate completion
  recorder.py      FITS / CSV / log writer
  bert_adapter.py  BERT mount -> pointing provider
  app.py           GUI (SpectrometerView + App)
tests/             pytest suite (run: python -m pytest)
```

## Licence

See `THIRD_PARTY_NOTICES.txt` for the components used. All of them are
permissive (MIT, BSD, PSF, matplotlib licence).
