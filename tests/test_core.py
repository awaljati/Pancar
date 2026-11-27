import datetime as dt
import os
import time

import numpy as np
import pytest

from pancar import dsp, hi, velocity as vel
from pancar.pointing import ManualPointing, Pointing, Site, complete, parse_angle
from pancar.recorder import Recorder
from pancar.rtltcp import RtlTcpSource, bytes_to_iq
from pancar.simulator import FakeRtlTcpServer, SimulatedSource
from pancar.spectrometer import Spectrometer, Spectrum, Settings

SITE = Site()


def test_tone_lands_in_right_channel():
    fs, nfft = 2.4e6, 1024
    f_tone = 300e3
    t = np.arange(nfft * 64) / fs
    iq = np.exp(2j * np.pi * f_tone * t).astype(np.complex64)
    p, nfr = dsp.welch_psd(iq, nfft)
    f = dsp.freq_axis(0.0, fs, nfft)
    assert nfr == 127
    assert abs(f[np.argmax(p)] - f_tone) <= fs / nfft


def test_welch_noise_is_flat_and_unbiased():
    rng = np.random.default_rng(1)
    iq = (rng.standard_normal(1 << 20) + 1j * rng.standard_normal(1 << 20)) / np.sqrt(2)
    p, _ = dsp.welch_psd(iq, 512)
    assert abs(np.mean(p) - 1.0) < 0.02          # Parseval with normalised window
    assert np.std(p) / np.mean(p) < 0.05


def test_remove_dc():
    p = np.ones(64)
    p[32] = 100
    q = dsp.remove_dc(p)
    assert q[32] == pytest.approx(1.0)


def test_integrator_noise_drops_with_time():
    rng = np.random.default_rng(2)
    one = dsp.Integrator()
    many = dsp.Integrator()
    for i in range(200):
        x = rng.standard_normal(4096) + 1j * rng.standard_normal(4096)
        p, _ = dsp.welch_psd(x, 256, overlap=0)
        if i == 0:
            one.add(p, 1)
        many.add(p, 1)
    r1 = np.std(one.mean) / np.mean(one.mean)
    r2 = np.std(many.mean) / np.mean(many.mean)
    assert r2 < r1 / 8                       # ~ sqrt(200) = 14


def test_velocity_round_trip_and_sign():
    v = vel.freq_to_velocity(vel.HI_FREQ_HZ - 1e6)
    assert v == pytest.approx(211.06, abs=0.05)    # lower freq = receding
    assert vel.velocity_to_freq(v) == pytest.approx(vel.HI_FREQ_HZ - 1e6)


def test_lsr_correction_magnitude():
    t = dt.datetime(2026, 11, 25, 12, tzinfo=dt.timezone.utc)
    # Cygnus region (near solar apex): Earth+Sun motion gives a sizeable correction
    c = vel.lsr_correction(300.0, 40.0, t, SITE)
    assert -45 < c < 45
    # Sun's peculiar motion alone towards apex (l~56, b~23) is ~ +17 km/s
    assert vel.solar_motion_projection(56.2, 22.8) == pytest.approx(17.0, abs=1.0)


def test_parse_angle():
    assert parse_angle("05h34m31.9s") == pytest.approx(83.633, abs=1e-3)
    assert parse_angle("-05 30 00") == pytest.approx(-5.5)
    assert parse_angle("12.25") == pytest.approx(12.25)
    assert parse_angle("12:00:00", hours=True) == pytest.approx(180.0)


def test_pointing_complete_galactic_center():
    p = complete(Pointing(glon_deg=0.0, glat_deg=0.0), SITE)
    assert p.ra_deg == pytest.approx(266.405, abs=0.01)
    assert p.dec_deg == pytest.approx(-28.936, abs=0.01)
    assert p.az_deg is not None


def test_bytes_to_iq():
    iq = bytes_to_iq(bytes([255, 0, 128, 127]))
    assert iq[0] == pytest.approx(1 - 1j)
    assert abs(iq[1]) < 0.01


def test_rtl_tcp_client_against_fake_server():
    srv = FakeRtlTcpServer().start()
    try:
        src = RtlTcpSource(srv.host, srv.port).open()
        assert src.tuner == "R820T/R820T2"
        src.set_sample_rate(2.048e6)
        src.set_center_freq(1420.0e6)
        src.set_gain(40.2)
        x = src.read(50000)
        assert x.dtype == np.complex64 and x.size == 50000
        time.sleep(0.1)
        src.close()
        codes = [c for c, _ in srv.commands]
        assert (0x01, 1420000000) in srv.commands
        assert (0x04, 402) in srv.commands and 0x03 in codes
    finally:
        srv.stop()


def _integrate(eng, seconds):
    t0 = time.time()
    while time.time() - t0 < seconds:
        time.sleep(0.05)
    return eng.snapshot()


def test_simulated_hi_detected_on_plane_not_off_plane():
    """End to end: engine + simulator + HI reduction finds the Galactic line."""
    ptg = ManualPointing(SITE)
    src = SimulatedSource(pointing=ptg, site=SITE, seed=3, realtime=False)
    eng = Spectrometer(src, pointing=ptg)
    eng.configure(nfft=512, block_s=0.05)
    eng.start()
    try:
        ptg.set_galactic(180.0, 70.0, "OFF")
        time.sleep(0.3)
        eng.reset_integration()
        off = _integrate(eng, 2.0)
        ptg.set_galactic(30.0, 0.0, "l=30")
        time.sleep(0.3)
        eng.reset_integration()
        on = _integrate(eng, 2.0)
    finally:
        eng.stop()
    r = hi.reduce_hi(on, off, SITE, tsys_k=150)
    assert r.lsr_ok and r.method == "on/off"
    # flat rotation curve at l=30 gives emission from 0 to ~ +100 km/s
    assert -10 < r.peak_v < 120
    assert r.peak_value > 8 * r.rms
    # off-plane reduced against itself: no line
    r0 = hi.reduce_hi(off, off, SITE, tsys_k=150)
    assert abs(np.nanmax(r0.signal)) < 1e-9


def test_recorder_writes_fits_csv_and_log(tmp_path):
    from astropy.io import fits

    rec = Recorder(base_dir=str(tmp_path), telescope="test dish")
    rec.new_session("drift")
    f = dsp.freq_axis(1420.4e6, 2.4e6, 256)
    p = np.linspace(1, 2, 256)
    ptg = complete(Pointing(az_deg=180.0, el_deg=60.0, target="Sun", tracking=True), SITE)
    meta = dict(time_utc=dt.datetime.now(dt.timezone.utc), exposure_s=10.0,
                center_freq_hz=1420.4e6, sample_rate_hz=2.4e6, nfft=256, gain_db=30.0,
                site=SITE, vlsr_corr_kms=-12.3)
    path = rec.save(f, p, meta, ptg, {"v_lsr": np.zeros(256)})
    with fits.open(path) as h:
        hd = h[0].header
        assert hd["CTYPE1"] == "FREQ" and hd["OBJECT"] == "Sun"
        assert hd["EL"] == pytest.approx(60.0)
        assert hd["CRVAL1"] + 255 * hd["CDELT1"] == pytest.approx(f[-1])
        assert np.allclose(h[0].data, p)
    assert os.path.exists(path.replace(".fits", ".csv"))
    log = open(os.path.join(rec.session_dir, "log.csv")).read().splitlines()
    assert len(log) == 2 and "Sun" in log[1]


def test_bert_adapter_with_fake_mount():
    from pancar.bert_adapter import bert_pointing

    class FakeMount:
        connected = True

        def sky_position(self):
            return (-90.0, 45.0)

    class FakeTracker:
        enabled = True
        active = ("Cas A", None)
        on_target = True

    prov = bert_pointing(FakeMount(), FakeTracker(), {"lat": -6.89, "lon": 107.61, "h": 770})
    p = prov.get()
    assert p.az_deg == pytest.approx(270.0) and p.el_deg == 45.0
    assert p.target == "Cas A" and p.tracking and p.ra_deg is not None
    FakeMount.connected = False
    assert prov.get() is None


def _script(tmp_path, body):
    import stat
    import sys as _sys
    p = tmp_path / "rtl_tcp"
    p.write_text("#!/bin/sh\n" + body.replace("PY", _sys.executable) + "\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def test_usb_source_starts_and_stops_rtl_tcp(tmp_path):
    from pancar.launcher import UsbSource
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exe = _script(tmp_path, 'cd "%s" && exec PY -m pancar.simulator "$@"' % root)
    src = UsbSource(exe).open()
    try:
        assert src.server.alive and src.tuner == "R820T/R820T2"
        src.set_center_freq(98.0e6)
        assert src.read(20000).size == 20000
    finally:
        src.close()
    assert src.server.proc is None


def test_usb_source_explains_busy_device(tmp_path):
    from pancar.launcher import UsbSource
    from pancar.rtltcp import RtlTcpError
    exe = _script(tmp_path, 'echo "Found 1 device(s):"; echo "usb_claim_interface error -6"; exit 1')
    with pytest.raises(RtlTcpError, match="busy"):
        UsbSource(exe, timeout_s=3).open()


def test_live_smoothing_tracks_level():
    src = SimulatedSource(seed=5, realtime=False)
    eng = Spectrometer(src)
    eng.configure(nfft=256, block_s=0.05)
    eng.start()
    try:
        time.sleep(1.0)
        sm, integ = eng.smooth, eng.snapshot().power
    finally:
        eng.stop()
    assert sm is not None and sm.shape == integ.shape
    assert abs(np.median(sm) / np.median(integ) - 1) < 0.1
