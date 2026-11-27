"""
simulator.py - Fake RTL-SDR for testing without hardware.

SimulatedSource produces complex IQ samples that look like what an RTL-SDR
behind a small dish sees around 1420 MHz:
  * receiver noise shaped by the dongle's bandpass (ripple + roll-off)
  * a DC spike at the centre frequency
  * Galactic HI emission whose strength and velocity structure depend on
    where the (simulated) antenna points: strong near the Galactic plane,
    several components from a flat rotation curve, Doppler-shifted to the
    topocentric frame with the real LSR correction.

FakeRtlTcpServer serves the same samples over the rtl_tcp protocol, so the
real network client can be tested end to end.
"""

import socket
import struct
import threading
import time

import numpy as np

from . import velocity as vel

BLOCK = 1 << 16


class SimulatedSource:
    name = "simulation"

    def __init__(self, pointing=None, site=None, seed=None, realtime=True):
        self.pointing = pointing          # provider with .get()
        self.site = site
        self.realtime = realtime
        self.rng = np.random.default_rng(seed)
        self.center_freq = vel.HI_FREQ_HZ
        self.sample_rate = 2.4e6
        self.gain_db = 30.0
        self.tuner = "simulated R820T"
        self.line_scale = 0.08            # HI peak / system noise near the plane
        self._t_next = None
        self._line_cache = (None, None)
        self.is_open = False

    # same interface as RtlTcpSource
    def open(self):
        self.is_open = True
        self._t_next = time.monotonic()
        return self

    def close(self):
        self.is_open = False

    def set_center_freq(self, hz):
        self.center_freq = float(hz)

    def set_sample_rate(self, hz):
        self.sample_rate = float(hz)

    def set_gain(self, db):
        self.gain_db = db

    def set_ppm(self, ppm):
        pass

    def set_bias_tee(self, on):
        pass

    # ---------------------------------------------------------------- model
    def _hi_profile(self, freqs):
        """HI brightness (relative to Tsys) at the given RF frequencies."""
        p = self.pointing.get() if self.pointing is not None else None
        if p is None or p.glon_deg is None:
            return np.zeros_like(freqs)
        key = (round(p.glon_deg, 1), round(p.glat_deg, 1), round(self.center_freq),
               round(self.sample_rate), freqs.size, int(time.time() // 60))
        if self._line_cache[0] == key:
            return self._line_cache[1]
        l, b = p.glon_deg, p.glat_deg
        plane = np.exp(-(b / 6.0) ** 2) + 0.15 * np.exp(-abs(b) / 25.0)
        # components along the line of sight (distance kpc, weight)
        comps = [(0.3, 0.6), (1.5, 0.8), (3.5, 0.7), (6.0, 0.6), (9.0, 0.5), (13.0, 0.35)]
        v_corr = 0.0
        if self.site is not None and p.ra_deg is not None:
            try:
                v_corr = vel.lsr_correction(p.ra_deg, p.dec_deg, p.time_utc, self.site)
            except Exception:
                v_corr = 0.0
        v_topo_axis = vel.freq_to_velocity(freqs)      # topocentric velocity of each bin
        v_lsr_axis = v_topo_axis + v_corr
        prof = np.zeros_like(freqs)
        for d, w in comps:
            v0 = vel.rotation_curve_velocity(l, d)
            sigma = 6.0 + 2.0 * d / 13.0
            prof += w * np.exp(-0.5 * ((v_lsr_axis - v0) / sigma) ** 2)
        prof *= self.line_scale * plane / 1.5
        self._line_cache = (key, prof)
        return prof

    def _shape(self, n):
        f = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / self.sample_rate))
        x = f / (self.sample_rate / 2.0)
        bandpass = (1.0 / (1.0 + (x / 0.86) ** 16)) * (1.0 + 0.04 * np.cos(9.0 * x) - 0.06 * x ** 2)
        g = 10 ** ((self.gain_db if self.gain_db is not None else 30.0) / 20.0) / 30.0
        line = self._hi_profile(f + self.center_freq)
        return f, g * g * bandpass * (1.0 + line)

    def read(self, n_samples):
        n_samples = int(n_samples)
        out = np.empty(n_samples, dtype=np.complex64)
        pos = 0
        while pos < n_samples:
            n = BLOCK
            _, shape = self._shape(n)
            noise = (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n)) / np.sqrt(2)
            spec = np.fft.fft(noise) * np.sqrt(np.fft.ifftshift(shape))
            x = np.fft.ifft(spec) * 0.12
            x += 0.004 + 0.003j               # DC offset -> spike at centre
            k = min(n, n_samples - pos)
            out[pos:pos + k] = x[:k]
            pos += k
        if self.realtime and self._t_next is not None:
            self._t_next += n_samples / self.sample_rate
            delay = self._t_next - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -1.0:
                self._t_next = time.monotonic()
        return out


class FakeRtlTcpServer:
    """Minimal rtl_tcp-compatible server backed by SimulatedSource."""

    def __init__(self, source=None, host="127.0.0.1", port=0):
        self.source = source or SimulatedSource(realtime=False)
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind((host, port))
        self.srv.listen(1)
        self.host, self.port = self.srv.getsockname()
        self.commands = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self):
        self.source.open()
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        try:
            self.srv.close()
        except OSError:
            pass

    def _serve(self):
        try:
            conn, _ = self.srv.accept()
        except OSError:
            return
        conn.sendall(b"RTL0" + struct.pack(">II", 5, 29))
        conn.settimeout(0.01)
        pending = b""
        try:
            while not self._stop.is_set():
                try:
                    pending += conn.recv(64)
                except socket.timeout:
                    pass
                while len(pending) >= 5:
                    code, val = struct.unpack(">BI", pending[:5])
                    pending = pending[5:]
                    self.commands.append((code, val))
                    if code == 0x01:
                        self.source.set_center_freq(val)
                    elif code == 0x02:
                        self.source.set_sample_rate(val)
                    elif code == 0x04:
                        self.source.set_gain(val / 10.0)
                iq = self.source.read(65536)
                i = np.clip(np.round(iq.real * 127.5 + 127.5), 0, 255).astype(np.uint8)
                q = np.clip(np.round(iq.imag * 127.5 + 127.5), 0, 255).astype(np.uint8)
                buf = np.empty(2 * i.size, dtype=np.uint8)
                buf[0::2], buf[1::2] = i, q
                conn.sendall(buf.tobytes())
        except OSError:
            pass
        finally:
            conn.close()


def main():
    """Fake rtl_tcp for trying Pancar without hardware:
        python -m pancar.simulator -p 1234
    It accepts the same -a/-p/-d options as the real rtl_tcp."""
    import argparse

    ap = argparse.ArgumentParser(description="Simulated rtl_tcp server")
    ap.add_argument("-a", default="127.0.0.1")
    ap.add_argument("-p", type=int, default=1234)
    ap.add_argument("-d", default="0")
    args = ap.parse_args()
    print("Found 1 device(s): simulated RTL-SDR", flush=True)
    while True:
        srv = FakeRtlTcpServer(SimulatedSource(realtime=True), args.a, args.p).start()
        print("listening...", flush=True)
        srv._thread.join()
        srv.stop()


if __name__ == "__main__":
    main()
