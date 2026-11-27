"""
rtltcp.py - Client for the rtl_tcp server (part of the rtl-sdr tools).

pancar does not link to librtlsdr. Instead, the separate program
`rtl_tcp` talks to the RTL-SDR dongle and streams raw IQ samples over a
TCP socket. This keeps pancar free of GPL code: the two programs only
exchange data over the network.

Protocol (rtl_tcp):
  * On connect the server sends a 12-byte header:
        b"RTL0" + uint32 tuner_type (big endian) + uint32 gain_count
  * Afterwards it streams unsigned 8-bit IQ pairs: I0 Q0 I1 Q1 ...
  * The client sends 5-byte commands: uint8 cmd + uint32 param (big endian)

Start the server with e.g.:  rtl_tcp -a 127.0.0.1 -p 1234
"""

import socket
import struct
import threading

import numpy as np

# rtl_tcp command codes
CMD_SET_FREQ = 0x01
CMD_SET_SAMPLE_RATE = 0x02
CMD_SET_GAIN_MODE = 0x03      # 0 = automatic, 1 = manual
CMD_SET_GAIN = 0x04           # tenths of a dB
CMD_SET_FREQ_CORRECTION = 0x05  # ppm
CMD_SET_AGC_MODE = 0x08
CMD_SET_DIRECT_SAMPLING = 0x09
CMD_SET_OFFSET_TUNING = 0x0A
CMD_SET_BIAS_TEE = 0x0E

TUNER_NAMES = {
    0: "unknown", 1: "E4000", 2: "FC0012", 3: "FC0013",
    4: "FC2580", 5: "R820T/R820T2", 6: "R828D",
}

# Lookup table: uint8 -> float32 in [-1, 1]
_LUT = ((np.arange(256, dtype=np.float32) - 127.5) / 127.5)


def bytes_to_iq(raw):
    """Convert interleaved uint8 IQ bytes to a complex64 array."""
    u8 = np.frombuffer(raw, dtype=np.uint8)
    if u8.size % 2:
        u8 = u8[:-1]
    f = _LUT[u8]
    return (f[0::2] + 1j * f[1::2]).astype(np.complex64)


class RtlTcpError(RuntimeError):
    pass


class RtlTcpSource:
    """IQ sample source connected to an rtl_tcp server."""

    name = "rtl_tcp"

    def __init__(self, host="127.0.0.1", port=1234, timeout=5.0):
        self.host = host
        self.port = int(port)
        self.timeout = timeout
        self.sock = None
        self.tuner = "unknown"
        self.gain_count = 0
        self._lock = threading.Lock()
        # remembered settings (rtl_tcp cannot report them back)
        self.center_freq = None
        self.sample_rate = None
        self.gain_db = None

    # ------------------------------------------------------------------ link
    def open(self):
        s = socket.create_connection((self.host, self.port), timeout=self.timeout)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 22)
        header = self._recv_exact(s, 12)
        if header[:4] != b"RTL0":
            s.close()
            raise RtlTcpError("not an rtl_tcp server (bad header %r)" % header[:4])
        tuner, self.gain_count = struct.unpack(">II", header[4:])
        self.tuner = TUNER_NAMES.get(tuner, "type %d" % tuner)
        self.sock = s
        return self

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    @property
    def is_open(self):
        return self.sock is not None

    # -------------------------------------------------------------- commands
    def _cmd(self, code, value):
        if self.sock is None:
            raise RtlTcpError("not connected")
        with self._lock:
            self.sock.sendall(struct.pack(">BI", code, int(value) & 0xFFFFFFFF))

    def set_center_freq(self, hz):
        self._cmd(CMD_SET_FREQ, round(hz))
        self.center_freq = float(hz)

    def set_sample_rate(self, hz):
        self._cmd(CMD_SET_SAMPLE_RATE, round(hz))
        self.sample_rate = float(hz)

    def set_gain(self, db):
        """db = None for automatic gain, otherwise manual gain in dB."""
        if db is None:
            self._cmd(CMD_SET_GAIN_MODE, 0)
        else:
            self._cmd(CMD_SET_GAIN_MODE, 1)
            self._cmd(CMD_SET_GAIN, round(db * 10))
        self.gain_db = db

    def set_ppm(self, ppm):
        self._cmd(CMD_SET_FREQ_CORRECTION, int(ppm))

    def set_bias_tee(self, on):
        """Power an LNA through the coax (RTL-SDR Blog V3/V4)."""
        self._cmd(CMD_SET_BIAS_TEE, 1 if on else 0)

    # ------------------------------------------------------------------ data
    def read(self, n_samples):
        """Read n_samples complex IQ samples (blocking)."""
        if self.sock is None:
            raise RtlTcpError("not connected")
        raw = self._recv_exact(self.sock, 2 * int(n_samples))
        return bytes_to_iq(raw)

    @staticmethod
    def _recv_exact(sock, n):
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n:
            k = sock.recv_into(view[got:], n - got)
            if k == 0:
                raise RtlTcpError("connection closed by rtl_tcp")
            got += k
        return bytes(buf)
