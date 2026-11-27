"""
launcher.py - Start and stop rtl_tcp automatically.

With the input "RTL-SDR (USB)" Pancar runs rtl_tcp itself in the
background (no console window), connects to it, and stops it again when
acquisition stops. rtl_tcp stays a separate program, so Pancar still
contains no GPL code.

rtl_tcp is looked for in this order:
  1. the path saved in the settings (chosen once by the user)
  2. next to Pancar: rtl_tcp.exe, rtl_tcp/rtl_tcp.exe, rtl_tcp/x64/rtl_tcp.exe
  3. the system PATH
"""

import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import deque

from .rtltcp import RtlTcpError, RtlTcpSource

EXE = "rtl_tcp.exe" if os.name == "nt" else "rtl_tcp"


def base_dirs():
    dirs = []
    if getattr(sys, "frozen", False):
        dirs.append(os.path.dirname(os.path.abspath(sys.executable)))
    dirs.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
    dirs.append(os.getcwd())
    return dirs


def find_rtl_tcp(saved=None):
    if saved and os.path.isfile(saved):
        return saved
    for d in base_dirs():
        for rel in (EXE, os.path.join("rtl_tcp", EXE), os.path.join("rtl_tcp", "x64", EXE),
                    os.path.join("tools", EXE)):
            p = os.path.join(d, rel)
            if os.path.isfile(p):
                return p
    return shutil.which("rtl_tcp")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# Known rtl_tcp messages -> advice for the user
_HINTS = [
    ("No supported devices", "No RTL-SDR found. Check the USB cable, or install the "
                             "WinUSB driver with Zadig."),
    ("usb_claim_interface", "The RTL-SDR is busy. Close SDR#, SDR++ or any other "
                            "program using it, then press Start again."),
    ("Failed to open", "Cannot open the RTL-SDR. Close other SDR programs; if it was "
                       "never used on this PC, install the WinUSB driver with Zadig."),
    ("LIBUSB_ERROR_ACCESS", "No permission to use the USB device (driver/udev rules)."),
]


def explain(output):
    for key, hint in _HINTS:
        if key.lower() in output.lower():
            return hint
    return None


class RtlTcpProcess:
    """rtl_tcp running in the background on a free local port."""

    def __init__(self, exe, device_index=0):
        self.exe = exe
        self.device_index = int(device_index)
        self.port = None
        self.proc = None
        self.output = deque(maxlen=200)

    def start(self):
        self.port = free_port()
        cmd = [self.exe, "-a", "127.0.0.1", "-p", str(self.port), "-d", str(self.device_index)]
        kw = {}
        if os.name == "nt":
            kw["creationflags"] = 0x08000000            # CREATE_NO_WINDOW
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, cwd=os.path.dirname(self.exe) or None,
                                     **kw)
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for raw in iter(self.proc.stdout.readline, b""):
            self.output.append(raw.decode("utf-8", "replace").rstrip())

    @property
    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def text(self):
        return "\n".join(self.output)

    def stop(self):
        if self.proc is None:
            return
        try:
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        self.proc = None


class UsbSource(RtlTcpSource):
    """RTL-SDR on this computer: starts rtl_tcp, then connects to it."""

    name = "RTL-SDR (USB)"

    def __init__(self, exe, device_index=0, timeout_s=8.0):
        super().__init__("127.0.0.1", 0)
        self.server = RtlTcpProcess(exe, device_index)
        self.timeout_s = timeout_s

    def open(self):
        self.server.start()
        self.port = self.server.port
        t_end = time.monotonic() + self.timeout_s
        last = None
        while time.monotonic() < t_end:
            if not self.server.alive:
                time.sleep(0.2)                     # let the output pump catch up
                out = self.server.text()
                self.server.stop()
                raise RtlTcpError(explain(out) or ("rtl_tcp stopped: " + (out.splitlines()[-1]
                                                   if out else "no output")))
            try:
                return super().open()
            except (OSError, RtlTcpError) as e:
                last = e
                time.sleep(0.25)
        out = self.server.text()
        self.server.stop()
        raise RtlTcpError(explain(out) or "rtl_tcp did not start (%s)" % last)

    def close(self):
        super().close()
        self.server.stop()
