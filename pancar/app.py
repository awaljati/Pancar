"""
app.py - pancar GUI (customtkinter + matplotlib).

SpectrometerView is a CTkFrame that holds the whole spectrometer UI, so it
can be used on its own (App, below) or embedded in another customtkinter
program such as BERT:

    from pancar.app import SpectrometerView
    from pancar.pointing import CallbackPointing
    view = SpectrometerView(tab_frame, pointing=CallbackPointing(get_bert_pointing))
    view.pack(fill="both", expand=True)
"""

import datetime as dt
import json
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog

import customtkinter as ctk
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
import numpy as np  # noqa: E402

from . import __version__, dsp, hi  # noqa: E402
from .pointing import ManualPointing, Site, parse_angle  # noqa: E402
from .recorder import Recorder  # noqa: E402
from .launcher import UsbSource, find_rtl_tcp  # noqa: E402
from .rtltcp import RtlTcpSource  # noqa: E402
from .simulator import SimulatedSource  # noqa: E402
from .spectrometer import Spectrometer  # noqa: E402
from .velocity import HI_FREQ_HZ  # noqa: E402

R820T_GAINS = [0.0, 0.9, 1.4, 2.7, 3.7, 7.7, 8.7, 12.5, 14.4, 15.7, 16.6, 19.7, 20.7,
               22.9, 25.4, 28.0, 29.7, 32.8, 33.8, 36.4, 37.2, 38.6, 40.2, 42.1, 43.4,
               43.9, 44.5, 48.0, 49.6]
SRC_USB, SRC_NET, SRC_SIM = "RTL-SDR (USB)", "rtl_tcp (network)", "Simulation"
SOURCES = [SRC_USB, SRC_NET, SRC_SIM]
SAMPLE_RATES = ["0.25", "1.024", "1.4", "2.048", "2.4", "2.56"]
FFT_SIZES = ["256", "512", "1024", "2048", "4096", "8192"]

BG = "#14161b"
PANEL = "#1d2027"
FG = "#d8dce6"
DIM = "#8a91a0"
ACCENT = "#4fb3ff"
WARM = "#ffb347"


def app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.join(os.path.expanduser("~"), "pancar")


class Config(dict):
    DEFAULTS = {
        "source": "RTL-SDR (USB)", "rtl_tcp_path": "", "host": "127.0.0.1", "port": 1234,
        "center_mhz": HI_FREQ_HZ / 1e6, "rate_msps": "2.4", "gain": "38.6",
        "nfft": "1024", "ppm": 0, "bias_tee": False,
        "site_lat": -6.8915, "site_lon": 107.6107, "site_h": 770.0,
        "tsys": 150.0, "auto_connect": True, "data_dir": "", "telescope": "", "autosave_s": 60,
    }

    def __init__(self, path):
        super().__init__(self.DEFAULTS)
        self.path = path
        try:
            with open(path) as f:
                self.update(json.load(f))
        except (OSError, ValueError):
            pass

    def save(self):
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w") as f:
                json.dump(self, f, indent=2)
        except OSError:
            pass


class SpectrometerView(ctk.CTkFrame):
    REFRESH_MS = 100
    WF_ROWS = 300

    def __init__(self, master, pointing=None, config_path=None, **kw):
        super().__init__(master, fg_color=BG, **kw)
        base = app_dir()
        self.cfg = Config(config_path or os.path.join(base, "pancar_config.json"))
        if not self.cfg["data_dir"]:
            self.cfg["data_dir"] = os.path.join(base, "data")
        self.site = Site(self.cfg["site_lat"], self.cfg["site_lon"], self.cfg["site_h"])
        self.manual = ManualPointing(self.site)
        self.external = pointing                    # e.g. BERT mount
        self.engine = None
        self.off = None                             # OFF reference Spectrum
        self.recorder = None
        self.hi_mode = tk.BooleanVar(value=False)
        self.trace_var = tk.StringVar(value="Live")
        self.autoscale_var = tk.BooleanVar(value=True)
        self.autoscale_var.trace_add("write", lambda *_: setattr(self, "_ylim", None))
        self.want_run = False          # the user wants acquisition (Start pressed / auto)
        self._conn = None              # [thread, source, error] while connecting
        self._next_try = 0.0
        self._waiting_msg = ""
        self._leg_key = None
        self.autosave = tk.BooleanVar(value=False)
        self._last_err = 0
        self._wf_extent = None

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self._build_plots()
        self.status = ctk.CTkLabel(self, text="Ready. Choose a source and press Start.",
                                   anchor="w", text_color=DIM, height=22)
        self.status.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 4))
        self.after(self.REFRESH_MS, self._tick)
        if self.cfg.get("auto_connect", True) and self.src_opt.get() == SRC_USB:
            self.want_run = True          # plug-and-play: connect as soon as a dongle is there
            self._set_button("waiting")
            self._next_try = time.monotonic() + 0.5

    # ================================================================ widgets
    def _section(self, title):
        f = ctk.CTkFrame(self.side, fg_color=PANEL, corner_radius=8)
        f.pack(fill="x", padx=6, pady=5)
        f.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(f, text=title, font=ctk.CTkFont(weight="bold"),
                     text_color=ACCENT).grid(row=0, column=0, columnspan=3, sticky="w",
                                             padx=10, pady=(6, 2))
        f._row = 1
        return f

    def _row(self, sec, label, widget, unit=""):
        ctk.CTkLabel(sec, text=label, text_color=FG).grid(row=sec._row, column=0,
                                                          sticky="w", padx=(10, 6), pady=2)
        widget.grid(row=sec._row, column=1, sticky="ew", padx=(0, 4), pady=2)
        if unit:
            ctk.CTkLabel(sec, text=unit, text_color=DIM).grid(row=sec._row, column=2,
                                                              sticky="w", padx=(0, 8))
        sec._row += 1
        return widget

    def _full(self, sec, widget, pady=3):
        widget.grid(row=sec._row, column=0, columnspan=3, sticky="ew", padx=10, pady=pady)
        sec._row += 1
        return widget

    def _entry(self, sec, value, width=110):
        e = ctk.CTkEntry(sec, width=width)
        e.insert(0, str(value))
        return e

    def _build_sidebar(self):
        self.side = ctk.CTkScrollableFrame(self, width=300, fg_color=BG)
        self.side.grid(row=0, column=0, sticky="nsw", padx=(6, 0), pady=6)
        c = self.cfg

        # --- source
        s = self._section("Source")
        self.src_opt = self._row(s, "Input", ctk.CTkOptionMenu(
            s, values=SOURCES, width=150, command=lambda _: self._src_changed()))
        self.src_opt.set(c["source"] if c["source"] in SOURCES else SOURCES[0])
        self.host_e = self._row(s, "Host", self._entry(s, c["host"]))
        self.port_e = self._row(s, "Port", self._entry(s, c["port"]))
        self.start_btn = self._full(s, ctk.CTkButton(s, text="Start", command=self.toggle))
        self.src_info = self._full(s, ctk.CTkLabel(s, text="", text_color=DIM, anchor="w"))

        # --- receiver
        s = self._section("Receiver")
        self.freq_e = self._row(s, "Centre", self._entry(s, "%.6f" % c["center_mhz"]), "MHz")
        self.rate_opt = self._row(s, "Sample rate", ctk.CTkOptionMenu(s, values=SAMPLE_RATES, width=110), "MS/s")
        self.rate_opt.set(c["rate_msps"])
        self.gain_opt = self._row(s, "Gain", ctk.CTkOptionMenu(
            s, values=["auto"] + ["%.1f" % g for g in R820T_GAINS], width=110), "dB")
        self.gain_opt.set(c["gain"])
        self.nfft_opt = self._row(s, "FFT size", ctk.CTkOptionMenu(s, values=FFT_SIZES, width=110))
        self.nfft_opt.set(c["nfft"])
        self.ppm_e = self._row(s, "Correction", self._entry(s, c["ppm"]), "ppm")
        self.bias = self._full(s, ctk.CTkCheckBox(s, text="Bias-tee (LNA power)"))
        if c["bias_tee"]:
            self.bias.select()
        row = ctk.CTkFrame(s, fg_color="transparent")
        ctk.CTkButton(row, text="HI 1420.406", width=120,
                      command=lambda: self._set_freq(HI_FREQ_HZ / 1e6)).pack(side="left", padx=(0, 4))
        ctk.CTkButton(row, text="Apply", width=120, command=self.apply_settings).pack(side="left")
        self._full(s, row)

        # --- integration
        s = self._section("Integration")
        self.integ_lbl = self._full(s, ctk.CTkLabel(s, text="—", anchor="w", justify="left"))
        self._full(s, ctk.CTkButton(s, text="Reset integration", command=self.reset_integration))
        row = ctk.CTkFrame(s, fg_color="transparent")
        ctk.CTkCheckBox(row, text="Auto-save every", variable=self.autosave,
                        width=20).pack(side="left")
        self.autosave_e = ctk.CTkEntry(row, width=50)
        self.autosave_e.insert(0, str(c["autosave_s"]))
        self.autosave_e.pack(side="left", padx=4)
        ctk.CTkLabel(row, text="s", text_color=DIM).pack(side="left")
        self._full(s, row)

        # --- display
        s = self._section("Display")
        row = ctk.CTkFrame(s, fg_color="transparent")
        ctk.CTkLabel(row, text="Trace", text_color=FG).pack(side="left", padx=(0, 8))
        ctk.CTkSegmentedButton(row, values=["Live", "Integrated", "Both"],
                               variable=self.trace_var).pack(side="left")
        self._full(s, row)
        self._full(s, ctk.CTkCheckBox(s, text="Auto-scale", variable=self.autoscale_var))
        self._full(s, ctk.CTkLabel(s, text="Double-click the spectrum or waterfall\nto tune there.",
                                   text_color=DIM, anchor="w", justify="left"))

        # --- pointing
        s = self._section("Pointing")
        values = ["RA/Dec", "Galactic l/b", "Az/El"]
        if self.external is not None:
            values = ["External (mount)"] + values
        self.pt_mode = self._row(s, "Mode", ctk.CTkOptionMenu(s, values=values, width=140,
                                                               command=lambda _: self._pt_labels()))
        self.pt_mode.set(values[0])
        self.pt_a_lbl = ctk.CTkLabel(s, text="RA", text_color=FG)
        self.pt_a = self._entry(s, "")
        self.pt_b_lbl = ctk.CTkLabel(s, text="Dec", text_color=FG)
        self.pt_b = self._entry(s, "")
        for lbl, ent in ((self.pt_a_lbl, self.pt_a), (self.pt_b_lbl, self.pt_b)):
            lbl.grid(row=s._row, column=0, sticky="w", padx=(10, 6), pady=2)
            ent.grid(row=s._row, column=1, sticky="ew", padx=(0, 4), pady=2)
            s._row += 1
        self.pt_name = self._row(s, "Target", self._entry(s, ""))
        self._full(s, ctk.CTkButton(s, text="Set pointing", command=self.set_pointing))
        self.pt_lbl = self._full(s, ctk.CTkLabel(s, text="no pointing", text_color=DIM,
                                                 anchor="w", justify="left", wraplength=270))
        self.lat_e = self._row(s, "Site lat", self._entry(s, c["site_lat"]), "°")
        self.lon_e = self._row(s, "Site lon", self._entry(s, c["site_lon"]), "°")
        self.h_e = self._row(s, "Height", self._entry(s, c["site_h"]), "m")
        self._pt_labels()

        # --- HI mode
        s = self._section("HI 21 cm")
        self._full(s, ctk.CTkSwitch(s, text="HI mode (velocity axis)", variable=self.hi_mode))
        row = ctk.CTkFrame(s, fg_color="transparent")
        ctk.CTkButton(row, text="Use as OFF", width=120, command=self.set_off).pack(side="left", padx=(0, 4))
        ctk.CTkButton(row, text="Clear OFF", width=120, fg_color="#444a57",
                      command=self.clear_off).pack(side="left")
        self._full(s, row)
        self.tsys_e = self._row(s, "Tsys", self._entry(s, c["tsys"]), "K")
        self.rebin_opt = self._row(s, "Smooth", ctk.CTkOptionMenu(
            s, values=["1", "2", "4", "8", "16"], width=110), "ch")
        self.rebin_opt.set("4")
        self.vwin_e = self._row(s, "Line window", self._entry(s, "-150 150"), "km/s")
        self.hi_lbl = self._full(s, ctk.CTkLabel(s, text="OFF: none", text_color=DIM,
                                                 anchor="w", justify="left", wraplength=270))

        # --- record
        s = self._section("Record")
        self.sess_e = self._row(s, "Label", self._entry(s, ""))
        row = ctk.CTkFrame(s, fg_color="transparent")
        ctk.CTkButton(row, text="New session", width=120, command=self.new_session).pack(side="left", padx=(0, 4))
        ctk.CTkButton(row, text="Save spectrum", width=120, fg_color="#2f8f5b",
                      hover_color="#287a4e", command=self.save_spectrum).pack(side="left")
        self._full(s, row)
        self._full(s, ctk.CTkButton(s, text="Data folder…", fg_color="#444a57",
                                    command=self.choose_folder))
        self.rec_lbl = self._full(s, ctk.CTkLabel(s, text=self.cfg["data_dir"], text_color=DIM,
                                                  anchor="w", justify="left", wraplength=270))
        self._src_changed()

    def _build_plots(self):
        frame = ctk.CTkFrame(self, fg_color=BG)
        frame.grid(row=0, column=1, sticky="nsew", padx=6, pady=6)
        self.fig = Figure(figsize=(9, 7), dpi=100, facecolor=BG)
        gs = self.fig.add_gridspec(2, 1, height_ratios=[1.15, 1], hspace=0.32,
                                   left=0.085, right=0.975, top=0.95, bottom=0.08)
        self.ax = self.fig.add_subplot(gs[0])
        self.axw = self.fig.add_subplot(gs[1])
        for a in (self.ax, self.axw):
            a.set_facecolor("#0f1115")
            a.tick_params(colors=DIM, labelsize=9)
            for sp in a.spines.values():
                sp.set_color("#3a3f4b")
        self.ax.grid(color="#2a2e37", lw=0.6)
        (self.line_blk,) = self.ax.plot([], [], color="#7f8aa0", lw=0.7, label="live", animated=True)
        (self.line_int,) = self.ax.plot([], [], color=ACCENT, lw=1.2, label="integrated", animated=True)
        (self.line_off,) = self.ax.plot([], [], color=WARM, lw=0.9, alpha=0.8, label="OFF", animated=True)
        self.zero = self.ax.axhline(0, color="#3a3f4b", lw=0.8, visible=False)
        self.leg = None
        self.title = self.ax.set_title("", color=FG, fontsize=10, loc="left")
        self.title.set_animated(True)
        cmap = matplotlib.colormaps["inferno"].copy()
        cmap.set_bad("#0f1115")
        self.wf = self.axw.imshow(np.full((2, 2), np.nan), aspect="auto", cmap=cmap,
                                  origin="upper", interpolation="nearest", animated=True)
        self._wf_img = None
        self._clim = None
        self._bg = None
        self._full_redraw = True
        self.axw.set_xlabel("Frequency [MHz]", color=DIM, fontsize=9)
        self.axw.set_ylabel("Time ago [s]", color=DIM, fontsize=9)
        self.axw.set_title("Waterfall", color=FG, fontsize=10, loc="left")
        self.canvas = FigureCanvasTkAgg(self.fig, master=frame)
        tb_frame = tk.Frame(frame, bg=BG)
        tb_frame.pack(side="bottom", fill="x")
        self.toolbar = NavigationToolbar2Tk(self.canvas, tb_frame, pack_toolbar=False)
        self.toolbar.configure(bg=BG)
        self.toolbar.pack(side="left")
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)
        _home = self.toolbar.home

        def home(*a):
            self._ylim = None
            self.autoscale_var.set(True)
            _home(*a)
        self.toolbar.home = home
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.canvas.mpl_connect("draw_event", self._on_draw)
        self._mode_drawn = None
        self._ylim = None

    # ============================================================== actions
    def msg(self, text, error=False, warn=False):
        stamp = dt.datetime.now().strftime("%H:%M:%S")
        color = "#ff6b6b" if error else (WARM if warn else DIM)
        self.status.configure(text="%s  %s" % (stamp, text), text_color=color)

    def _src_changed(self):
        net = self.src_opt.get() == SRC_NET
        state = "normal" if net else "disabled"
        self.host_e.configure(state=state)
        self.port_e.configure(state=state)

    def _set_freq(self, mhz):
        self.freq_e.delete(0, "end")
        self.freq_e.insert(0, "%.6f" % mhz)
        if self.engine:
            self.apply_settings()

    def _pt_labels(self):
        m = self.pt_mode.get()
        names = {"RA/Dec": ("RA", "Dec"), "Galactic l/b": ("l", "b"), "Az/El": ("Az", "El")}
        a, b = names.get(m, ("—", "—"))
        self.pt_a_lbl.configure(text=a)
        self.pt_b_lbl.configure(text=b)
        st = "disabled" if m.startswith("External") else "normal"
        for w in (self.pt_a, self.pt_b, self.pt_name):
            w.configure(state=st)

    def _read_settings(self):
        g = self.gain_opt.get()
        return dict(center_freq_hz=float(self.freq_e.get()) * 1e6,
                    sample_rate_hz=float(self.rate_opt.get()) * 1e6,
                    gain_db=None if g == "auto" else float(g),
                    nfft=int(self.nfft_opt.get()),
                    ppm=int(float(self.ppm_e.get() or 0)),
                    bias_tee=bool(self.bias.get()))

    def _read_site(self):
        self.site.lat_deg = float(self.lat_e.get())
        self.site.lon_deg = float(self.lon_e.get())
        self.site.height_m = float(self.h_e.get())

    def _provider(self):
        if self.pt_mode.get().startswith("External"):
            return self.external
        return self.manual

    def toggle(self):
        if self.want_run:
            self.stop()
        else:
            self.start()

    def _set_button(self, state):
        if state == "idle":
            th = ctk.ThemeManager.theme["CTkButton"]
            self.start_btn.configure(text="Start", fg_color=th["fg_color"], hover_color=th["hover_color"])
        elif state == "running":
            self.start_btn.configure(text="Stop", fg_color="#b3473d", hover_color="#963a32")
        else:   # connecting / waiting for a dongle
            self.start_btn.configure(text="Stop (waiting…)", fg_color="#8a6a1f", hover_color="#735818")

    def start(self):
        """User pressed Start."""
        try:
            self._read_settings()
            self._read_site()
        except ValueError as e:
            self.msg("Invalid setting: %s" % e, True)
            return
        self.want_run = True
        self._waiting_msg = ""
        self._set_button("waiting")
        self._connect(interactive=True)

    def _make_source(self, interactive):
        choice = self.src_opt.get()
        provider = self._provider()
        if choice == SRC_SIM:
            return SimulatedSource(pointing=provider, site=self.site)
        if choice == SRC_USB:
            exe = find_rtl_tcp(self.cfg.get("rtl_tcp_path"))
            if exe is None and interactive:
                exe = self._ask_rtl_tcp()
            if exe is None:
                return None
            return UsbSource(exe)
        return RtlTcpSource(self.host_e.get().strip(), int(self.port_e.get()))

    def _connect(self, interactive=False):
        """Open the source in a background thread so the window never freezes."""
        if self._conn is not None:
            return
        src = self._make_source(interactive)
        if src is None:
            self.want_run = False
            self._set_button("idle")
            self.msg("rtl_tcp not found: put it in the 'rtl_tcp' folder next to Pancar, "
                     "then press Start.", True)
            return
        if not self._waiting_msg:
            self.msg("Connecting to %s ..." % src.name)
        conn = [None, src, None]

        def work():
            try:
                src.open()
            except Exception as e:
                conn[2] = e
        conn[0] = threading.Thread(target=work, daemon=True)
        self._conn = conn
        conn[0].start()

    def _connect_done(self):
        """Called from the refresh loop when the connect thread has finished."""
        _, src, err = self._conn
        self._conn = None
        if not self.want_run:                   # user pressed Stop meanwhile
            if err is None:
                src.close()
            return
        if err is not None:
            if self.src_opt.get() == SRC_USB:   # keep trying: plug-and-play
                self._waiting_msg = str(err)
                self.msg("Waiting for RTL-SDR: %s" % err, warn=True)
                self._next_try = time.monotonic() + 2.0
                self._set_button("waiting")
            else:
                self.want_run = False
                self._set_button("idle")
                if self.src_opt.get() == SRC_NET:
                    self.msg("Cannot connect to rtl_tcp at %s:%s (%s). Is rtl_tcp running?"
                             % (self.host_e.get(), self.port_e.get(), err), True)
                else:
                    self.msg(str(err), True)
            return
        try:
            settings = self._read_settings()
        except ValueError:
            settings = {}
        self.engine = Spectrometer(src, pointing=self._provider())
        if settings:
            self.engine.configure(**settings)
        self.engine.start()
        self._last_err = 0
        self._set_button("running")
        self.src_info.configure(text="Tuner: %s" % getattr(src, "tuner", "?"))
        self._save_cfg()
        self.msg(("Connected: %s" if self._waiting_msg else "Running: %s") % src.name)
        self._waiting_msg = ""

    def _supervise(self):
        """Plug-and-play: start when a dongle appears, reconnect when it drops."""
        if self._conn is not None:
            if not self._conn[0].is_alive():
                self._connect_done()
            return
        eng = self.engine
        if eng is not None and not eng.running and self.want_run:
            reason = eng.errors[-1] if eng.errors else "source closed"
            eng.stop()
            self.engine = None
            if self.src_opt.get() == SRC_USB:
                self._waiting_msg = reason
                self.msg("RTL-SDR disconnected (%s). Waiting to reconnect..." % reason, warn=True)
                self._set_button("waiting")
                self._next_try = time.monotonic() + 1.0
            else:
                self.want_run = False
                self._set_button("idle")
                self.msg("Acquisition stopped: %s" % reason, True)
            return
        if self.want_run and self.engine is None and time.monotonic() >= self._next_try:
            self._connect(interactive=False)

    def _ask_rtl_tcp(self):
        """rtl_tcp not found: let the user point to it once."""
        from tkinter import messagebox
        messagebox.showinfo(
            "rtl_tcp needed",
            "Pancar uses the free program rtl_tcp to talk to the RTL-SDR.\n\n"
            "Download Release.zip from github.com/rtlsdrblog/rtl-sdr-blog/releases, "
            "unzip it, and select rtl_tcp.exe (in the x64 folder) in the next window.\n\n"
            "Tip: put the unzipped folder next to Pancar as 'rtl_tcp' and it is found "
            "automatically.")
        kw = {"filetypes": [("rtl_tcp", "rtl_tcp.exe"), ("All files", "*")]} if os.name == "nt" else {}
        path = filedialog.askopenfilename(title="Select rtl_tcp", **kw)
        if not path:
            self.msg("rtl_tcp not selected.", True)
            return None
        self.cfg["rtl_tcp_path"] = path
        self.cfg.save()
        return path

    def stop(self):
        self.want_run = False
        self._waiting_msg = ""
        if self.engine:
            self.engine.stop()
        self._set_button("idle")
        self.msg("Stopped.")

    def apply_settings(self):
        try:
            settings = self._read_settings()
        except ValueError as e:
            self.msg("Invalid setting: %s" % e, True)
            return
        if self.engine and self.engine.running:
            old = self.engine.settings
            if (settings["nfft"] != old.nfft or settings["center_freq_hz"] != old.center_freq_hz
                    or settings["sample_rate_hz"] != old.sample_rate_hz) and self.off is not None:
                self.clear_off()
                self.msg("Frequency setup changed: OFF reference cleared.")
            self.engine.configure(**settings)
        self._save_cfg()
        self.msg("Settings applied (integration restarted).")

    def reset_integration(self):
        if self.engine:
            self.engine.reset_integration()
            self.msg("Integration reset.")

    def set_pointing(self):
        m = self.pt_mode.get()
        if m.startswith("External"):
            self.msg("Pointing comes from the mount.")
            return
        try:
            self._read_site()
            name = self.pt_name.get().strip()
            if m == "RA/Dec":
                self.manual.set_radec(parse_angle(self.pt_a.get(), hours=True),
                                      parse_angle(self.pt_b.get()), name)
            elif m == "Galactic l/b":
                self.manual.set_galactic(parse_angle(self.pt_a.get()), parse_angle(self.pt_b.get()), name)
            else:
                self.manual.set_altaz(parse_angle(self.pt_a.get()), parse_angle(self.pt_b.get()), name)
        except ValueError as e:
            self.msg("Invalid coordinate: %s" % e, True)
            return
        if self.engine:
            self.engine.reset_integration()
        self.msg("Pointing set; integration restarted.")

    def set_off(self):
        spec = self.engine.snapshot() if self.engine else None
        if spec is None:
            self.msg("Nothing integrated yet.", True)
            return
        self.off = spec
        self._off_saved_in = None
        self.line_off.set_visible(True)
        if self.recorder and self.recorder.session_dir:
            self._save(spec, kind="off")
        self.engine.reset_integration()
        self.msg("OFF reference stored (%.0f s). Now point ON-source." % spec.seconds)

    def clear_off(self):
        self.off = None
        self.msg("OFF reference cleared.")

    def new_session(self):
        self.recorder = Recorder(self.cfg["data_dir"], telescope=self.cfg.get("telescope", ""))
        d = self.recorder.new_session(self.sess_e.get().strip())
        self.rec_lbl.configure(text=d)
        self.msg("New session: %s" % d)

    def choose_folder(self):
        d = filedialog.askdirectory(initialdir=self.cfg["data_dir"])
        if d:
            self.cfg["data_dir"] = d
            self.recorder = None
            self.rec_lbl.configure(text=d)
            self._save_cfg()

    def save_spectrum(self):
        spec = self.engine.snapshot() if self.engine else None
        if spec is None:
            self.msg("Nothing integrated yet.", True)
            return
        path = self._save(spec, kind="on")
        if path:
            self.msg("Saved %s (%.1f s)" % (os.path.basename(path), spec.seconds))

    def _save(self, spec, kind):
        if self.recorder is None or self.recorder.session_dir is None:
            self.new_session()
        meta = dict(time_utc=spec.start_utc, exposure_s=spec.seconds,
                    center_freq_hz=spec.settings.center_freq_hz,
                    sample_rate_hz=spec.settings.sample_rate_hz, nfft=spec.settings.nfft,
                    gain_db=spec.settings.gain_db, n_spectra=spec.n_spectra,
                    source=spec.source, site=self.site)
        if kind == "off":
            self._off_saved_in = self.recorder.session_dir
        elif self.off is not None and getattr(self, "_off_saved_in", None) != self.recorder.session_dir:
            self._save(self.off, "off")          # keep the reference next to the ON data
        extra = None
        if kind == "on" and self.hi_mode.get():
            r = self._reduce(spec, rebin=1)
            if r is not None:
                meta["vlsr_corr_kms"] = r.vlsr_corr if r.lsr_ok else None
                extra = {"v_lsr_kms": r.v_lsr[::-1], "hi_signal": r.signal[::-1]}
        try:
            return self.recorder.save(spec.freqs, spec.power, meta, spec.pointing, extra, kind)
        except Exception as e:
            self.msg("Save failed: %s" % e, True)
            return None

    def _reduce(self, spec, rebin=None):
        try:
            tsys = float(self.tsys_e.get() or 0) or None
            lo, hi_ = (float(x) for x in self.vwin_e.get().replace(",", " ").split()[:2])
        except ValueError:
            tsys, lo, hi_ = None, -150.0, 150.0
        off = self.off if (self.off is not None and self.off.power.shape == spec.power.shape) else None
        return hi.reduce_hi(spec, off, self.site, tsys_k=tsys, line_window_kms=(lo, hi_),
                            rebin_factor=int(self.rebin_opt.get()) if rebin is None else rebin)

    def _save_cfg(self):
        c = self.cfg
        c["source"] = self.src_opt.get()
        c["host"] = self.host_e.get()
        try:
            c["port"] = int(self.port_e.get())
            c["center_mhz"] = float(self.freq_e.get())
            c["ppm"] = int(float(self.ppm_e.get() or 0))
            c["site_lat"], c["site_lon"], c["site_h"] = (float(self.lat_e.get()),
                                                          float(self.lon_e.get()),
                                                          float(self.h_e.get()))
            c["tsys"] = float(self.tsys_e.get())
            c["autosave_s"] = float(self.autosave_e.get())
        except ValueError:
            pass
        c["rate_msps"], c["gain"], c["nfft"] = self.rate_opt.get(), self.gain_opt.get(), self.nfft_opt.get()
        c["bias_tee"] = bool(self.bias.get())
        c.save()

    # ============================================================== refresh
    def _tick(self):
        t0 = time.perf_counter()
        try:
            self._refresh()
        except Exception as e:      # never let the refresh loop die
            self.msg("Display error: %s" % e, True)
        spent = int(1000 * (time.perf_counter() - t0))
        self.after(max(15, self.REFRESH_MS - spent), self._tick)   # ~10 frames/s

    def _refresh(self):
        self._supervise()
        eng = self.engine
        p = self._provider().get() if self._provider() is not None else None
        self.pt_lbl.configure(text=p.short() if p else "no pointing")
        if eng is None:
            return
        if eng.running and eng.errors and len(eng.errors) != self._last_err:
            self._last_err = len(eng.errors)
            self.msg(eng.errors[-1], True)

        spec = eng.snapshot()
        if spec is None:
            return
        s = spec.settings
        chbw = spec.channel_bw
        noise = eng.integ.radiometer_noise(chbw)
        self.integ_lbl.configure(text="t = %.1f s   (%d spectra)\nchannel %.2f kHz, noise %.4f%%"
                                 % (spec.seconds, spec.n_spectra, chbw / 1e3, 100 * noise))

        if self.autosave.get():
            try:
                every = float(self.autosave_e.get())
            except ValueError:
                every = 0
            if every > 0 and spec.seconds >= every:
                path = self._save(spec, "on")
                eng.reset_integration()
                if path:
                    self.msg("Auto-saved %s" % os.path.basename(path))

        f_mhz = spec.freqs / 1e6
        mode = "hi" if self.hi_mode.get() else "spec"
        labels = (self.ax.get_xlabel(), self.ax.get_ylabel())
        if mode == "hi":
            r = self._reduce(spec)
            self.line_int.set_data(r.v_lsr, r.signal)
            self.line_int.set_label("integrated")
            self.line_blk.set_visible(False)
            self.line_off.set_visible(False)
            self.zero.set_visible(True)
            self._legend([])
            self.ax.set_xlabel("v_LSR [km/s]" if r.lsr_ok else "v_topo [km/s] (no pointing → no LSR)",
                               color=DIM, fontsize=9)
            self.ax.set_ylabel(r.unit, color=DIM, fontsize=9)
            rescaled = self._autoscale(r.v_lsr, r.signal, mode)
            self.title.set_text("HI 21 cm  ·  %s  ·  peak %.1f km/s, %.3g (rms %.2g)  ·  v_corr %+.2f km/s"
                                % (r.method, r.peak_v, r.peak_value, r.rms, r.vlsr_corr))
            self.hi_lbl.configure(text=("OFF: %.0f s integrated" % self.off.seconds) if self.off
                                  else "OFF: none (using baseline fit)")
        else:
            self.zero.set_visible(False)
            trace = self.trace_var.get()
            live = eng.smooth if (eng.smooth is not None and eng.smooth.shape == spec.power.shape) else None
            y_int = dsp.to_db(spec.power)
            y_live = dsp.to_db(live) if live is not None else y_int
            if trace == "Live":
                main, main_lbl, second = y_live, "live", None
            elif trace == "Integrated":
                main, main_lbl, second = y_int, "integrated", None
            else:
                main, main_lbl, second = y_int, "integrated", y_live
            self.line_int.set_data(f_mhz, main)
            self.line_int.set_label(main_lbl)
            self.line_blk.set_visible(second is not None)
            if second is not None:
                self.line_blk.set_data(f_mhz, second)
            show_off = self.off is not None and self.off.power.shape == spec.power.shape
            self.line_off.set_visible(show_off)
            if show_off:
                self.line_off.set_data(f_mhz, dsp.to_db(self.off.power))
            self._legend([ln for ln in (self.line_int, self.line_blk, self.line_off)
                          if ln.get_visible()])
            self.ax.set_xlabel("Frequency [MHz]", color=DIM, fontsize=9)
            self.ax.set_ylabel("Power [dB, relative]", color=DIM, fontsize=9)
            rescaled = self._autoscale(f_mhz, main, mode)
            self.title.set_text("Spectrum  ·  %.4f MHz  ·  %.3f MS/s  ·  gain %s"
                                % (s.center_freq_hz / 1e6, s.sample_rate_hz / 1e6,
                                   "auto" if s.gain_db is None else "%.1f dB" % s.gain_db))
        if rescaled or labels != (self.ax.get_xlabel(), self.ax.get_ylabel()):
            self._full_redraw = True
        self._update_waterfall(eng, f_mhz, s.block_s)
        self._blit()

    # -------------------------------------------------------------- drawing
    def _update_waterfall(self, eng, f_mhz, block_s):
        """Scrolling waterfall with a fixed time axis (newest line on top)."""
        wf = eng.waterfall_array()
        if wf is None or wf.shape[1] != f_mhz.size:
            return
        rows = self.WF_ROWS
        if self._wf_img is None or self._wf_img.shape[1] != f_mhz.size:
            self._wf_img = np.full((rows, f_mhz.size), np.nan, dtype=np.float32)
            self._clim = None
        k = min(rows, wf.shape[0])
        self._wf_img[:] = np.nan
        self._wf_img[:k] = wf[::-1][:k]
        self.wf.set_data(self._wf_img)
        lo, hi_ = np.percentile(wf[-min(50, wf.shape[0]):], [5, 99.7])
        if self._clim is None:
            self._clim = (lo, hi_)
        else:                       # change the colours slowly: no flicker
            a = 0.1
            self._clim = ((1 - a) * self._clim[0] + a * lo, (1 - a) * self._clim[1] + a * hi_)
        self.wf.set_clim(self._clim[0], self._clim[1] + 1e-6)
        extent = (f_mhz[0], f_mhz[-1], rows * block_s, 0)
        if extent != self._wf_extent:
            self.wf.set_extent(extent)
            self.axw.set_xlim(f_mhz[0], f_mhz[-1])
            self.axw.set_ylim(rows * block_s, 0)
            self._wf_extent = extent
            self._full_redraw = True

    def _animated(self):
        return [self.line_blk, self.line_off, self.line_int, self.title, self.wf]

    def _on_draw(self, event):
        """After a full redraw: remember the static background, draw the data."""
        self._bg = self.canvas.copy_from_bbox(self.fig.bbox)
        self._draw_animated()

    def _draw_animated(self):
        for art in self._animated():
            if art.get_visible():
                art.axes.draw_artist(art)

    def _blit(self):
        """Redraw only curves and waterfall; axes/ticks are redrawn only when they change."""
        if self._full_redraw or self._bg is None or self.toolbar.mode:
            self._full_redraw = False
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._bg)
        self._draw_animated()
        self.canvas.blit(self.fig.bbox)

    def _legend(self, lines):
        """Show a legend only when more than one curve is on screen."""
        key = tuple(ln.get_label() for ln in lines)
        if key == self._leg_key:
            return
        self._leg_key = key
        self._full_redraw = True
        if self.leg is not None:
            self.leg.remove()
            self.leg = None
        if len(lines) > 1:
            self.leg = self.ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right",
                                      fontsize=8, facecolor=PANEL, edgecolor="#3a3f4b",
                                      labelcolor=FG)

    def _autoscale(self, x, y, mode):
        """Keep the axes steady: change the y range only when the data leave it
        (or use far less of it), rounded to whole steps. Returns True if changed."""
        if self.toolbar.mode:              # zooming/panning: stop auto-scaling
            self.autoscale_var.set(False)
            return False
        if not self.autoscale_var.get():
            return False
        y = np.asarray(y)
        n = y.size
        k = int(n * 0.03)
        core = y[k:n - k] if n > 2 * k + 4 else y
        core = core[np.isfinite(core)]
        if core.size == 0:
            return False
        lo, hi_ = np.percentile(core, [0.5, 99.9])
        span = max(hi_ - lo, 1e-9)
        if mode == "spec":
            step = 5.0 if span > 8 else (2.0 if span > 3 else 1.0)
        else:
            mag = 10 ** np.floor(np.log10(span / 4))
            step = mag * min((1, 2, 5, 10), key=lambda m: abs(span / 4 - m * mag))
        want = (np.floor((lo - 0.05 * span) / step) * step, np.ceil((hi_ + 0.05 * span) / step) * step)
        cur = self._ylim
        changed = False
        if (cur is None or mode != self._mode_drawn or lo < cur[0] or hi_ > cur[1]
                or (cur[1] - cur[0]) > 2.0 * (want[1] - want[0]) + 2 * step):
            self._ylim = want
            self.ax.set_ylim(*want)
            changed = True
        xl = (float(x[0]), float(x[-1])) if x[0] < x[-1] else (float(x[-1]), float(x[0]))
        if tuple(round(v, 6) for v in self.ax.get_xlim()) != tuple(round(v, 6) for v in xl):
            self.ax.set_xlim(*xl)
            changed = True
        self._mode_drawn = mode
        return changed

    def _on_click(self, ev):
        """Double-click on the spectrum or waterfall: tune to that frequency."""
        if not ev.dblclick or self.toolbar.mode or ev.xdata is None:
            return
        if ev.inaxes is self.axw or (ev.inaxes is self.ax and not self.hi_mode.get()):
            self._set_freq(float(ev.xdata))
            self.autoscale_var.set(True)
            self.msg("Tuned to %.4f MHz" % ev.xdata)

    def shutdown(self):
        self.want_run = False
        self._save_cfg()
        if self.engine:
            self.engine.stop()


class App(ctk.CTk):
    def __init__(self):
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        super().__init__()
        self.title("Pancar %s - RTL-SDR radio astronomy spectrometer" % __version__)
        self.geometry("1360x860")
        self.configure(fg_color=BG)
        self.view = SpectrometerView(self)
        self.view.pack(fill="both", expand=True)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def on_close(self):
        self.view.shutdown()
        self.destroy()


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
