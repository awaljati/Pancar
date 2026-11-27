"""
pointing.py - Where the antenna is looking.

pancar does not control a mount itself. It asks a *pointing provider*
for the current position and stores it with every recorded spectrum.

A provider is any object with a method ``get() -> Pointing | None``.
Built in:
  * ManualPointing  : fixed RA/Dec or Az/El typed by the user
  * CallbackPointing: wraps any function, e.g. the BERT mount:

        from control import Mount, load_site
        provider = CallbackPointing(lambda: bert_pointing(mount, site))

See README "Integrating with BERT".
"""

import datetime as dt
import math
from dataclasses import asdict, dataclass, field


@dataclass
class Site:
    lat_deg: float = -6.8915      # default: Bandung (ITB)
    lon_deg: float = 107.6107
    height_m: float = 770.0
    name: str = "Bandung"


@dataclass
class Pointing:
    """One pointing sample. Any field may be None if unknown."""
    time_utc: dt.datetime = field(default_factory=lambda: dt.datetime.now(dt.timezone.utc))
    az_deg: float = None
    el_deg: float = None
    ra_deg: float = None
    dec_deg: float = None
    glon_deg: float = None
    glat_deg: float = None
    target: str = ""
    tracking: bool = False
    source: str = "manual"

    def as_dict(self):
        d = asdict(self)
        d["time_utc"] = self.time_utc.isoformat()
        return d

    def short(self):
        parts = []
        if self.target:
            parts.append(self.target)
        if self.az_deg is not None and self.el_deg is not None:
            parts.append("Az %.2f° El %.2f°" % (self.az_deg, self.el_deg))
        if self.ra_deg is not None and self.dec_deg is not None:
            parts.append("RA %.3f° Dec %+.3f°" % (self.ra_deg, self.dec_deg))
        if self.glon_deg is not None and self.glat_deg is not None:
            parts.append("l %.2f° b %+.2f°" % (self.glon_deg, self.glat_deg))
        return "  ".join(parts) or "no pointing"


def complete(p, site):
    """Fill in missing coordinate systems (needs astropy). Returns p."""
    if p is None:
        return None
    try:
        import astropy.units as u
        from astropy.coordinates import AltAz, EarthLocation, SkyCoord
        from astropy.time import Time
    except ImportError:
        return p
    loc = EarthLocation(lat=site.lat_deg * u.deg, lon=site.lon_deg * u.deg,
                        height=site.height_m * u.m)
    t = Time(p.time_utc)
    sc = None
    if p.ra_deg is not None and p.dec_deg is not None:
        sc = SkyCoord(ra=p.ra_deg * u.deg, dec=p.dec_deg * u.deg, frame="icrs")
    elif p.glon_deg is not None and p.glat_deg is not None:
        sc = SkyCoord(l=p.glon_deg * u.deg, b=p.glat_deg * u.deg, frame="galactic").icrs
    elif p.az_deg is not None and p.el_deg is not None:
        sc = SkyCoord(az=p.az_deg * u.deg, alt=p.el_deg * u.deg,
                      frame=AltAz(obstime=t, location=loc)).icrs
    if sc is None:
        return p
    if p.ra_deg is None:
        p.ra_deg, p.dec_deg = float(sc.ra.deg), float(sc.dec.deg)
    if p.glon_deg is None:
        g = sc.galactic
        p.glon_deg, p.glat_deg = float(g.l.deg), float(g.b.deg)
    if p.az_deg is None:
        aa = sc.transform_to(AltAz(obstime=t, location=loc))
        p.az_deg, p.el_deg = float(aa.az.deg), float(aa.alt.deg)
    return p


class ManualPointing:
    """Fixed position typed by the user. Equatorial positions stay fixed on
    the sky (Az/El is recomputed); Az/El positions stay fixed on the ground."""

    def __init__(self, site=None):
        self.site = site or Site()
        self.mode = None          # "radec", "galactic", "altaz" or None
        self.a = self.b = None
        self.target = ""

    def set_radec(self, ra_deg, dec_deg, target=""):
        self.mode, self.a, self.b, self.target = "radec", float(ra_deg), float(dec_deg), target

    def set_galactic(self, l_deg, b_deg, target=""):
        self.mode, self.a, self.b, self.target = "galactic", float(l_deg), float(b_deg), target

    def set_altaz(self, az_deg, el_deg, target=""):
        self.mode, self.a, self.b, self.target = "altaz", float(az_deg), float(el_deg), target

    def clear(self):
        self.mode = None

    def get(self):
        if self.mode is None:
            return None
        p = Pointing(target=self.target, source="manual")
        if self.mode == "radec":
            p.ra_deg, p.dec_deg = self.a, self.b
        elif self.mode == "galactic":
            p.glon_deg, p.glat_deg = self.a, self.b
        else:
            p.az_deg, p.el_deg = self.a, self.b
        return complete(p, self.site)


class CallbackPointing:
    """Wrap any function that returns a Pointing (or None)."""

    def __init__(self, func, site=None):
        self.func = func
        self.site = site or Site()

    def get(self):
        try:
            return complete(self.func(), self.site)
        except Exception:
            return None


def parse_angle(text, hours=False):
    """Parse '12.5', '12 30 00', '12:30:00', '-05d30m', '05h34m31.9s' -> degrees.
    If hours=True (or the text contains 'h') the value is in hours."""
    s = text.strip().lower()
    if not s:
        raise ValueError("empty angle")
    if "h" in s:
        hours = True
    for ch in "hdms°'\":":
        s = s.replace(ch, " ")
    parts = s.split()
    sign = -1.0 if parts[0].startswith("-") else 1.0
    vals = [abs(float(x)) for x in parts]
    v = 0.0
    for i, x in enumerate(vals[:3]):
        v += x / (60.0 ** i)
    v *= sign
    if hours:
        v *= 15.0
    if not math.isfinite(v):
        raise ValueError("bad angle")
    return v
