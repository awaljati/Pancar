"""
bert_adapter.py - Connect pancar to the BERT mount software
(github.com/AzizahZahra/sdr-radio-telescope) without importing it.

In BERT's main.py, after the Mount, Tracker and site are created:

    from pancar.app import SpectrometerView
    from pancar.bert_adapter import bert_pointing, site_from_bert

    provider = bert_pointing(self.mount, self.tracker, self.site)
    spec_view = SpectrometerView(spectrum_tab, pointing=provider)
    spec_view.pack(fill="both", expand=True)
    spec_view.site.__dict__.update(vars(site_from_bert(self.site)))

Every saved spectrum then carries the mount's Az/El (plus RA/Dec and l/b
computed from it), the tracked target name and whether it was tracking.
"""

from .pointing import CallbackPointing, Pointing, Site


def site_from_bert(site):
    """BERT site dict {'lat','lon','h','name'} -> pancar Site."""
    return Site(lat_deg=float(site["lat"]), lon_deg=float(site["lon"]),
                height_m=float(site.get("h", 0.0)), name=site.get("name", ""))


def bert_pointing(mount, tracker=None, site=None):
    """Pointing provider reading the live position of a BERT Mount."""
    st = site_from_bert(site) if isinstance(site, dict) else (site or Site())

    def get():
        if not getattr(mount, "connected", False):
            return None
        az, el = mount.sky_position()
        p = Pointing(az_deg=float(az) % 360.0, el_deg=float(el), source="BERT mount")
        if tracker is not None and getattr(tracker, "enabled", False) and tracker.active:
            p.target = str(tracker.active[0])
            p.tracking = bool(tracker.on_target)
        return p

    return CallbackPointing(get, st)
