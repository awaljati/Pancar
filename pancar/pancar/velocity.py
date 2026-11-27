"""
velocity.py - Frequency <-> radial velocity, and the LSR correction.

Radio convention:  v = c * (f0 - f) / f0

Observed (topocentric) velocities include the Earth's rotation, its orbit
around the Sun and the Sun's own motion. For Galactic HI they are reported
relative to the Local Standard of Rest (LSR):

    v_lsr = v_topo + v_corr
    v_corr = (Earth -> barycentre correction, from astropy)
           + (projection of the solar peculiar motion on the line of sight)

Solar motion: Schönrich, Binney & Dehnen (2010), (U, V, W) = (11.1, 12.24, 7.25) km/s.
"""

import math

import numpy as np

C_KMS = 299792.458
HI_FREQ_HZ = 1420.405751768e6

SOLAR_UVW_KMS = (11.1, 12.24, 7.25)


def freq_to_velocity(freq_hz, rest_hz=HI_FREQ_HZ):
    """Radio-convention velocity in km/s (positive = receding)."""
    return C_KMS * (rest_hz - np.asarray(freq_hz, dtype=float)) / rest_hz


def velocity_to_freq(v_kms, rest_hz=HI_FREQ_HZ):
    return rest_hz * (1.0 - np.asarray(v_kms, dtype=float) / C_KMS)


def solar_motion_projection(glon_deg, glat_deg, uvw=SOLAR_UVW_KMS):
    """Component of the solar peculiar motion towards (l, b), km/s."""
    l, b = math.radians(glon_deg), math.radians(glat_deg)
    U, V, W = uvw
    return U * math.cos(b) * math.cos(l) + V * math.cos(b) * math.sin(l) + W * math.sin(b)


def lsr_correction(ra_deg, dec_deg, time_utc, site):
    """Return v_corr (km/s) such that v_lsr = v_topo + v_corr.

    time_utc: datetime (UTC). site: object with lat_deg, lon_deg, height_m.
    Works offline (no IERS download needed; error is far below 0.01 km/s).
    """
    import astropy.units as u
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers

    iers.conf.auto_download = False

    loc = EarthLocation(lat=site.lat_deg * u.deg, lon=site.lon_deg * u.deg,
                        height=site.height_m * u.m)
    sc = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    t = Time(time_utc)
    v_bary = sc.radial_velocity_correction(kind="barycentric", obstime=t,
                                           location=loc).to_value(u.km / u.s)
    g = sc.galactic
    return float(v_bary + solar_motion_projection(g.l.deg, g.b.deg))


def rotation_curve_velocity(glon_deg, distance_kpc, R0=8.2, V0=220.0):
    """LSR velocity of gas at (l, b=0, d) for a flat rotation curve.
    Used by the simulator and handy for teaching plots."""
    l = math.radians(glon_deg)
    R = math.sqrt(R0 ** 2 + distance_kpc ** 2 - 2 * R0 * distance_kpc * math.cos(l))
    R = max(R, 0.1)
    return R0 * math.sin(l) * (V0 / R - V0 / R0)
