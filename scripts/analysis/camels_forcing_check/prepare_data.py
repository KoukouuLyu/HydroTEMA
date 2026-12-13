"""Daymet conversion and Priestley–Taylor PET used in the study."""
import numpy as np
import pandas as pd

VARIABLES = ['total_precipitation_sum', 'surface_net_solar_radiation_mean',
             'temperature_2m_max', 'temperature_2m_min', 'dewpoint_temperature_2m_mean',
             'potential_evaporation_sum_FAO_PENMAN_MONTEITH']


def derive_daymet(frame, latitude, elevation, *, include_dewpoint=True):
    tmin = frame['tmin(C)'].to_numpy(float)
    tmax = frame['tmax(C)'].to_numpy(float)
    vp = frame['vp(Pa)'].to_numpy(float)
    # Daymet documentation: srad is mean during the daylight period.
    rs_w = frame['srad(W/m2)'].to_numpy(float) * frame['dayl(s)'].to_numpy(float) / 86400
    rs = rs_w * 0.0864
    doy = frame.index.dayofyear.to_numpy()
    phi = np.deg2rad(latitude)
    dec = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    omega = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    ra = (24 * 60 / np.pi) * 0.082 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365)) * (
        omega * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(omega))
    rso = (0.75 + 2e-5 * elevation) * ra
    rns = 0.77 * rs
    rnl = 4.903e-9 * ((tmax + 273.16)**4 + (tmin + 273.16)**4) / 2 * (
        0.34 - 0.14 * np.sqrt(vp / 1000)) * (1.35 * np.clip(rs / rso, 0.3, 1) - 0.35)
    mean_t = (tmax + tmin) / 2
    delta = 4098 * 0.6108 * np.exp(17.27 * mean_t / (mean_t + 237.3)) / (mean_t + 237.3)**2
    gamma = 0.000665 * 101.3 * ((293 - 0.0065 * elevation) / 293)**5.26
    pet = np.maximum(1.26 * delta / (delta + gamma) * (rns - rnl) / 2.45, 0)
    # The first-wave native interface uses vapour pressure directly. Zero
    # vapour pressure is valid for PT, but has no finite dewpoint inversion.
    # Preserve the old six-variable interface unless explicitly opted out.
    if not include_dewpoint:
        values = [frame['prcp(mm/day)'].to_numpy(), 0.77 * rs_w, tmax, tmin, pet]
        if (vp < 0).any() or not all(np.isfinite(x).all() for x in values):
            raise ValueError('Invalid Daymet input or derived PT value')
        return pd.DataFrame(dict(zip(VARIABLES[:4]+[VARIABLES[-1]], values)), index=frame.index)
    log_vp = np.log(vp / 610.8)
    dew = 237.3 * log_vp / (17.27 - log_vp)
    values = [frame['prcp(mm/day)'].to_numpy(), 0.77 * rs_w, tmax, tmin, dew, pet]
    if not all(np.isfinite(x).all() for x in values): raise ValueError('Non-finite derived input')
    if (vp <= 0).any(): raise ValueError('Invalid Daymet vapour pressure')
    return pd.DataFrame(dict(zip(VARIABLES, values)), index=frame.index)
