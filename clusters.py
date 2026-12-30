"""Newtonian, MOND and visible masses of the HIFLUGCS galaxy clusters.

The gas density follows a single or a double beta model and the gas is in
hydrostatic equilibrium, as in Combes, PNAS 123, e2630246123 (2026), called
"the article" below.

Units: kpc, km/s, solar masses and keV. Electron densities are in cm^-3.
"""

import csv
from dataclasses import dataclass
from math import gamma, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

DATA = Path(__file__).resolve().parent / "data"

# Constants
G = 4.30091e-6                       # kpc (km/s)^2 / Msun
C_LIGHT = 299792.458                 # km/s
KPC_M = 3.0856776e19                 # m
KPC_CM = 3.0856776e21                # cm
MSUN_G = 1.98847e33                  # g
M_PROTON_G = 1.672622e-24            # g
KEV_J = 1.602177e-16                 # J
A0 = 1.2e-10 * KPC_M / 1e6           # MOND acceleration, (km/s)^2 / kpc
MU = 0.61                            # mean molecular weight of the gas
CS2 = KEV_J / (MU * M_PROTON_G * 1e-3) / 1e6     # k T / (mu m_p) for 1 keV
MU_E = MU * 2.3 / 1.2                # gas mass per electron in units of m_p
                                     # (n_e = 1.2 n_H and n_ion = 1.1 n_H)
DENSITY = M_PROTON_G * KPC_CM**3 / MSUN_G        # m_p cm^-3 in Msun / kpc^3

R_MIN = 20.0                         # innermost radius plotted in the article
R_FACTOR = 24.0                      # radius inside which the Newtonian mass plotted there
                                     # for cool-core clusters has a factor r / R_FACTOR


# ---------------------------------------------------------------- catalog

def read_catalog():
    """Catalog of Chen et al. (2007), computed for H0 = 50, Omega_m = 1."""
    clusters = {}
    with open(DATA / "hiflugcs.csv", newline="") as f:
        for row in csv.DictReader(f):
            v = {k: float(x) for k, x in row.items() if k != "cluster" and x}
            c = dict(z=v["z"], T_h=v["T_h_keV"],
                     beta=v["beta"], r_c=v["r_c_kpc"],
                     n0=v["n_e0_1e-2_cm-3"] * 1e-2, mdot=v["Mdot_Msun_per_yr"],
                     M500=v["M500_1e14_Msun"] * 1e14, R500=v["R500_Mpc"] * 1e3,
                     f_gas=v["f_gas"], M_gas=v["M_gas_1e13_Msun"] * 1e13)
            if "S01" in v:
                c["double"] = [(v["S01"], v["beta1"], v["r_c1_kpc"]),
                               (v["S02"], v["beta2"], v["r_c2_kpc"])]
            clusters[row["cluster"]] = c
    return clusters


# Inputs of four clusters for which the published points require values that
# differ from the catalog.
ARTICLE_INPUTS = {"2A0335": dict(beta=0.615), "A1736": dict(beta=0.642),
                  "A0119": dict(n0=0.0010), "M49": dict(beta=0.542, r_c=15.5)}


# ---------------------------------------------------------------- distances

def distance_catalog(z, H0=50.0):
    """Angular-diameter distance (Mpc) for Omega_m = 1, Omega_Lambda = 0."""
    return 2 * C_LIGHT / H0 * (1 - 1 / sqrt(1 + z)) / (1 + z)


def distance_flat(z, H0, omega_m=0.3):
    """Angular-diameter distance (Mpc) for a flat universe with Lambda."""
    integral = quad(lambda x: 1 / sqrt(omega_m * (1 + x)**3 + 1 - omega_m), 0, z)[0]
    return C_LIGHT / H0 * integral / (1 + z)


def hubble2_flat(z, H0, omega_m=0.3):
    return H0**2 * (omega_m * (1 + z)**3 + 1 - omega_m)


# --------------------------------------------------------- MOND interpolation

def gbar_rar(x):
    """g_bar/a0 for g_obs/a0 = x from the radial acceleration relation."""
    x = np.asarray(x, float)
    s = np.maximum(np.where(x > 1, np.sqrt(x), x), 1e-12)      # s = sqrt(g_bar/a0)
    for _ in range(100):
        q = -np.expm1(-s)
        step = (s * s / q - x) * q**2 / (2 * s * q - s * s * np.exp(-s))
        new = np.maximum(s - step, 0.1 * s)
        done = np.all(np.abs(new - s) <= 1e-13 * new)
        s = new
        if done:
            break
    return s * s


def gbar_standard(x):
    """mu(x) = x / sqrt(1 + x^2)."""
    return x * x / np.sqrt(1 + x * x)


# --------------------------------------------------------------- gas density

def gas_components(c, projection):
    """List of (n_i, beta_i, r_ci) with n_e^2 = sum n_i^2 [1+(r/r_ci)^2]^(-3 beta_i).

    The surface brightness amplitude of a beta model is
        S_0i  proportional to  n_i^2 r_ci Gamma(3 beta_i - 1/2) / Gamma(3 beta_i).
    With projection=False, n_i^2 is taken as proportional to S_0i.
    """
    if "double" not in c:
        return [(c["n0"], c["beta"], c["r_c"])]
    w = [s * gamma(3 * b) / gamma(3 * b - 0.5) / rc if projection else s
         for s, b, rc in c["double"]]
    return [(c["n0"] * sqrt(wi / sum(w)), b, rc)
            for wi, (_, b, rc) in zip(w, c["double"])]


def electron_density(r, comps):
    return np.sqrt(sum(n**2 * (1 + (r / rc)**2)**(-3 * b) for n, b, rc in comps))


def density_slope(r, comps):
    """-d ln n / d ln r."""
    num = den = 0
    for n, b, rc in comps:
        a = 1 + (r / rc)**2
        t = n**2 * a**(-3 * b)
        num = num + t * 3 * b * (r / rc)**2 / a
        den = den + t
    return num / den


def gas_mass(r, comps, weight=MU_E):
    """Gas mass inside r, with density weight * m_p * n_e."""
    r = np.atleast_1d(np.asarray(r, float))
    x = np.logspace(-3, np.log10(r.max()), 6000)
    f = 4 * pi * weight * DENSITY * electron_density(x, comps) * x**3
    m = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(np.log(x)))])
    return np.interp(r, x, m + f[0] / 3)


# -------------------------------------------------------------------- masses

def isothermal_mass(r, comps, T):
    """Hydrostatic mass inside r of an isothermal gas."""
    return CS2 * T * r / G * density_slope(r, comps)


def mass_with_temperature_rise(r, comps, end, center=0.8):
    """Newtonian over isothermal mass from Eq. 7 of the article.

    The temperature is the one described there, which rises linearly from
    center * T_h at r = 0 to T_h at r = end. If t = T / T_h, Eq. 7 gives
        M / M_isothermal = t - (dt / d ln r) / (-d ln n / d ln r).
    Where -d ln n / d ln r < 1, this is lower than center for any value of end.
    """
    t = center + (1 - center) * r / end
    return np.where(r < end, t - (1 - center) * r / end / density_slope(r, comps), 1)


def stellar_fraction(M500):
    """Equation 10 of the article (stellar mass / M500 at R500)."""
    return 0.05 * (M500 / 5e13)**-0.37


def central_galaxy_mass(M500):
    """Equation 11 of the article (central galaxy and intracluster light)."""
    return 10**(0.37 * np.log10(M500 / 2e14) + 11.92)


@dataclass(frozen=True)
class Analysis:
    """Choices of one version of the calculation.

    The defaults reproduce the figures of the article.
    """
    H0: float = 50.0             # 50: catalog values; other: flat universe, Omega_m = 0.3
    projection: bool = False     # projection factors in the amplitudes of the double models
    stars_of_total: bool = False # stellar fraction times M500 (True) or gas mass (False)
    inner_factor: bool = True    # Newtonian mass times r / 24 kpc inside 24 kpc if Mdot > 0
    article_inputs: bool = True  # inputs of ARTICLE_INPUTS instead of the catalog ones
    a0: float = 3500.0           # (km/s)^2 / kpc; 1.2e-10 m/s^2 is 3703
    mass_factor: float = 0.975   # normalization of the hydrostatic mass
    gas_weight: float = 1.10     # gas mass per electron in units of m_p
    interpolation: str = "rar"   # "rar" or "standard"
    fixed_angle: bool = False    # new H0: end at the angular size of the catalog R500
    central_galaxy: bool = True  # include Eq. 11 in the visible mass


PUBLISHED = Analysis()


def corrected(H0):
    return Analysis(H0=H0, projection=True, stars_of_total=True, inner_factor=False,
                    article_inputs=False, a0=A0, mass_factor=1.0, gas_weight=MU_E)


def rescale(c, comps, H0, fixed_angle=False):
    """Gas model for a new H0 at fixed angles and temperature, and the new R500.

    R500 is the radius where the mean density is 500 times the critical density of
    the new cosmology. With fixed_angle, it is the converted radius of the catalog.
    """
    if H0 == 50.0:
        return comps, c["R500"]
    s = distance_flat(c["z"], H0) / distance_catalog(c["z"])
    comps = [(n / sqrt(s), b, rc * s) for n, b, rc in comps]
    if fixed_angle:
        return comps, c["R500"] * s
    rho500 = 500 * 3 * hubble2_flat(c["z"], H0) * 1e-6 / (8 * pi * G)
    excess = lambda t: np.log(isothermal_mass(np.exp(t), comps, c["T_h"])
                              / (4 * pi / 3 * rho500 * np.exp(3 * t)))
    return comps, np.exp(brentq(excess, np.log(50), np.log(8000)))


def evaluate(name, c, analysis, n=80):
    """Mass profiles on n logarithmic steps from 20 kpc to R500."""
    a = analysis
    if a.article_inputs:
        c = {**c, **ARTICLE_INPUTS.get(name, {})}
    comps, R500 = rescale(c, gas_components(c, a.projection), a.H0, a.fixed_angle)
    r = np.logspace(np.log10(R_MIN), np.log10(R500), n + 1)[1:]

    newton = a.mass_factor * isothermal_mass(r, comps, c["T_h"])
    M500 = c["M500"] if a.H0 == 50.0 else newton[-1]
    shape = newton / newton[-1]
    if a.inner_factor and c["mdot"] > 0:
        newton = newton * np.minimum(r / R_FACTOR, 1)
    inverse = gbar_rar if a.interpolation == "rar" else gbar_standard
    mond = r**2 * a.a0 / G * inverse(G * newton / r**2 / a.a0)

    gas = gas_mass(r, comps, a.gas_weight)
    stars = stellar_fraction(M500) * (M500 * shape if a.stars_of_total else gas)
    r_h = 0.05 * R500 / (1 + sqrt(2))          # half-mass radius of 0.05 R500
    visible = gas + stars
    if a.central_galaxy:
        visible = visible + central_galaxy_mass(M500) * (r / (r + r_h))**2
    return dict(r=r, R500=R500, T_h=c["T_h"], newton=newton, mond=mond, gas=gas,
                visible=visible, missing=mond - visible)


def evaluate_all(catalog, analysis):
    return {name: evaluate(name, c, analysis) for name, c in catalog.items()}


# ------------------------------------------------------------- published data

def read_published_points():
    """log10 of the masses (Msun) plotted in Fig. 3 of the article."""
    with open(DATA / "published_fig3.csv", newline="") as f:
        return {row["cluster"]: {k: float(x) for k, x in row.items() if k != "cluster" and x}
                for row in csv.DictReader(f)}


def read_published_curves():
    """Profiles of Fig. 2 and Figs. S1 to S17 of the article.

    For each cluster, a dictionary with the radius (kpc), the Newtonian, visible
    and missing masses (Msun) and the density of the missing mass (Msun/kpc^3).
    Values outside the frame of the panel are nan.
    """
    rows = {}
    with open(DATA / "published_curves.csv", newline="") as f:
        for row in csv.DictReader(f):
            name = row.pop("cluster")
            del row["figure"]
            rows.setdefault(name, []).append({k: float(v or "nan") for k, v in row.items()})
    return {name: {k: np.array([r[k] for r in profile]) for k in profile[0]}
            for name, profile in rows.items()}
