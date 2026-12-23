# -*- coding: utf-8 -*-
"""
Thermal history of the early Universe.

Number densities, effective degrees of freedom, neutrino-to-photon
temperature ratio, the QCD transition and a Goldstone boson extension.
All energy- and entropy-density integrals use one general routine
(species_dof), which is also checked against Simpson's rule at the end.

@author: aer1g24
"""

import numpy as np                         
from scipy.special import expit            # Stable logistic function for Fermi-Dirac occupation
from scipy.integrate import quad           # Numerical integration
from scipy.optimize import brentq          # Root finding
from matplotlib import pyplot as plt       # Plotting


# To match Latex
plt.rcParams.update({
    "font.size": 15,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",})


# Constants

hbarc = 0.19733e-15                        # hbar*c in GeV m
hbarc_units = hbarc * 1e9                  # hbar*c in eV m
k_B = 8.617e-5                             # Boltzmann constant in eV K^-1
T_0 = 2.7255                               # Present-day CMB temperature in K

g_gamma = 2                                # Photon polarisation degeneracy
g_e = 2                                    # Electron spin degeneracy
eta_B = 6.08e-10                           # Present-day baryon-to-photon ratio

m_e = 0.510999e6                           # Electron rest energy in eV
m_mu = 105.6583755e6                       # Muon rest energy in eV
m_pi_charged = 139.57039e6                 # Charged pion rest energy in eV (PDG)
m_pi_neutral = 134.9768e6                  # Neutral pion rest energy in eV (PDG)

m_up = 2.16e6                              # Up quark mass in eV (PDG)
m_down = 4.70e6                            # Down quark mass in eV (PDG)
m_strange = 93.5e6                         # Strange quark mass in eV (PDG)
g_gluon = 16                               # 8 colours x 2 polarisations
g_quark = 12                               # 2 (q, anti-q) x 3 colours x 2 spins

T_nu_dec = 1e6 / k_B                       # Neutrino decoupling temperature (1 MeV) in K
T_c = 155e6 / k_B                          # QCD pseudo-critical temperature (HotQCD 2014) in K
T_G_dec = 1e9 / k_B                        # Goldstone decoupling, muons fully relativistic (Weinberg's setup)
N_eff_SM = 3.044                           # Standard Model N_eff (Bennett et al. 2021)
N_eff_planck = 3.52                        # Planck 2013 eq. 77 (Planck+WP+highL+H0+BAO)
N_eff_planck_base = 3.046                  # standard N_eff used by Planck 2013
dN_target = N_eff_planck - N_eff_planck_base   # = 0.474


# present day photons

def photon_number_density(T=T_0):
    """
    Calculate the photon number density.

    Parameters
    ----------
    T : float or ndarray, optional
        Photon temperature in Kelvin. Default is T_0.

    Returns
    -------
    float or ndarray
        Photon number density in m^-3.
    """

    def F1(x):
        """Return the Bose-Einstein number-density integrand."""
        return x**2 / (np.exp(x) - 1)

    I1 = quad(F1, 0, 100)[0]                # Dimensionless photon integral
    T_energy = k_B * T                      # Convert temperature from K to eV
    return (g_gamma * I1 / (2 * np.pi**2)) * (T_energy / hbarc_units)**3


def photon_energy_density(T=T_0):
    """
    Calculate the photon energy density.

    Parameters
    ----------
    T : float or ndarray, optional
        Photon temperature in Kelvin. Default is T_0.

    Returns
    -------
    float or ndarray
        Photon energy density in eV m^-3.
    """

    def F2(x):
        """Return the Bose-Einstein energy-density integrand."""
        return x**3 / (np.exp(x) - 1)

    I2 = quad(F2, 0, 100)[0]
    T_energy = k_B * T
    return (g_gamma * I2 / (2 * np.pi**2)) * T_energy * (T_energy / hbarc_units)**3




# electron and positron number densities

def zero_asym_electron_dens(T):
    """
    Calculate the electron number density at zero asymmetry (mu = 0).

    Parameters
    ----------
    T : ndarray
        Photon temperatures in Kelvin.

    Returns
    -------
    ndarray
        Zero-asymmetry electron number density n_e^0 in m^-3.
    """

    T_energy = k_B * T
    x = m_e / T_energy                      # m_e/(k_B T)

    def F1(y, xi):
        """Return the zero-asymmetry Fermi-Dirac number-density integrand."""
        E_over_T = np.sqrt(y**2 + xi**2)
        return y**2 * expit(-E_over_T)      # y^2/(exp(E/T) + 1), stable

    I1 = np.array([quad(F1, 0, 100, args=(xi,))[0] for xi in x])
    return (g_e / (2 * np.pi**2)) * I1 * (T_energy / hbarc_units)**3


def proton_dens(T):
    """Proton number density in m^-3 from n_p = eta_B * n_gamma (T in K)."""
    return eta_B * photon_number_density(T)


def electron_dens_approx(T):
    """
    Calculate the electron number density from charge neutrality,
    using the factorisation n_e+/- = exp(-/+ mu/T) n_e^0.

    Parameters
    ----------
    T : ndarray
        Photon temperatures in Kelvin.

    Returns
    -------
    ndarray
        Electron number density in m^-3.
    """
    ne0_asym = zero_asym_electron_dens(T)
    np_dens = proton_dens(T)
    return np_dens / 2 + np.sqrt(np_dens**2 / 4 + ne0_asym**2)


def positron_dens_approx(T):
    """
    Calculate the positron number density from charge neutrality

    Parameters
    ----------
    T : ndarray
        Photon temperatures in Kelvin.

    Returns
    -------
    ndarray
        Positron number density in m^-3.
    """
    ne0_asym = zero_asym_electron_dens(T)
    np_dens = proton_dens(T)
    return -np_dens / 2 + np.sqrt(np_dens**2 / 4 + ne0_asym**2)


def chemical_potential_approx(T):
    """
    Calculate the dimensionless electron chemical potential from
    the factorisation n_e- = exp(mu/T) n_e^0.

    Parameters
    ----------
    T : ndarray
        Photon temperatures in Kelvin.

    Returns
    -------
    ndarray
        Dimensionless chemical potential mu_e/(k_B T).
    """
    return np.log(electron_dens_approx(T) / zero_asym_electron_dens(T))


def fermi_dirac_densities(T, xi):
    """
    Calculate the electron and positron number densities from the
    full Fermi-Dirac distributions, without approximation.

    Parameters
    ----------
    T : float
        Photon temperature in Kelvin.
    xi : float
        Dimensionless electron chemical potential mu_e/(k_B T).

    Returns
    -------
    ne_minus : float
        Electron number density in m^-3.
    ne_plus : float
        Positron number density in m^-3.
    """

    T_energy = k_B * T
    x = m_e / T_energy

    def electron_integrand(y):
        """Return the electron Fermi-Dirac number-density integrand."""
        return y**2 * expit(xi - np.sqrt(y**2 + x**2))

    def positron_integrand(y):
        """Return the positron Fermi-Dirac number-density integrand."""
        return y**2 * expit(-xi - np.sqrt(y**2 + x**2))

    A = (g_e / (2 * np.pi**2)) * (T_energy / hbarc_units)**3
    return A * quad(electron_integrand, 0, 100)[0], A * quad(positron_integrand, 0, 100)[0]


def chemical_potential_full(T):
    """
    Solve charge neutrality, n_e- - n_e+ = n_p, for the electron
    chemical potential using the full Fermi-Dirac densities.

    Parameters
    ----------
    T : float
        Photon temperature in Kelvin.

    Returns
    -------
    float
        Dimensionless chemical potential mu_e/(k_B T).
    """

    def neutrality_equation(xi):
        """Return the charge-neutrality residual for a given xi."""
        ne_minus_i, ne_plus_i = fermi_dirac_densities(T, xi)
        return ne_minus_i - ne_plus_i - proton_dens(T)

    return brentq(neutrality_equation, 0, 100)


# Approximate solution on a fine grid
x_nd = np.logspace(-1, 2, 200)              # m_e/(k_B T) from 0.1 to 100
T_nd = m_e / (k_B * x_nd)

ny = photon_number_density(T_nd)
ne0_asym = zero_asym_electron_dens(T_nd)
ne_minus = electron_dens_approx(T_nd)
ne_plus = positron_dens_approx(T_nd)
mu_over_T_approx = chemical_potential_approx(T_nd)

# Full solution on a coarser grid
x_test = np.logspace(-1, 2, 100)
T_test = m_e / (k_B * x_test)

xi_full = []
ne_minus_full = []
ne_plus_full = []

for temperature in T_test:
    xi = chemical_potential_full(temperature)
    ne_minus_i, ne_plus_i = fermi_dirac_densities(temperature, xi)
    xi_full.append(xi)
    ne_minus_full.append(ne_minus_i)
    ne_plus_full.append(ne_plus_i)

xi_full = np.array(xi_full)
ne_minus_full = np.array(ne_minus_full)
ne_plus_full = np.array(ne_plus_full)

# TESTS: factorisation approximation against the full solution
xi_approx = chemical_potential_approx(T_test)
ne_minus_approx = electron_dens_approx(T_test)

density_error = np.abs(ne_minus_approx - ne_minus_full) / ne_minus_full


mu_rel_error = np.abs(xi_approx - xi_full) / xi_full

print("Section 2.7: factorisation test (approximation vs full Fermi-Dirac solution)")
print(f"Electron density: mean relative error = {np.mean(density_error):.1e}, max = {np.max(density_error):.1e}")
print(f"mu/T: max relative error = {np.max(mu_rel_error):.1%} at m_e/T = {x_test[np.argmax(mu_rel_error)]:.2f}")
print('')

# FIGURE 1: number densities and chemical potential
step = 5                                    # Plot every 5th full-solution point as a marker

fig, ax = plt.subplots(2, 1, figsize=(8, 10), sharex=True)

ax[0].plot(x_nd, ne_minus / ny, color="tab:blue", label=r"$n_{e^-}/n_\gamma$")
ax[0].plot(x_nd, ne_plus / ny, color="tab:orange", linestyle="--", label=r"$n_{e^+}/n_\gamma$")
ax[0].plot(x_nd, ne0_asym / ny, color="tab:green", linestyle=":", label=r"$n_e^0/n_\gamma$")
ax[0].axhline(0.75, color="grey", linestyle=":", linewidth=1)
ax[0].axhline(eta_B, color="grey", linestyle="-.", linewidth=1)
ax[0].text(0.12, 0.75 * 1.8, r"$3/4$", color="grey")
ax[0].text(2, eta_B * 2.5, r"$\eta_B$", color="grey")
ax[0].set_yscale("log")
ax[0].set_ylim(1e-12, 1e1)
ax[0].set_ylabel(r"$n/n_\gamma$")
ax[0].legend(loc="lower left")

ax[1].plot(x_nd, mu_over_T_approx, color="tab:blue", label="Approximation")
ax[1].plot(x_test[::step], xi_full[::step], "o", color="tab:blue", markersize=4, label="Full solution")
ax[1].plot(x_nd, x_nd, color="grey", linestyle="--", linewidth=1, label=r"$\mu_{e^-} = m_e$")
ax[1].set_yscale("log")
ax[1].set_ylabel(r"$\mu_{e^-}/T$")
ax[1].legend(loc="upper left")

for axis in ax:
    axis.axvline(1, color="black", linestyle="--", linewidth=1)       # m_e = k_B T
    axis.set_xscale("log")
    axis.set_xlim(0.1, 100)
    axis.tick_params(axis="y", which="both", left=True, right=True)

ax[1].set_xlabel(r"$m_e/T$")
plt.tight_layout()
plt.show()


# degrees of freedom functions

def quantum_integrand(z, fermion=True, entropy=True):
    """
    Build the dimensionless energy- or entropy-density integrand
    for a species with z = m/(k_B T).

    Parameters
    ----------
    z : float
        Dimensionless mass m/(k_B T).
    fermion : bool, optional
        True for Fermi-Dirac, False for Bose-Einstein statistics.
    entropy : bool, optional
        True for the entropy integrand (energy + pressure terms),
        False for the energy integrand.

    Returns
    -------
    callable
        Integrand as a function of x = p/(k_B T).
    """

    def integrand(x):
        """Return the integrand at x = p/(k_B T)."""
        E_over_T = np.sqrt(x**2 + z**2)                       # Dimensionless energy E/(k_B T)

        if entropy:
            numerator = x**2 * E_over_T + x**4 / (3 * E_over_T)   # Energy + pressure terms
        else:
            numerator = x**2 * E_over_T                           # Energy term only

        if fermion:
            occupation = expit(-E_over_T)                              # 1/(exp(E/T) + 1), stable
        else:
            occupation = np.exp(-E_over_T) / (1 - np.exp(-E_over_T))   # 1/(exp(E/T) - 1), no overflow

        return numerator * occupation

    return integrand


def species_dof(T, m, fermion=True, entropy=True):
    """
    Calculate the energy- or entropy-density degrees of freedom per
    internal degree of freedom of a species, normalised to 1 when the
    species is relativistic. The factor 7/8 for fermions is applied
    separately in the totals.

    Parameters
    ----------
    T : float
        Photon temperature in Kelvin.
    m : float
        Rest energy of the species in eV.
    fermion : bool, optional
        True for Fermi-Dirac, False for Bose-Einstein statistics.
    entropy : bool, optional
        True for entropy density, False for energy density.

    Returns
    -------
    float
        Degrees of freedom per internal degree of freedom.
    """

    z = m / (k_B * T)                                         # Dimensionless m/(k_B T)

    I1, error = quad(quantum_integrand(z, fermion, entropy), 0, np.inf)

    A = 45 / (4 * np.pi**4) if entropy else 15 / np.pi**4     # One relativistic boson gives 1

    if fermion:
        A *= 8/7                                              # One relativistic fermion also gives 1

    return A * I1


# Species-specific versions

def electron_entropy_dof(T):
    """Entropy-density dof of electrons per spin state at temperature T (K)."""
    return species_dof(T, m_e, fermion=True, entropy=True)


def electron_energy_dof(T):
    """Energy-density dof of electrons per spin state at temperature T (K)."""
    return species_dof(T, m_e, fermion=True, entropy=False)


def muon_entropy_dof(T):
    """Entropy-density dof of muons per spin state at temperature T (K)."""
    return species_dof(T, m_mu, fermion=True, entropy=True)


def muon_energy_dof(T):
    """Energy-density dof of muons per spin state at temperature T (K)."""
    return species_dof(T, m_mu, fermion=True, entropy=False)


def fermion_entropy_dof(T, m):
    """Entropy-density dof per internal dof of a fermion of rest energy m (eV) at T (K)."""
    return species_dof(T, m, fermion=True, entropy=True)


def fermion_energy_dof(T, m):
    """Energy-density dof per internal dof of a fermion of rest energy m (eV) at T (K)."""
    return species_dof(T, m, fermion=True, entropy=False)


def boson_entropy_dof(T, m):
    """Entropy-density dof per internal dof of a boson of rest energy m (eV) at T (K)."""
    return species_dof(T, m, fermion=False, entropy=True)


def boson_energy_dof(T, m):
    """Energy-density dof per internal dof of a boson of rest energy m (eV) at T (K)."""
    return species_dof(T, m, fermion=False, entropy=False)


# Photons, electrons, positrons and neutrinos

def photon_electron_entropy_dof(T):
    """Entropy-density dof of the photon-electron-positron plasma at T (K)."""
    return g_gamma + (7/8) * 4 * electron_entropy_dof(T)


def neutrino_photon_temperature_ratio(T):
    """
    Calculate the neutrino-to-photon temperature ratio, assuming the
    neutrinos decouple before electron-positron annihilation begins
    (g_s = 11/2 at decoupling).

    Parameters
    ----------
    T : float
        Photon temperature in Kelvin.

    Returns
    -------
    float
        Temperature ratio T_nu/T.
    """
    return ((2/11) * photon_electron_entropy_dof(T))**(1/3)


def aT_ratio(T):
    """Return (aT)/(aT)_0 from entropy conservation of the photon-electron-positron plasma."""
    return (2 / photon_electron_entropy_dof(T))**(1/3)


def total_energy_dof(T):
    """Total g_epsilon of photons, e+e- and three neutrino species at T (K)."""
    return (g_gamma + (7/8) * 4 * electron_energy_dof(T) + (7/8) * 6 * neutrino_photon_temperature_ratio(T)**4)


def total_entropy_dof(T):
    """Total g_s of photons, e+e- and three neutrino species at T (K)."""
    return (g_gamma + (7/8) * 4 * electron_entropy_dof(T) + (7/8) * 6 * neutrino_photon_temperature_ratio(T)**3)


x_core = np.logspace(-1.5, 1.5, 300)
T_core = m_e / (k_B * x_core)

ge_total = np.array([total_energy_dof(t) for t in T_core])
gs_total = np.array([total_entropy_dof(t) for t in T_core])
gs_gamma_e_values = np.array([photon_electron_entropy_dof(t) for t in T_core])

# TESTS: analytic limits of the core model
T_high = m_e / (k_B * 1e-3)                 # m_e/(k_B T) = 0.001
T_low = m_e / (k_B * 1e3)                   # m_e/(k_B T) = 1000

g_high = 2 + (7/8) * 4 + (7/8) * 6          # 10.75
ge_low = 2 + (7/8) * 6 * (4/11)**(4/3)      # 3.3626
gs_low = 2 + (7/8) * 6 * (4/11)             # 3.9091

print("Results: core model limits (gamma + e+e- + 3 nu)")
print(f"High-T g_eps = {total_energy_dof(T_high):.4f}  (analytic {g_high:.4f})")
print(f"High-T g_s   = {total_entropy_dof(T_high):.4f}  (analytic {g_high:.4f})")
print(f"Low-T g_eps  = {total_energy_dof(T_low):.4f}  (analytic {ge_low:.4f})")
print(f"Low-T g_s    = {total_entropy_dof(T_low):.4f}  (analytic {gs_low:.4f})")
print(f"Low-T T_nu/T = {neutrino_photon_temperature_ratio(T_low):.4f}  (analytic {(4/11)**(1/3):.4f})")
print('')

# FIGURE 2: electron dof, neutrino-to-photon ratio and aT

x_dof = np.logspace(-1, 1, 300)
T_dof = m_e / (k_B * x_dof)

gse_values = np.array([electron_entropy_dof(t) for t in T_dof])
gee_values = np.array([electron_energy_dof(t) for t in T_dof])
rnu_values = np.array([neutrino_photon_temperature_ratio(t) for t in T_dof])
aT_values = np.array([aT_ratio(t) for t in T_dof])

plt.figure(figsize=(8, 6))

plt.plot(x_dof, gse_values, label=r"$g_s^e$")
plt.plot(x_dof, gee_values, label=r"$g_\epsilon^e$")
plt.plot(x_dof, rnu_values, label=r"$T_\nu/T$")
plt.plot(x_dof, aT_values, label=r"$aT/(aT)_0$")
plt.axvline(1, color="black", linestyle="--", linewidth=1, label=r"$m_e/T=1$")

plt.xscale("log")
plt.xlabel(r"$m_e/T$")
plt.tick_params(axis="y", which="both", left=True, right=True, labelleft=True, labelright=True)
plt.xlim(x_dof[0], x_dof[-1])
plt.ylim(bottom=0)
plt.legend()
plt.tight_layout()
plt.show()


# FIGURE 3: core totals
plt.figure(figsize=(8, 6))

plt.plot(x_core, ge_total, label=r"$g_{\epsilon}^{\gamma+e^\pm+3\nu}$")
plt.plot(x_core, gs_total, label=r"$g_{s}^{\gamma+e^\pm+3\nu}$")
plt.plot(x_core, gs_gamma_e_values, label=r"$g_{s}^{\gamma+e^\pm}$")
plt.axvline(1, color="black", linestyle="--", linewidth=1, label=r"$m_e/T=1$")

plt.xscale("log")
plt.xlabel(r"$m_e/T$")
plt.ylabel("Effective degrees of freedom")
plt.tick_params(axis="y", which="both", left=True, right=True, labelleft=True, labelright=True)
plt.xlim(0.05, 20)
plt.ylim(bottom=0)
plt.legend()
plt.tight_layout()
plt.show()

# Muons, pions and the QCD transition

def pion_dof(T, entropy=True):
    """
    Pion contribution to the degrees of freedom: pi+ and pi- (2) and
    pi0 (1), treated as bosons.

    Parameters
    ----------
    T : float
        Photon temperature in Kelvin.
    entropy : bool, optional
        True for entropy density, False for energy density.

    Returns
    -------
    float
        Pion degrees of freedom.
    """
    return (2 * species_dof(T, m_pi_charged, fermion=False, entropy=entropy)
            + species_dof(T, m_pi_neutral, fermion=False, entropy=entropy))


def pion_total_energy_dof(T):
    """Total g_epsilon below T_c: photons, e+e-, mu+mu-, neutrinos and pions."""
    return (g_gamma
            + (7/8) * 4 * (electron_energy_dof(T) + muon_energy_dof(T))
            + (7/8) * 6 * neutrino_photon_temperature_ratio(T)**4
            + pion_dof(T, entropy=False))


def pion_total_entropy_dof(T):
    """Total g_s below T_c: photons, e+e-, mu+mu-, neutrinos and pions."""
    return (g_gamma
            + (7/8) * 4 * (electron_entropy_dof(T) + muon_entropy_dof(T))
            + (7/8) * 6 * neutrino_photon_temperature_ratio(T)**3
            + pion_dof(T, entropy=True))


def qgp_total_energy_dof(T):
    """Total g_epsilon above T_c: photons, leptons, neutrinos, gluons and u, d, s quarks."""
    quarks = sum(fermion_energy_dof(T, m) for m in (m_up, m_down, m_strange))
    return (g_gamma
            + (7/8) * 4 * (electron_energy_dof(T) + muon_energy_dof(T))
            + (7/8) * 6                                   # Neutrinos coupled, r_nu = 1
            + g_gluon
            + (7/8) * g_quark * quarks)


def qgp_total_entropy_dof(T):
    """Total g_s above T_c: photons, leptons, neutrinos, gluons and u, d, s quarks."""
    quarks = sum(fermion_entropy_dof(T, m) for m in (m_up, m_down, m_strange))
    return (g_gamma
            + (7/8) * 4 * (electron_entropy_dof(T) + muon_entropy_dof(T))
            + (7/8) * 6
            + g_gluon
            + (7/8) * g_quark * quarks)


def qcd_total_energy_dof(T):
    """Total g_epsilon with an instantaneous QCD transition at T_c."""
    return qgp_total_energy_dof(T) if T >= T_c else pion_total_energy_dof(T)


def qcd_total_entropy_dof(T):
    """Total g_s with an instantaneous QCD transition at T_c."""
    return qgp_total_entropy_dof(T) if T >= T_c else pion_total_entropy_dof(T)


# Temperature range up to 1 GeV (charm quarks and tau leptons neglected)
x_qcd = np.logspace(np.log10(m_e / 1e9), 1, 400)
T_qcd = m_e / (k_B * x_qcd)

ge_step = np.array([qcd_total_energy_dof(t) for t in T_qcd])
gs_step = np.array([qcd_total_entropy_dof(t) for t in T_qcd])

g_qgp = 2 + (7/8) * (4 + 4 + 6) + g_gluon + (7/8) * 3 * g_quark   # 61.75
g_after_mu_pi = 2 + (7/8) * 4 + (7/8) * 6                          # 10.75

# TESTS
print("Results: muons, pions and the QCD transition")
print(f"g_s at 1 GeV (QGP) = {qcd_total_entropy_dof(1e9 / k_B):.2f}  (analytic {g_qgp:.2f})")
print(f"g_s just below T_c = {qcd_total_entropy_dof(0.999 * T_c):.2f}")
print(f"g_s at 10 MeV      = {qcd_total_entropy_dof(10e6 / k_B):.2f}  (analytic {g_after_mu_pi:.2f})")
print('')

# FIGURE 4: full history with the QCD transition (a) and zoom below T_c (b)
x_c = m_e / (k_B * T_c)                                   # QCD transition as m_e/(k_B T)

fig, ax = plt.subplots(2, 1, figsize=(8, 10))

# (a) Full range: QGP, QCD step, hadron gas and e+e- annihilation
ax[0].plot(x_qcd, ge_step, color="tab:blue", label=r"$g_\epsilon$")
ax[0].plot(x_qcd, gs_step, color="tab:orange", label=r"$g_s$")
ax[0].axvline(x_c, color="black", linestyle=":", linewidth=1, label=r"$T_c = 155$ MeV")
for value in [g_qgp, g_after_mu_pi]:
    ax[0].axhline(value, color="grey", linestyle="--", linewidth=0.8)
ax[0].set_xlim(x_qcd[0], 10)
ax[0].set_ylim(bottom=0)
ax[0].legend(loc="center right")

# (b) Zoom: below T_c only, where the muon and pion annihilations overlap
below_Tc = x_qcd >= x_c
ax[1].plot(x_qcd[below_Tc], ge_step[below_Tc], color="tab:blue", label=r"$g_\epsilon$")
ax[1].plot(x_qcd[below_Tc], gs_step[below_Tc], color="tab:orange", label=r"$g_s$")
ax[1].axhline(g_after_mu_pi, color="grey", linestyle="--", linewidth=0.8)
ax[1].set_xlim(x_c, 10)
ax[1].set_ylim(0, 18)
ax[1].legend(loc="upper right") 

for axis in ax:
    axis.set_xscale("log")
    axis.set_xlabel(r"$m_e/T$")
    axis.set_ylabel("Effective degrees of freedom")
    axis.tick_params(axis="y", which="both", left=True, right=True, labelleft=True, labelright=True)

plt.tight_layout()
plt.show()

# Goldstone boson extension


def strong_entropy_dof(T, include_pions=True):
    """
    Entropy-density degrees of freedom of the strongly interacting
    species: the QGP (gluons and u, d, s quarks) above T_c and,
    optionally, pions below T_c.

    Parameters
    ----------
    T : float
        Photon temperature in Kelvin.
    include_pions : bool, optional
        True to include the strong sector (QGP above T_c, pions below).

    Returns
    -------
    float
        Entropy-density degrees of freedom of the strong sector.
    """
    if not include_pions:
        return 0.0
    if T >= T_c:
        quarks = sum(fermion_entropy_dof(T, m) for m in (m_up, m_down, m_strange))
        return g_gluon + (7/8) * g_quark * quarks
    return pion_dof(T, entropy=True)


def heavy_entropy_dof(T, include_pions=True):
    """
    Entropy-density degrees of freedom of the species that annihilate
    before neutrino decoupling: muons and, optionally, the strong
    sector (QGP above T_c, pions below).

    Parameters
    ----------
    T : float
        Photon temperature in Kelvin.
    include_pions : bool, optional
        True to include the strong sector.

    Returns
    -------
    float
        Entropy-density degrees of freedom of the heavy species.
    """
    return (7/8) * 4 * muon_entropy_dof(T) + strong_entropy_dof(T, include_pions)


def coupled_entropy_dof(T, include_pions=True):
    """
    Entropy-density degrees of freedom of the plasma coupled to the
    neutrinos, with electrons and positrons treated as relativistic
    until neutrino decoupling (43/4 from the light species).

    Parameters
    ----------
    T : float
        Photon temperature in Kelvin.
    include_pions : bool, optional
        True to include pions.

    Returns
    -------
    float
        Coupled-plasma g_s.
    """
    return 43/4 + heavy_entropy_dof(T, include_pions)


def goldstone_photon_temperature_ratio(T, T_dec=T_G_dec, include_pions=True):
    """
    Calculate the Goldstone-to-photon temperature ratio. The Goldstone
    is in equilibrium above T_dec; below it, it misses the heating from
    muon (and pion) annihilation, then cools with the neutrinos.

    Parameters
    ----------
    T : float
        Photon temperature in Kelvin.
    T_dec : float, optional
        Goldstone decoupling temperature in Kelvin. Default is T_G_dec.
    include_pions : bool, optional
        True to include pions in the coupled plasma.

    Returns
    -------
    float
        Temperature ratio T_G/T.
    """
    if T >= T_dec:
        return 1.0
    gs_dec = coupled_entropy_dof(T_dec, include_pions)
    gs_now = coupled_entropy_dof(T, include_pions)
    return (gs_now / gs_dec)**(1/3) * neutrino_photon_temperature_ratio(T)


def goldstone_delta_N_eff(T_dec, include_pions=True):
    """
    Calculate the Goldstone contribution to N_eff for a given
    decoupling temperature, assuming it decouples before the neutrinos.

    Parameters
    ----------
    T_dec : float
        Goldstone decoupling temperature in Kelvin.
    include_pions : bool, optional
        True to include pions in the coupled plasma.

    Returns
    -------
    float
        Delta N_eff, or NaN if T_dec is below neutrino decoupling.
    """
    if T_dec < T_nu_dec:
        return np.nan
    gs_dec = coupled_entropy_dof(T_dec, include_pions)
    gs_nu_dec = coupled_entropy_dof(T_nu_dec, include_pions)
    return (4/7) * (gs_nu_dec / gs_dec)**(4/3)


def goldstone_residual(T, target):
    """Return Delta N_eff(T) - target; zero at the required decoupling temperature."""
    return goldstone_delta_N_eff(T) - target


# TESTS: reproduce Weinberg (2013), muons fully relativistic, no pions
r_G_low = goldstone_photon_temperature_ratio(T_low, include_pions=False)
r_nu_low = neutrino_photon_temperature_ratio(T_low)

delta_N_eff_goldstone = (4/7) * (r_G_low / r_nu_low)**4
dN_weinberg = (4/7) * (43/57)**(4/3)
# Required decoupling temperature for the Planck 2013 target (root-finding)
T_target_MeV = brentq(goldstone_residual, T_nu_dec, T_c, args=(dN_target,)) * k_B / 1e6

print("\Results: Goldstone boson Delta N_eff")
print(f"Weinberg's setup (no pions):  {delta_N_eff_goldstone:.4f}  (Weinberg {dN_weinberg:.4f})")
print(f"Decoupling at T_nu,dec:       {goldstone_delta_N_eff(T_nu_dec):.4f}  (maximum 4/7 = {4/7:.4f})")
print(f"Decoupling at T = m_mu:       {goldstone_delta_N_eff(m_mu / k_B):.3f}")
print(f"Decoupling just below T_c:    {goldstone_delta_N_eff(0.999 * T_c):.3f}")
print(f"Decoupling just above T_c:    {goldstone_delta_N_eff(1.001 * T_c):.3f}")
print(f"Decoupling at 1 GeV (QGP):    {goldstone_delta_N_eff(1e9 / k_B):.4f}  "
      f"(analytic {(4/7) * (43/4 / g_qgp)**(4/3):.4f})")
print(f"Required T_G,dec for Delta N_eff = {dN_target:.3f}: {T_target_MeV:.1f} MeV")
print('')

# FIGURE 5: Goldstone contribution to g_eps for three decoupling scenarios
T_G_target = T_target_MeV * 1e6 / k_B    # Planck 2013 target decoupling (from brentq)
T_G_late = 5e6 / k_B                     # Late decoupling, just before neutrinos

scenario_setup = [("Weinberg, no pions", T_G_dec, False, "tab:grey"),
                  (rf"$T_{{G,\rm dec}} \approx {T_target_MeV:.0f}$ MeV", T_G_target, True, "tab:blue"),
                  ("Late decoupling", T_G_late, True, "tab:red")]

x_goldstone = np.logspace(np.log10(m_e / (k_B * T_G_dec)) - 0.3, np.log10(30), 300)
T_goldstone = m_e / (k_B * x_goldstone)

plt.figure(figsize=(8, 6))

for name, T_dec_s, pions, colour in scenario_setup:
    dN = goldstone_delta_N_eff(T_dec_s, include_pions=pions)
    r_G = np.array([goldstone_photon_temperature_ratio(t, T_dec=T_dec_s, include_pions=pions)
                    for t in T_goldstone])
    plt.plot(x_goldstone, r_G**4, color=colour,
             label=name + rf": $\Delta N_{{\rm eff}} \approx {dN:.2f}$")

plt.axvline(m_e / (k_B * T_c), color="black", linestyle=":", linewidth=1)   # T = T_c
plt.axvline(1, color="black", linestyle="--", linewidth=1)                   # m_e = T

plt.xscale("log")
plt.xlabel(r"$m_e/T$")
plt.ylabel(r"$\Delta g_\epsilon$")
plt.tick_params(axis="y", which="both", left=True, right=True)
plt.xlim(x_goldstone[0], x_goldstone[-1])
plt.ylim(0, 1.05)
plt.legend()
plt.tight_layout()
plt.show()

# Numerical test : Simpsons rule against quad

def simpson(f, a, b, N):
    """
    Integrate a function using the composite Simpson's rule.

    Parameters
    ----------
    f : callable
        Function to integrate; must accept a NumPy array.
    a, b : float
        Lower and upper limits of integration.
    N : int
        Number of strips (must be even).

    Returns
    -------
    float
        Approximate value of the integral.

    Raises
    ------
    ValueError
        If N is odd.
    """
    if N % 2 != 0:
        raise ValueError("N must be even for Simpson's rule")
    h = (b - a) / N
    x = np.linspace(a, b, N + 1)
    y = f(x)
    return (h / 3) * (y[0] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2:-1:2]) + y[-1])


# Part 1: convergence rate on [0, 5] for the electron entropy integrand at z = 1
f_test = quantum_integrand(1.0, fermion=True, entropy=True)
a, b = 0, 5
I_ref, _ = quad(f_test, a, b, epsabs=1e-13, epsrel=1e-13)

N_values = 2**np.arange(2, 11)
h_values = (b - a) / N_values
S_values = np.array([simpson(f_test, a, b, N) for N in N_values])
errors = np.abs(S_values - I_ref)

print("Section 2.7: Simpson's rule convergence (fermion entropy integrand, z = 1, [0, 5])")
print(f"  {'N':>6s}{'h':>12s}{'error':>12s}{'error ratio':>14s}")
for i in range(1, len(N_values)):
    print(f"  {N_values[i]:>6d}{h_values[i]:>12.3e}{errors[i]:>12.2e}{errors[i - 1] / errors[i]:>14.2f}")
print('')

# Part 2: Simpson vs quad for every integrand type used in species_dof
print("Section 2.7: Simpson's rule vs quad for all 12 integrand types")
print(f"  {'Integrand':<18s}{'z':>6s}{'relative difference':>22s}")
differences = []
for fermion in [True, False]:
    for entropy in [True, False]:
        for z in [0.1, 1.0, 10.0]:
            f = quantum_integrand(z, fermion, entropy)
            I_quad, _ = quad(f, 0, np.inf)
            I_simp = simpson(f, 0, 60 + z, 4000)
            differences.append(abs(I_simp - I_quad) / I_quad)
            name = ("Fermion " if fermion else "Boson ") + ("entropy" if entropy else "energy")
            print(f"  {name:<18s}{z:>6.1f}{differences[-1]:>22.2e}")
print(f"  Range: {min(differences):.1e} to {max(differences):.1e}")

 
# FIGURE FOR THE PROJECT SUMMARY (not used in the report)
T_lay = np.logspace(13, 8, 500)                                   # temperature in kelvin, hot -> cool
g_lay = [qcd_total_energy_dof(t) for t in T_lay]

plt.figure(figsize=(8, 5))
plt.plot(T_lay, g_lay, linewidth=2.5)
plt.xscale("log")
plt.gca().invert_xaxis()                                          # hot (early) on the left
plt.xlabel("Temperature of the Universe (kelvin), cooling over time")
plt.ylabel("Effective number of particle species")
plt.ylim(0, 68)

plt.text(9e12, 64, "Quark-gluon soup")
plt.text(1.4e12, 40, "Quarks lock together into\nprotons, neutrons and pions")
plt.text(6e11, 18, "Muons and pions\ndisappear")
plt.text(6*10**9.2, 15, "Electrons and positrons\ndisappear")
plt.text(4*10**8.3, 6, "Only light\nand neutrinos")

plt.tight_layout()
plt.show()


















