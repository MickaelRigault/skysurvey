"""Core-collapse (CC) supernova classes.

The total CC rate evolves with redshift following `boyne_rate` (Boyne et al.
2026, rescaled to Perley et al. 2020 at z~0), and is shared among the CC
families with the fractions `CC_FRACTIONS` (Perley et al. 2020).

See the corresponding documentation page in "List of transient classes" for
more detail on those Transient classes.
"""

from functools import partial

import numpy as np

from .timeserie import MultiTemplateTSTransient
from ..source import get_sncosmo_sourcenames

# Total CC rate at z~0 observed by Perley+2020 (ZTF BTS, M<-14) | this assumes H0=70,
# see Transient._RATE_H0. Not used to draw any more (see boyne_rate), kept as reference.
CC_RATE = 1.01e5

# Rates and luminosity functions of the CC families (Perley et al. 2020, ZTF BTS):
# - CC_FRACTIONS, share of each family in the total CC rate: 1/Vmax rates of each family
#   (Perley+2020 Eq. 2) in the BTS sample of the paper (quality & purity cuts, peak
#   2018-06-01 to 2020-07-15, m<18.5); the single "Ib/c" is shared between Ib and Ic.
#   Fractions add up to 1. The total rate follows boyne_rate.
# - _MAGABS: Gaussian (loc, scale) such that, seen by a flux-limited survey, it gives the
#   observed BTS peak absolute magnitudes (mean M_obs, std sigma): scale = sigma and
#   loc = M_obs + 0.6 ln(10) sigma^2 (Malmquist bias) ; i.e., the luminosity function of
#   the population, not of the observed sample.
# - BTS peak magnitudes are observed g or r ones, without host extinction correction.
#   To put them on the skysurvey SNeIa magnitude scale (Bessell B), they are shifted by
#   -0.21 mag: the offset between the SNeIa observed in a m<18.5 skysurvey simulation
#   and the BTS SNe Ia (-19.32 vs. -19.11). With this, the SN Ia fraction of a m<18.5
#   sample is ~75%, as in Perley+2020 (74%, Table 1).
CC_FRACTIONS = {"SN II": 0.6732,    # 149 BTS SNe II (IIL & IIP)
                "SN IIn": 0.0394,   # 27 BTS SNe IIn
                "SN IIb": 0.0901,   # 15 BTS SNe IIb
                "SN Ib": 0.0913,    # 16 BTS SNe Ib (+ half of the Ib/c)
                "SN Ic": 0.0793,    # 27 BTS SNe Ic (+ half of the Ib/c)
                "SN Ic-BL": 0.0267, # 15 BTS SNe Ic-BL
                }

def boyne_rate(z, fraction=1., rescale=0.63, r0=1.58e5, alpha=2.85, **kwargs):
    """Get the core-collapse supernova volumetric rate as a function of redshift.

    Power law ``fraction * rescale * r0 * (1 + z)**alpha``. ``r0`` and
    ``alpha`` were fitted by Boyne et al. (2026, arXiv:2610.27328) on 2445
    photometrically classified core-collapse supernovae of the 5-year DES-SN
    survey, from z=0 to 1.3 (no turnover seen by z=1.3).

    By default, only the redshift evolution of Boyne et al. is used: the
    ``rescale=0.63`` factor (~1.01e5 / 1.58e5) makes the total rate at z~0
    match the observed local core-collapse rate of Perley et al. (2020,
    ZTF BTS, 1.01e5 Gpc-3 yr-1, see `CC_RATE`), on which the luminosity
    functions (``_MAGABS``) and relative rates (`CC_FRACTIONS`) of the
    core-collapse families are calibrated. The DES z=0 value (``r0``) is an
    extrapolation of the power law, higher than the local rate measured by
    Perley et al. Use ``rescale=1`` for the rate of Boyne et al. as published.

    Parameters
    ----------
    z : float or array_like
        Redshift.

    fraction : float, optional
        Share of the total core-collapse rate (e.g. one family, see
        `CC_FRACTIONS`). The default is 1 (all core-collapse SNe).

    rescale : float, optional
        Multiplicative factor applied to the rate of Boyne et al. The default
        is 0.63, which matches the Perley et al. (2020) total rate at z~0.

    r0 : float, optional
        Rate at z=0 of Boyne et al., in SNe per Gpc3 per year (for H0=70, as
        `Transient._RATE_H0`). The default is 1.58e5 ((1.58 +/- 0.17) e-4
        Mpc-3 yr-1).

    alpha : float, optional
        Power law index. The default is 2.85 (+/- 0.25).

    **kwargs
        Rate options skysurvey may pass to any rate function (e.g.
        ``flatten_ndim``), ignored.

    Returns
    -------
    float or numpy.ndarray
        Volumetric rate in SNe per Gpc3 per year (rest-frame).
    """
    return fraction * rescale * r0 * (1 + np.asarray(z))**alpha

# https://sncosmo.readthedocs.io/en/stable/source-list.html

class VincenziModels( object ):
    """Default parametrization for the Vincenzi et al. 2019 `TimeSeriesSources`.

    These templates are stored in `sncosmo` (reference:
    https://ui.adsabs.harvard.edu/abs/2019MNRAS.489.5802V).

    Attributes
    ----------
    _KIND : str or None, optional
        The specific supernova type (e.g., 'II', 'IIP', 'Ib'). Used to
        identify the corresponding ``v19-*-corr`` template in sncosmo.
        The default is None.

    _TEMPLATES : str, optional
        The template selection mode. For Vincenzi models, this is set to
        'complex' to handle the variety of templates associated with
        each supernova sub-type. The default is 'complex'.

    _RATE : float, optional
        The volumetric rate of the transient. Users should provide a rate
        (typically in units of :math:`Gpc^{-3} yr^{-1}`). The default is
        `np.nan`.
    """
    _KIND = None
    # takes the v19-*-corr corresponding to the given _KIND
    _TEMPLATES = "complex"
    # Rates and luminosity functions are given per class, see CC_FRACTIONS and boyne_rate above.
    _RATE = np.nan

    @property
    def template(self):
        """List of `sncosmo` source names for the Vincenzi 2019 models."""
        if not hasattr(self,"_template") or self._template is None:
            template_list = get_sncosmo_sourcenames(self._KIND,
                                                        startswith="v19",
                                                        endswith="corr") # all -corr models
            self.set_template(template_list)

        return self._template

class SnanaModels( VincenziModels ):
    """Same as `VincenziModels` but matching the SNANA naming in `sncosmo`."""

    @property
    def template(self):
        """List of `sncosmo` source names using the SNANA naming convention."""
        if not hasattr(self,"_template") or self._template is None:
            template_list = get_sncosmo_sourcenames(self._KIND,
                                                        startswith="snana",
                                                        endswith="") # all -corr models
            self.set_template(template_list)

        return self._template

# =============== #
#                 #
#   Type II       #
#                 #
# =============== #
## Info on _MAGABS
## Format:
## - Gaussian: (loc, scatter)
## - skewed Gaussian: (loc, scatter_low, scatter_high)


class SNeII( VincenziModels, MultiTemplateTSTransient ):
    r"""SNe II model from Vincenzi et al. 2019.

    This model combines IIL and IIP types.

    Attributes
    ----------
    _KIND : str, optional
        The transient type identifier. The default is ``"SN II"``.

    _RATE : callable, optional
        Volumetric rate, function of redshift: `boyne_rate` times 0.6732,
        the SN II fraction in the BTS sample of Perley et al. 2020
        (see `CC_FRACTIONS`).

    _MAGABS : tuple, optional
        The peak absolute magnitude distribution ``(mean, sigma)``.
        The default is ``(-16.59, 0.97)``, from the BTS sample of
        Perley et al. 2020 (see `CC_RATE`).
    """
    _KIND = "SN II"
    # partial: a new function, boyne_rate with its fraction fixed (rate(z) is then that of the family).
    # staticmethod: without it, a function stored as class attribute becomes a method
    # and self._RATE(z) would receive self as z.
    _RATE = staticmethod(partial(boyne_rate, fraction=CC_FRACTIONS["SN II"]))
    # _RATE = CC_RATE * 0.6732 # Perley+2020 (constant, default before v1.5)
    # _MAGABS = (-16.0, 1.3) # Table 1 of Vincenzi19
    _MAGABS = (-16.59, 0.97) # BTS (Perley+2020), see CC_RATE

class SNeIIn( VincenziModels, MultiTemplateTSTransient ):
    r"""SNe IIn model from Vincenzi et al. 2019.

    Attributes
    ----------
    _KIND : str, optional
        The transient type identifier. The default is ``"SN IIn"``.

    _RATE : callable, optional
        Volumetric rate, function of redshift: `boyne_rate` times 0.0394
        (see `CC_FRACTIONS`).

    _MAGABS : tuple, optional
        The peak absolute magnitude distribution ``(mean, sigma)``.
        The default is ``(-17.17, 1.14)``, from the BTS sample of
        Perley et al. 2020 (see `CC_RATE`).
    """
    _KIND = "SN IIn"
    # partial: a new function, boyne_rate with its fraction fixed (rate(z) is then that of the family).
    # staticmethod: without it, a function stored as class attribute becomes a method
    # and self._RATE(z) would receive self as z.
    _RATE = staticmethod(partial(boyne_rate, fraction=CC_FRACTIONS["SN IIn"]))
    # _RATE = CC_RATE * 0.0394 # Perley+2020 (constant, default before v1.5)
    #_MAGABS = (-17.7, 1.1) # Table 1 of Vincenzi19
    _MAGABS = (-17.17, 1.14) # BTS (Perley+2020), see CC_RATE

class SNeIIb( VincenziModels, MultiTemplateTSTransient ):
    r"""SNe IIb model from Vincenzi et al. 2019.

    Attributes
    ----------
    _KIND : str, optional
        The transient type identifier. The default is ``"SN IIb"``.

    _RATE : callable, optional
        Volumetric rate, function of redshift: `boyne_rate` times 0.0901
        (see `CC_FRACTIONS`).

    _MAGABS : tuple, optional
        The peak absolute magnitude distribution ``(mean, sigma)``.
        The default is ``(-16.28, 1.05)``, from the BTS sample of
        Perley et al. 2020 (see `CC_RATE`).
    """
    _KIND = "SN IIb"
    # partial: a new function, boyne_rate with its fraction fixed (rate(z) is then that of the family).
    # staticmethod: without it, a function stored as class attribute becomes a method
    # and self._RATE(z) would receive self as z.
    _RATE = staticmethod(partial(boyne_rate, fraction=CC_FRACTIONS["SN IIb"]))
    # _RATE = CC_RATE * 0.0901 # Perley+2020 (constant, default before v1.5)
    #_MAGABS = (-16.7, 2.0) # Table 1 of Vincenzi19
    _MAGABS = (-16.28, 1.05) # BTS (Perley+2020), see CC_RATE

# =============== #
#                 #
#   Type I        #
#                 #
# =============== #
class SNeIb( VincenziModels, MultiTemplateTSTransient ):
    r"""SNe Ib model from Vincenzi et al. 2019.

    Attributes
    ----------
    _KIND : str, optional
        The transient type identifier. The default is ``"SN Ib"``.

    _RATE : callable, optional
        Volumetric rate, function of redshift: `boyne_rate` times 0.0913
        (see `CC_FRACTIONS`).

    _MAGABS : tuple, optional
        The peak absolute magnitude distribution ``(mean, sigma)``.
        The default is ``(-16.28, 1.08)``, from the BTS sample of
        Perley et al. 2020 (see `CC_RATE`).
    """
    _KIND = "SN Ib"
    # partial: a new function, boyne_rate with its fraction fixed (rate(z) is then that of the family).
    # staticmethod: without it, a function stored as class attribute becomes a method
    # and self._RATE(z) would receive self as z.
    _RATE = staticmethod(partial(boyne_rate, fraction=CC_FRACTIONS["SN Ib"]))
    # _RATE = CC_RATE * 0.0913 # Perley+2020 (constant, default before v1.5)
    #_MAGABS = (-18.3, 0.5) # Table 1 of Vincenzi19
    _MAGABS = (-16.28, 1.08) # BTS (Perley+2020), see CC_RATE

class SNeIc( VincenziModels, MultiTemplateTSTransient ):
    r"""SNe Ic model from Vincenzi et al. 2019.

    Attributes
    ----------
    _KIND : str, optional
        The transient type identifier. The default is ``"SN Ic"``.

    _RATE : callable, optional
        Volumetric rate, function of redshift: `boyne_rate` times 0.0793
        (see `CC_FRACTIONS`).

    _MAGABS : tuple, optional
        The peak absolute magnitude distribution ``(mean, sigma)``.
        The default is ``(-17.04, 0.87)``, from the BTS sample of
        Perley et al. 2020 (see `CC_RATE`).
    """
    _KIND = "SN Ic"
    # partial: a new function, boyne_rate with its fraction fixed (rate(z) is then that of the family).
    # staticmethod: without it, a function stored as class attribute becomes a method
    # and self._RATE(z) would receive self as z.
    _RATE = staticmethod(partial(boyne_rate, fraction=CC_FRACTIONS["SN Ic"]))
    # _RATE = CC_RATE * 0.0793 # Perley+2020 (constant, default before v1.5)
    # _MAGABS = (-17.4, 0.7) # Table 1 of Vincenzi19
    _MAGABS = (-17.04, 0.87) # BTS (Perley+2020), see CC_RATE

class SNeIcBL( VincenziModels, MultiTemplateTSTransient ):
    r"""SNe Ic-BL model from Vincenzi et al. 2019.

    Attributes
    ----------
    _KIND : str, optional
        The transient type identifier. The default is ``"SN Ic-BL"``.

    _RATE : callable, optional
        Volumetric rate, function of redshift: `boyne_rate` times 0.0267
        (see `CC_FRACTIONS`).

    _MAGABS : tuple, optional
        The peak absolute magnitude distribution ``(mean, sigma)``.
        The default is ``(-17.35, 0.91)``, from the BTS sample of
        Perley et al. 2020 (see `CC_RATE`).
    """
    _KIND = "SN Ic-BL"
    # partial: a new function, boyne_rate with its fraction fixed (rate(z) is then that of the family).
    # staticmethod: without it, a function stored as class attribute becomes a method
    # and self._RATE(z) would receive self as z.
    _RATE = staticmethod(partial(boyne_rate, fraction=CC_FRACTIONS["SN Ic-BL"]))
    # _RATE = CC_RATE * 0.0267 # Perley+2020 (constant, default before v1.5)
    # _MAGABS = (-17.7, 1.2) # Table 1 of Vincenzi19
    _MAGABS = (-17.35, 0.91) # BTS (Perley+2020), see CC_RATE
