"""Core-collapse (CC) supernova classes.

See the corresponding documentation page in "List of transient classes" for
more detail on those Transient classes.
"""

import numpy as np

from .timeserie import MultiTemplateTSTransient
from ..source import get_sncosmo_sourcenames

CC_RATE = 1.01e5 # Perley+2020 (M<-14) | this assumes H0=70, see Transient._RATE_H0.

# Rates and luminosity functions of the CC families (Perley et al. 2020, ZTF BTS):
# - fractions of CC_RATE: 1/Vmax rates of each family (Perley+2020 Eq. 2) in the BTS
#   sample of the paper (quality & purity cuts, peak 2018-06-01 to 2020-07-15, m<18.5);
#   the single "Ib/c" is shared between Ib and Ic. Fractions add up to 1.
# - _MAGABS: Gaussian (loc, scale) such that, seen by a flux-limited survey, it gives the
#   observed BTS peak absolute magnitudes (mean M_obs, std sigma): scale = sigma and
#   loc = M_obs + 0.6 ln(10) sigma^2 (Malmquist bias) ; i.e., the luminosity function of
#   the population, not of the observed sample.
# - BTS peak magnitudes are observed g or r ones, without host extinction correction.
#   To put them on the skysurvey SNeIa magnitude scale (Bessell B), they are shifted by
#   -0.21 mag: the offset between the SNeIa observed in a m<18.5 skysurvey simulation
#   and the BTS SNe Ia (-19.32 vs. -19.11). With this, the SN Ia fraction of a m<18.5
#   sample is ~75%, as in Perley+2020 (74%, Table 1).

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
    # Rates and luminosity functions are given per class, see CC_RATE above.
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

    _RATE : float, optional
        Volumetric rate. Calculated as :math:`CC\_RATE \times 0.6732`,
        the SN II fraction in the BTS sample of Perley et al. 2020.

    _MAGABS : tuple, optional
        The peak absolute magnitude distribution ``(mean, sigma)``.
        The default is ``(-16.59, 0.97)``, from the BTS sample of
        Perley et al. 2020 (see `CC_RATE`).
    """
    _KIND = "SN II"
    _RATE = CC_RATE * 0.6732  # this combines IIL & IIP (149 BTS SNe II)
    # _MAGABS = (-16.0, 1.3) # Table 1 of Vincenzi19
    _MAGABS = (-16.59, 0.97) # BTS (Perley+2020), see CC_RATE

class SNeIIn( VincenziModels, MultiTemplateTSTransient ):
    r"""SNe IIn model from Vincenzi et al. 2019.

    Attributes
    ----------
    _KIND : str, optional
        The transient type identifier. The default is ``"SN IIn"``.

    _RATE : float, optional
        Volumetric rate. Calculated as :math:`CC\_RATE \times 0.0394`.

    _MAGABS : tuple, optional
        The peak absolute magnitude distribution ``(mean, sigma)``.
        The default is ``(-17.17, 1.14)``, from the BTS sample of
        Perley et al. 2020 (see `CC_RATE`).
    """
    _KIND = "SN IIn"
    _RATE = CC_RATE * 0.0394 # 27 BTS SNe IIn
    #_MAGABS = (-17.7, 1.1) # Table 1 of Vincenzi19
    _MAGABS = (-17.17, 1.14) # BTS (Perley+2020), see CC_RATE

class SNeIIb( VincenziModels, MultiTemplateTSTransient ):
    r"""SNe IIb model from Vincenzi et al. 2019.

    Attributes
    ----------
    _KIND : str, optional
        The transient type identifier. The default is ``"SN IIb"``.

    _RATE : float, optional
        Volumetric rate. Calculated as :math:`CC\_RATE \times 0.0901`.

    _MAGABS : tuple, optional
        The peak absolute magnitude distribution ``(mean, sigma)``.
        The default is ``(-16.28, 1.05)``, from the BTS sample of
        Perley et al. 2020 (see `CC_RATE`).
    """
    _KIND = "SN IIb"
    _RATE = CC_RATE * 0.0901 # 15 BTS SNe IIb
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

    _RATE : float, optional
        Volumetric rate. Calculated as :math:`CC\_RATE \times 0.0913`.

    _MAGABS : tuple, optional
        The peak absolute magnitude distribution ``(mean, sigma)``.
        The default is ``(-16.28, 1.08)``, from the BTS sample of
        Perley et al. 2020 (see `CC_RATE`).
    """
    _KIND = "SN Ib"
    _RATE = CC_RATE * 0.0913 # 16 BTS SNe Ib (+ half of the Ib/c)
    #_MAGABS = (-18.3, 0.5) # Table 1 of Vincenzi19
    _MAGABS = (-16.28, 1.08) # BTS (Perley+2020), see CC_RATE

class SNeIc( VincenziModels, MultiTemplateTSTransient ):
    r"""SNe Ic model from Vincenzi et al. 2019.

    Attributes
    ----------
    _KIND : str, optional
        The transient type identifier. The default is ``"SN Ic"``.

    _RATE : float, optional
        Volumetric rate. Calculated as :math:`CC\_RATE \times 0.0793`.

    _MAGABS : tuple, optional
        The peak absolute magnitude distribution ``(mean, sigma)``.
        The default is ``(-17.04, 0.87)``, from the BTS sample of
        Perley et al. 2020 (see `CC_RATE`).
    """
    _KIND = "SN Ic"
    _RATE = CC_RATE * 0.0793 # 27 BTS SNe Ic (+ half of the Ib/c)
    # _MAGABS = (-17.4, 0.7) # Table 1 of Vincenzi19
    _MAGABS = (-17.04, 0.87) # BTS (Perley+2020), see CC_RATE

class SNeIcBL( VincenziModels, MultiTemplateTSTransient ):
    r"""SNe Ic-BL model from Vincenzi et al. 2019.

    Attributes
    ----------
    _KIND : str, optional
        The transient type identifier. The default is ``"SN Ic-BL"``.

    _RATE : float, optional
        Volumetric rate. Calculated as :math:`CC\_RATE \times 0.0267`.

    _MAGABS : tuple, optional
        The peak absolute magnitude distribution ``(mean, sigma)``.
        The default is ``(-17.35, 0.91)``, from the BTS sample of
        Perley et al. 2020 (see `CC_RATE`).
    """
    _KIND = "SN Ic-BL"
    _RATE = CC_RATE * 0.0267 # 15 BTS SNe Ic-BL
    # _MAGABS = (-17.7, 1.2) # Table 1 of Vincenzi19
    _MAGABS = (-17.35, 0.91) # BTS (Perley+2020), see CC_RATE
