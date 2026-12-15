"""Pre-defined `SNeIa` Transient class and its parameter models.

The `SNeIa` class is a pre-defined Transient class, meaning that the basic
``_MODEL`` functionality has been defined.

See the corresponding documentation page in "List of transient classes" for
more detail on this Transient class.

The `SNeIa` is defined as such (simplified):

.. code-block:: python
   :caption: The SNeIa class.

   class SNeIa( Transient ):
       _KIND = "SNIa"
       _TEMPLATE = "salt2"
       _RATE = frohmaier_rate # 2.27e4 (1+z)^1.70 Gpc-3 yr-1, Frohmaier et al. 2019
       _AMPLITUDE_NAME = "x0"
       _MODEL = dict( redshift = {"func": "draw_redshift", "kwargs": {"zmax": 0.2}, "as": "z"},
                      x1 = {"func": SNeIaStretch.nicolas2021},
                      c = {"func": SNeIaColor.intrinsic_and_dust},
                      t0 = {"func": random_uniform, "kwargs": {"low": 56_000, "high": 56_200}},
                      magabs = {"func": SNeIaMagnitude.tripp1998,
                                "kwargs": {"x1": "@x1", "c": "@c", "mabs": -19.3, "sigmaint": 0.10}},
                      magobs = {"func": "magabs_to_magobs", "kwargs": {"z": "@z", "magabs": "@magabs"}},
                      radec = {"func": random_radec, "as": ["ra", "dec"]},
                    )

The amplitude ``x0`` is not drawn: it is derived from ``magobs`` when the
lightcurves are built.

Pre-defined models for the `SNeIa` parameters (color, stretch, magnitude)
are also defined.
"""
import numpy as np
from scipy import stats
from .core import Transient

from ..tools.utils import random_radec, random_uniform

def frohmaier_rate(z, r0=2.27e4, alpha=1.70, **kwargs):
    """Get the SN Ia volumetric rate as a function of redshift.

    Power law ``r0 * (1 + z)**alpha`` fitted by Frohmaier et al. (2019,
    MNRAS 486, 2308, eq. 6) to the PTF, SDSS, SNLS, SDF and CANDELS rates,
    for z < 1. This is the default rate of `SNeIa`.

    Parameters
    ----------
    z : float or array_like
        Redshift.

    r0 : float, optional
        Rate at z=0, in SNe Ia per Gpc3 per year (h70^3, i.e. for H0=70, as
        `Transient._RATE_H0`). The default is 2.27e4 (2.27 +/- 0.19 e-5
        Mpc-3 yr-1).

    alpha : float, optional
        Power law index. The default is 1.70 (+/- 0.21).

    **kwargs
        Rate options skysurvey may pass to any rate function (e.g.
        ``flatten_ndim``), ignored.

    Returns
    -------
    float or numpy.ndarray
        Volumetric rate in SNe Ia per Gpc3 per year (rest-frame).
    """
    return r0 * (1 + np.asarray(z))**alpha

# ================== #
#                    #
# Pre-Defined models #
#                    #
# ================== #
class SNeIaColor( object ):
    """A class to model the color of SNe Ia."""

    @staticmethod
    def color_rvs(size, a=3.63, loc=-0.416, scale=1.62):
        """Draw random variates from an alpha function.

        This is used to model the color of SNe Ia.

        Parameters
        ----------
        size : int
            The number of random variates to draw.

        a : float, optional
            The alpha parameter of the alpha function. The default is 3.63.

        loc : float, optional
            The location parameter of the alpha function. The default is -0.416.

        scale : float, optional
            The scale parameter of the alpha function. The default is 1.62.

        Returns
        -------
        numpy.ndarray
            The drawn random variates.
        """
        return stats.alpha.rvs(size=size, a=a, loc=loc, scale=scale)

    @staticmethod
    def asymetric_gaussian(xx="-0.3:1:0.001", cint=-0.05, sigmalow=0.03, sigmahigh=0.1):
        """Get an asymmetric gaussian distribution.

        As in Scolnic and Kessler 2016 (https://arxiv.org/pdf/1603.01559).

        Parameters
        ----------
        xx : str, optional
            The x-axis of the color distribution. It should be a string with
            the format "min:max:step". The default is "-0.3:1:0.001".
            This is evaluated as `np.r_[xx]`.

        cint : float, optional
            The mean of the intrinsic color distribution. The default is -0.05.

        sigmalow : float, optional
            The standard deviation for the bluer tail. The default is 0.03.

        sigmahigh : float, optional
            The standard deviation for the redder tail. The default is 0.1.

        Returns
        -------
        xx : numpy.ndarray
            The x-axis.

        pdf : numpy.ndarray
            The pdf evaluated on `xx`.
        """
        if type(xx) is str: # assumed r_ input
            xx = eval(f"np.r_[{xx}]")

        from scipy import stats
        # full blue
        pdf = stats.norm.pdf(xx, loc=cint, scale=sigmalow)
        redder = (xx>=cint)
        pdf[redder] = stats.norm.pdf(xx[redder], loc=cint, scale=sigmahigh)
        return xx, pdf

    @staticmethod
    def intrinsic_and_dust(xx="-0.3:1:0.001", cint=-0.075, sigmaint=0.05, tau=0.14):
        """Get an exponential decay convolved with an intrinsic gaussian.

        This models the color distribution as in Ginolin et al. 2024 (https://arxiv.org/pdf/2406.02072).

        Parameters
        ----------
        xx : str, optional
            The x-axis of the color distribution. It should be a string with
            the format "min:max:step". The default is "-0.3:1:0.001".
            This is evaluated as `np.r_[xx]`.

        cint : float, optional
            The mean of the intrinsic color distribution. The default is -0.075.

        sigmaint : float, optional
            The standard deviation of the intrinsic color distribution.
            The default is 0.05.

        tau : float, optional
            The decay constant of the dust distribution. The default is 0.14.

        Returns
        -------
        xx : numpy.ndarray
            The x-axis.

        pdf : numpy.ndarray
            The pdf evaluated on `xx`.
        """
        if type(xx) is str: # assumed r_ input
            xx = eval(f"np.r_[{xx}]")

        from scipy import stats
        from scipy.ndimage import gaussian_filter1d
        # exponential decay center on cint
        expon = stats.expon.pdf(xx, loc=cint, scale=tau)
        # applying gaussian filtering
        #  - which require sigmaint in pixel.
        sigmaint_inpix = sigmaint/(xx[1]-xx[0]) # assuming constant step
        pdf = gaussian_filter1d(expon, sigmaint_inpix)

        return xx, pdf


class SNeIaStretch( object ):
    """A class to model the stretch of SNe Ia."""

    @staticmethod
    def nicolas2021( xx="-4:4:0.005",
                     mu1=0.33, sigma1=0.64,
                     mu2=-1.50, sigma2=0.58, a=0.45,
                     fprompt=0.5):
        """Get the pdf of the Nicolas (2021) model.

        Parameters
        ----------
        xx : str or array_like, optional
            Definition range for the parameters. Draws will be done from this
            array given the pdf that will be estimated for it. If a string is
            given, it is evaluated as `np.r_[xx]`. The default is
            "-4:4:0.005".

        mu1 : float, optional
            The mean of the first gaussian. The default is 0.33.

        sigma1 : float, optional
            The standard deviation of the first gaussian. The default is 0.64.

        mu2 : float, optional
            The mean of the second gaussian. The default is -1.50.

        sigma2 : float, optional
            The standard deviation of the second gaussian. The default is 0.58.

        a : float, optional
            The relative influence of both modes (1 or 2) in the delayed
            environment. `a>0.5` means more mode 1. The default is 0.45.

        fprompt : float or array_like, optional
            The fraction of prompt SNe Ia. If not a float, it is converted
            into an array (one value per target) and the returned pdf is 2D.
            The default is 0.5.

        Returns
        -------
        xx : numpy.ndarray
            The x-axis.

        pdf : numpy.ndarray
            The pdf evaluated on `xx`.
        """
        from scipy.stats import norm
        if type(xx) is str: # assumed r_ input
            xx = eval(f"np.r_[{xx}]")

        mode1 = norm.pdf(xx, loc=mu1, scale=sigma1)
        mode2 = norm.pdf(xx, loc=mu2, scale=sigma2)
        if type(fprompt) is not float:
            fprompt = np.asarray(fprompt)[:,None]

        pdf = fprompt*mode1 + (1-fprompt)*(a*mode1 + (1-a)*mode2)
        return xx, pdf


class SNeIaMagnitude( object ):
    """A class to model the magnitude of SNe Ia."""

    @staticmethod
    def tripp1998( x1, c,
                   mabs=-19.3, sigmaint=0.10,
                   alpha=-0.14, beta=3.15, rng=None):
        """Get the 2-parameter absolute (natural) SNe Ia magnitude.

        Parameters
        ----------
        x1 : array_like
            The lightcurve stretch. `x1` and `c` must have the same size.

        c : array_like
            The lightcurve color. `x1` and `c` must have the same size.

        mabs : float, optional
            The average absolute magnitude at `c=0` and `x1=0`. The default is
            -19.3.

        sigmaint : float, optional
            The scale of the normal grey scatter (on `mabs`). The default is
            0.10.

        alpha : float, optional
            The stretch linear law coefficient. The default is -0.14.

        beta : float, optional
            The color linear law coefficient. The default is 3.15.

        rng : None, int, or numpy.random.Generator, optional
            Random number generator seed. (Docstring extracted from
            :func:`numpy.random.default_rng`, see it for complete
            documentation.) If None, then fresh, unpredictable entropy will be
            pulled from the OS. If an int, then the seed will start from this.
            If passed a `Generator`, it will be returned unaltered.
            The default is None.

        Returns
        -------
        numpy.ndarray
            The absolute magnitude, with the same format as `x1` and `c`.
        """
        rng = np.random.default_rng(rng)
        mabs = rng.normal(loc=mabs, scale=sigmaint, size=len(x1))
        mabs_notstandard = mabs + (x1*alpha + c*beta)
        return mabs_notstandard


    @classmethod
    def tripp_and_step( cls, x1, c, isup,
                        mabs=-19.3, sigmaint=0.10,
                        alpha=-0.14, beta=3.15, gamma=0.1,
                        rng=None):
        """Get the 2-parameter and step absolute (natural) SNe Ia magnitude.

        Parameters
        ----------
        x1 : array_like
            The lightcurve stretch. `x1` and `c` must have the same size.

        c : array_like
            The lightcurve color. `x1` and `c` must have the same size.

        isup : array_like
            An array of 0 or 1, flagging which target has `+gamma/2` (1) or
            `-gamma/2` (0).

        mabs : float, optional
            The average absolute magnitude at `c=0` and `x1=0`. The default is
            -19.3.

        sigmaint : float, optional
            The scale of the normal grey scatter (on `mabs`). The default is
            0.10.

        alpha : float, optional
            The stretch linear law coefficient. The default is -0.14.

        beta : float, optional
            The color linear law coefficient. The default is 3.15.

        gamma : float, optional
            The step's amplitude. The default is 0.1.

        rng : None, int, or numpy.random.Generator, optional
            Random number generator seed. (Docstring extracted from
            :func:`numpy.random.default_rng`, see it for complete
            documentation.) If None, then fresh, unpredictable entropy will be
            pulled from the OS. If an int, then the seed will start from this.
            If passed a `Generator`, it will be returned unaltered.
            The default is None.

        Returns
        -------
        numpy.ndarray
            The absolute magnitude, with the same format as `x1`, `c` and
            `isup`.
        """
        tripp_mabs = cls.tripp1998( x1, c,
                                    mabs=mabs, sigmaint=sigmaint,
                                    alpha=alpha, beta=beta, rng=rng)
        return tripp_mabs + (isup-0.5)*gamma # 0 gets -gamma/2 and 1 get +gamma/2

    @classmethod
    def tripp_and_massstep( cls, x1, c, hostmass,
                            mabs=-19.3, sigmaint=0.10,
                            alpha=-0.14, beta=3.15,
                            gamma=0.1, split=10,
                            rng=None):
        """Get the 2-parameter and mass step absolute (natural) SNe Ia magnitude.

        Parameters
        ----------
        x1 : array_like
            The lightcurve stretch. `x1` and `c` must have the same size.

        c : array_like
            The lightcurve color. `x1` and `c` must have the same size.

        hostmass : array_like
            The host stellar mass.

        mabs : float, optional
            The average absolute magnitude at `c=0` and `x1=0`. The default is
            -19.3.

        sigmaint : float, optional
            The scale of the normal grey scatter (on `mabs`). The default is
            0.10.

        alpha : float, optional
            The stretch linear law coefficient. The default is -0.14.

        beta : float, optional
            The color linear law coefficient. The default is 3.15.

        gamma : float, optional
            The step's amplitude. The default is 0.1.

        split : float, optional
            The host mass boundary between low-mass and high-mass hosts.
            The default is 10.

        rng : None, int, or numpy.random.Generator, optional
            Random number generator seed. (Docstring extracted from
            :func:`numpy.random.default_rng`, see it for complete
            documentation.) If None, then fresh, unpredictable entropy will be
            pulled from the OS. If an int, then the seed will start from this.
            If passed a `Generator`, it will be returned unaltered.
            The default is None.

        Returns
        -------
        numpy.ndarray
            The absolute magnitude, with the same format as `x1`, `c` and
            `hostmass`.
        """
        isup = np.asarray( hostmass>split, dtype=float)
        return cls.tripp_and_step( x1, c, isup,
                                   mabs=mabs, sigmaint=sigmaint,
                                   alpha=alpha, beta=beta, gamma=gamma,
                                    rng=rng)
# ================== #
#                    #
# SNeIa Target       #
#                    #
# ================== #


class SNeIa( Transient ):
    """A class to model SNe Ia.

    Attributes
    ----------
    _KIND : str
        The kind of transient. The default is "SNIa".

    _TEMPLATE : str
        The template to use. The default is "salt2".

    _RATE : callable
        The volumetric rate of SNe Ia as a function of redshift (in Gpc-3 / yr,
        assuming H0=70). The default is `frohmaier_rate`, 2.27e4 (1+z)^1.70
        (Frohmaier et al. 2019). Before skysurvey 1.5, it was the constant
        2.35e4 of Perley et al. (2020).

    _AMPLITUDE_NAME : str
        The name of the amplitude parameter. The default is "x0".

    _MODEL : dict
        The model to use. The default is a dictionary with the following
        keys:

        - `redshift`: The redshift of the SNe Ia.
        - `x1`: The stretch of the SNe Ia.
        - `c`: The color of the SNe Ia.
        - `t0`: The time of maximum of the SNe Ia.
        - `magabs`: The absolute magnitude of the SNe Ia.
        - `magobs`: The observed magnitude of the SNe Ia.
        - `radec`: The ra and dec of the SNe Ia.
    """

    _KIND = "SNIa"
    _TEMPLATE = "salt2"
    # staticmethod: a function stored as class attribute would otherwise become a method,
    # and self._RATE(z) would receive self as z.
    _RATE = staticmethod(frohmaier_rate) # Frohmaier+2019 | this assumes H0=70, see Transient._RATE_H0
    # _RATE = 2.35 * 10**4 # Perley 2020 (constant, default before v1.5)
    _AMPLITUDE_NAME = "x0"

    # {'name': {func: ,'kwargs': {}, 'as': str_or_list }}
    _MODEL = dict( redshift = {"func": "draw_redshift", # implicit
                                "kwargs": {"zmax":0.2},
                                "as":"z"},

                   x1 = {"func": SNeIaStretch.nicolas2021},

                   c = {"func": SNeIaColor.intrinsic_and_dust},

                   t0 = {"func": random_uniform,
                         "kwargs": {"low":56_000, "high":56_200} },

                   magabs = {"func": SNeIaMagnitude.tripp1998,
                             "kwargs": {"x1": "@x1", "c": "@c",
                                        "mabs":-19.3, "sigmaint":0.10}
                            },

                   magobs = {"func": "magabs_to_magobs", # str-> method of the class
                             "kwargs": {"z":"@z", "magabs":"@magabs"},
                            },

                   radec = {"func": random_radec,
                            "kwargs": {},
                            "as": ["ra","dec"]
                           },
                    )
