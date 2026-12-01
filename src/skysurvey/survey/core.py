"""Base survey class providing the core data structure and shared methods.

This module defines the `BaseSurvey` base class, providing the core data
structure and shared methods for all survey types.
"""

import warnings
import numpy as np

def set_broken_yscale(ax, ybreak, ymax, fraction=0.7, gap=0.03): # pragma: no cover
    """Break the y-axis: 0 to `ybreak` in the lower part, `ybreak` to `ymax` above.

    The y-axis is piecewise linear: the lower `fraction` of its height shows 0
    to `ybreak`, the rest `ybreak` to `ymax`. The break is shown by a gap
    (of the axes background color) and ``//`` marks on the left edge.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to modify.

    ybreak : float
        Value of the y-axis at the break.

    ymax : float
        Upper limit of the y-axis (larger than `ybreak`).

    fraction : float, optional
        Fraction of the axes height below the break. The default is 0.7.

    gap : float, optional
        Height of the gap at the break, as a fraction of the axes height.
        The default is 0.03.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If `ymax` is not larger than `ybreak`.
    """
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator, NullLocator

    if ymax <= ybreak:
        raise ValueError(f"ymax must be larger than ybreak, not {ymax=}, {ybreak=}")

    # piecewise linear scale: [0, ybreak] -> [0, fraction], [ybreak, ymax] -> [fraction, 1]
    upper = (1 - fraction) / (ymax - ybreak)
    def forward(y):
        y = np.asarray(y, dtype=float)
        return np.where(y <= ybreak, y * fraction / ybreak, fraction + (y - ybreak) * upper)

    def inverse(y):
        y = np.asarray(y, dtype=float)
        return np.where(y <= fraction, y * ybreak / fraction, ybreak + (y - fraction) / upper)

    ax.set_yscale("function", functions=(forward, inverse))
    ax.set_ylim(0, ymax)

    # ticks: chosen in each part
    ticks_low = MaxNLocator(nbins=3, integer=True).tick_values(0, ybreak)
    ticks_up = MaxNLocator(nbins=2, integer=True).tick_values(ybreak, ymax)
    ticks = np.concatenate([ticks_low[(ticks_low >= 0) & (ticks_low < ybreak * 0.9)],
                            ticks_up[(ticks_up > ybreak) & (ticks_up <= ymax)]])
    ax.set_yticks(ticks)
    ax.yaxis.set_minor_locator(NullLocator())

    # = the break: a gap over the bars and // on the left = #
    ax.add_patch(Rectangle((0, fraction - gap / 2), 1, gap, transform=ax.transAxes,
                           facecolor=ax.get_facecolor(), edgecolor="none", zorder=10, clip_on=False))
    prop = dict(transform=ax.transAxes, color="0.4", lw=1, clip_on=False, zorder=11)
    dx, dy = 0.006, 0.03 # [axes fraction]
    for y_ in [fraction - gap / 2, fraction + gap / 2]:
        ax.plot([-dx, dx], [y_ - dy / 2, y_ + dy / 2], **prop)


class BaseSurvey( object ):
    """Base class for all survey types.

    Parameters
    ----------
    data : pandas.DataFrame or None
        Observing data. See `REQUIRED_COLUMNS` for the list of required
        columns.

    Attributes
    ----------
    REQUIRED_COLUMNS : list of str
        Column names that must be present in the input DataFrame:

        * ``mjd``: Modified Julian Date of the observation.
        * ``band``: Filter/bandpass used (e.g., 'g', 'r', 'i').
        * ``skynoise``: Image background contribution to flux error.
        * ``gain``: CCD gain (e.g., electrons/ADU).
        * ``zp``: Photometric zeropoint.
    """

    REQUIRED_COLUMNS = ['mjd', 'band', 'skynoise', "gain", "zp"]

    # NOTE
    # -----
    # ``skynoise`` is the image background contribution to the flux measurement
    # error (in units corresponding to the specified zeropoint and zeropoint
    # system). To get the error on a given measurement, ``skynoise`` is added
    # in quadrature to the photon noise from the source.
    #
    # It is left up to the user to calculate ``skynoise`` as they see fit as the
    # details depend on how photometry is done and possibly how the PSF is
    # is modeled. As a simple example, assuming a Gaussian PSF, and perfect
    # PSF photometry, ``skynoise`` would be ``4 * pi * sigma_PSF * sigma_pixel``
    # where ``sigma_PSF`` is the standard deviation of the PSF in pixels and
    # ``sigma_pixel`` is the background noise in a single pixel in counts.
    # -- note from sncosmo



    def __init__(self, data):
        """Initialize the BaseSurvey class."""
        self.set_data(data)

    def __array__(self):
        """Numpy array representation of the data."""
        return self.data.__array__()

    # ============== #
    #   Methods      #
    # ============== #
    def set_data(self, data, lower_precision=True, sort_mjd=True):
        """Set the observing data.

        It is unlikely you need to use this method directly.

        Parameters
        ----------
        data : pandas.DataFrame or None
            Observing data. See `REQUIRED_COLUMNS` for the list of required
            columns. If None, the data are set to None.

        lower_precision : bool, optional
            Change the dtypes from 64 to 32 bit precision when possible.
            The default is True.

        sort_mjd : bool, optional
            Sort the data by ``mjd`` (if needed), as required to draw a dataset.
            The default is True.
        """
        if data is None:
            self._data = None
            return

        if not np.isin(self.REQUIRED_COLUMNS, data.columns).all():
            warnings.warn(f"at least one of the following column name if missing {self.REQUIRED_COLUMNS}")

        if self.fields is not None and self.fieldids.name is not None:
            if not np.all([f_name in data for f_name in self.fieldids.names]):
                warnings.warn(f"fieldid {self.fieldids.names} are not in the input data")

        if lower_precision:
            data = data.astype( {k: str(v).replace("64","32") for k, v in data.dtypes.to_dict().items()})

        if sort_mjd and not (data["mjd"].is_monotonic_increasing or data["mjd"].is_monotonic_decreasing):
            data = data.sort_values("mjd")

        self._data = data
    # ------------ #
    #   GETTER     #
    # ------------ #
    def get_timerange(self, timekey="mjd"):
        """Get the min and max of the given time column.

        Parameters
        ----------
        timekey : str, optional
            Column name of the time column. The default is 'mjd'.

        Returns
        -------
        numpy.ndarray
            Min and max values of the `timekey` column.
        """
        return self.data[timekey].agg(["min", "max"]).values


    def get_fieldcoverage(self, incl_zeros=False, fillna=np.nan,
                          **kwargs):
        """Get the number of observations per field.

        Shortcut to ``get_fieldstat(stat='size')``.

        Parameters
        ----------
        incl_zeros : bool, optional
            If True, fields with no entries are included. Otherwise they are not
            shown. The default is False.

        fillna : float or str, optional
            Value for the N/A entries. The default is numpy.nan.

        **kwargs
            Passed to :meth:`get_fieldstat`.

        Returns
        -------
        pandas.DataFrame or pandas.Series
            Output of `groupby.agg()`.

        See Also
        --------
        get_fieldstat : Get observing statistics for the fields.
        """
        return self.get_fieldstat(stat="size", columns=None,
                                    incl_zeros=incl_zeros,
                                  fillna=fillna, **kwargs)


    def get_fieldstat(self, stat, columns=None,
                        incl_zeros=False, fillna=np.nan,
                        data=None):
        """Get observing statistics for the fields.

        Basically a shortcut to ``data.groupby(fieldids)[columns].agg(stat)``.

        Parameters
        ----------
        stat : str or list
            Element passed to `groupby.agg()`, e.g. 'mean', ['mean', 'std'] or
            [np.median, 'mean']. If stat is 'size' (or 'value_counts'), this
            returns the number of entries per field.

        columns : str, list or None, optional
            Name of the columns to be kept. If None, no cut is applied.
            The default is None.

        incl_zeros : bool, optional
            If True, fields with no entries are included (reindexed on
            `fieldids`). Otherwise they are not shown. The default is False.

        fillna : float or str, optional
            Value for the N/A entries. The default is numpy.nan.

        data : pandas.DataFrame or None, optional
            Data you want this to be applied to. If None, a copy of `self.data`
            is used. Leave to None if unsure. The default is None.

        Returns
        -------
        pandas.DataFrame or pandas.Series
            Output of `groupby.agg()`.
        """
        if data is None:
            data = self.data.copy()

        fieldids = self.fieldids.names

        fieldgrouped = self.data.groupby(fieldids)
        if stat in ["size","value_counts"]:
            data = fieldgrouped.size()

        elif columns is None:
            data = fieldgrouped.agg(stat)
        else:
            data = fieldgrouped[columns].agg(stat)

        if not incl_zeros:
            return data

        return data.reindex(self.fieldids, level=0)


    def radec_to_fieldid(self, radec):
        """Get the fieldid of the given (list of) coordinates.

        Parameters
        ----------
        radec : pandas.DataFrame or array_like
            Coordinates in degree.

        Returns
        -------
        pandas.Series
            Fieldid of the given coordinates.

        Raises
        ------
        NotImplementedError
            This method must be implemented by the survey subclass.
        """
        raise NotImplementedError("you have not implemented radec_to_fieldid for your survey")


    def get_observations_from_coords(self, radec):
        """Get the data associated to the input radec coordinates.

        This calls :meth:`radec_to_fieldid` and selects the data matching the
        fieldid.

        Parameters
        ----------
        radec : pandas.DataFrame or array_like
            Coordinates in degree (see :meth:`radec_to_fieldid` for the format).

        Returns
        -------
        pandas.DataFrame
            Copy of the data observed at the given radec coordinates.
        """
        fields = self.radec_to_fieldid(radec, observed_fields=True)
        return self.data[ self.data[self.fieldids.name].isin(fields[self.fieldids.name]) ].copy()

    def get_night_boundary(self, longitude=None, nbins=1440):
        """Get the time of day separating two nights.

        Without `longitude`, this is found from the observing logs
        (``self.data["mjd"]``): folding all the observation times on one day, a
        (ground-based) observatory never observes during its daytime, and the
        middle of this empty interval is close to local noon.

        Parameters
        ----------
        longitude : float, optional
            Longitude of the observatory in deg (East positive). If given, the
            boundary is the local mean noon, and the logs are not used. The
            default is None.

        nbins : int, optional
            Number of time-of-day bins (1440: 1 minute). The default is 1440.

        Returns
        -------
        float
            Boundary between two nights, as a fraction of the UT day: the middle
            of the longest time-of-day interval without any observation (the
            daytime), or the local mean noon if `longitude` is given.

        Raises
        ------
        ValueError
            If there are observations at all times of day (no daytime in the
            logs): give `longitude` instead.
        """
        if longitude is not None:
            return (0.5 - longitude / 360) % 1

        mjd = self.data["mjd"]
        counts = np.histogram(np.asarray(mjd) % 1, bins=nbins, range=(0, 1))[0]
        empty = (counts == 0)
        if not empty.any():
            raise ValueError("observations at all times of day: give the longitude of the observatory.")

        # longest run of empty bins, circularly (the daytime may cross 0h UT)
        doubled = np.concatenate([empty, empty])
        best_length, best_start, length = 0, 0, 0
        for i, empty_ in enumerate(doubled):
            length = length + 1 if empty_ else 0
            if length > best_length:
                best_length, best_start = min(length, nbins), i - length + 1

        return ((best_start + best_length / 2) / nbins) % 1

    # ----------- #
    #  PLOTTER    #
    # ----------- #
    def show(self):
        """Show the sky coverage.

        Raises
        ------
        NotImplementedError
            This method is not implemented for this survey.
        """
        raise NotImplementedError("you have not implemented show for your survey")


    def show_nexposures(self, ax=None, exposure_key=None,
                            bands=None, perband=True, band_key="band", band_colors=None,
                            fieldid=None, boundary=None, ybreak=None,
                            legend=True, **kwargs):
        """Show the number of exposures per night.

        The nights are defined as in :meth:`skysurvey.DataSet.get_data` with
        ``join_bandday``: they change at `boundary` (by default the daytime
        found from the logs, see :meth:`get_night_boundary`), not at 0h UT.

        Parameters
        ----------
        ax : matplotlib.axes.Axes or None, optional
            Axes to plot on. If None, a new figure and axes are created.
            The default is None.

        exposure_key : str or None, optional
            Column name of the exposure id, for logs with several rows per
            exposure (e.g. ``"expid"`` for ZTF quadrants, ``"fieldid"`` for HSC
            logs per CCD). If None, ``"expid"`` is used if it is in the data,
            otherwise each row is one exposure (e.g. LSST visits).
            The default is None.

        bands : list or None, optional
            List of bands to plot (used if `perband` is True). If None, all the
            bands present in the data are used. The default is None.

        perband : bool, optional
            If True, plot the number of exposures per band (stacked).
            The default is True.

        band_key : str, optional
            Column name of the band. The default is 'band'.

        band_colors : list or None, optional
            Colors for each band, in the same order as `bands`. If None, from
            ``skysurvey.config.BAND_COLORS`` (matplotlib colors for the bands
            without any). The default is None.

        fieldid : int, list or None, optional
            Field id(s) to consider. If None, all fields are used.
            The default is None.

        boundary : float or None, optional
            Time of day separating two nights, as a fraction of the UT day.
            If None, from :meth:`get_night_boundary`, or 0 (0h UT) if the logs
            have no daytime. The default is None.

        ybreak : float or None, optional
            Break the y-axis at this number of exposures: the lower 70% of the
            axis shows 0 to `ybreak`, the upper 30% the rest, up to the maximum
            (see :func:`set_broken_yscale`). Useful when a few nights have
            many more exposures than the others (e.g. deep fields). Ignored if
            no night has more than `ybreak` exposures. The default is None.

        legend : bool, optional
            If True, show the legend. The default is True.

        **kwargs
            Passed to :meth:`matplotlib.axes.Axes.bar`.

        Returns
        -------
        matplotlib.figure.Figure
            The figure containing the plot.

        Raises
        ------
        ValueError
            If `exposure_key` is not a column of the data.

        Warns
        -----
        UserWarning
            If the logs have no daytime (nights change at 0h UT), or if each
            row is counted as an exposure while the data have a ``ccdid``
            column (set `exposure_key`).
        """
        from astropy.time import Time
        from ..config import get_band_color

        data = self.data
        if fieldid is not None:
            data = data[data["fieldid"].isin( np.atleast_1d(fieldid) )]

        # one row per exposure
        if exposure_key is None:
            if "expid" in data:
                exposure_key = "expid"
            elif "ccdid" in data:
                warnings.warn("each row is counted as one exposure, but the data have a ccdid column: "
                              "set exposure_key (e.g. 'fieldid').")
        elif exposure_key not in data:
            raise ValueError(f"exposure_key {exposure_key!r} is not a column of the data: {list(data.columns)}")

        if exposure_key is not None:
            data = data.groupby(exposure_key)[["mjd", band_key]].first()

        # night of each exposure (not the UT day: 0h UT is during the night in Chile)
        if boundary is None:
            try:
                boundary = self.get_night_boundary()
            except ValueError: # observations at all times of day (e.g. space telescope)
                warnings.warn("no daytime in the logs: nights change at 0h UT, set boundary to change it.")
                boundary = 0

        night = np.floor(data["mjd"].to_numpy() - boundary).astype(int)

        # number of exposures per night (and band): nights x bands
        if perband:
            nobs = data.groupby([night, data[band_key].to_numpy()]).size().unstack(fill_value=0)
            if bands is not None:
                nobs = nobs.reindex(columns=bands, fill_value=0)
        else:
            nobs = data.groupby(night).size().to_frame("all")

        bands = list(nobs.columns)
        max_obs = nobs.sum(axis=1).max()
        # night n starts in the afternoon of UT day n (boundary ~ local noon): its date.
        times = Time(nobs.index.to_numpy(dtype=float), format="mjd").datetime

        if ax is None:
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(9,2))
            ax = fig.add_axes([0.075, 0.2, 0.85, 0.6])
        else:
            fig = ax.figure

        # plotting properties
        prop = {**dict(zorder=3, width=0.95), **kwargs}
        if not perband:
            ax.bar(times, nobs["all"].to_numpy(), **prop)
        else:
            if band_colors is None:
                band_colors = get_band_color(bands)

            bottom = np.zeros(len(nobs), dtype=int)
            for band_, color_ in zip(bands, band_colors):
                nobs_ = nobs[band_].to_numpy()
                ax.bar(times, nobs_, color=color_, bottom=bottom, label=f"{band_}", **prop)
                bottom += nobs_

        from matplotlib import dates as mdates
        locator = mdates.AutoDateLocator()
        formatter = mdates.ConciseDateFormatter(locator)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)

        clearwhich = ["left","right","top"] # "bottom"
        [ax.spines[which].set_visible(False) for which in clearwhich]
        ax.tick_params(axis="y", labelsize="small",
                                   labelcolor="0.7", color="0.7")

        ax.grid(axis="y", lw=0.5, color='0.7', zorder=1, alpha=0.5)
        ax.set_ylabel("exposures per night", color="0.7", fontsize="small")

        ymax = np.ceil(max_obs * 1.05)
        if ybreak is not None and max_obs > ybreak:
            set_broken_yscale(ax, ybreak, ymax)
        else:
            ax.set_ylim(ymin=0, ymax=ymax)

        if legend and perband:
            ax.legend(loc=[0,1], ncol=len(bands), frameon=False, fontsize="small")

        return fig

    # ============== #
    #   Properties   #
    # ============== #
    @property
    def data(self):
        """Observing data, i.e., dataframe containing what has been observed when."""
        return self._data

    @property
    def metadata(self):
        """Metadata associated to the survey."""
        meta = {"type":self.of_type}
        return meta

    @property
    def nfields(self):
        """Number of fields."""
        if not hasattr(self,"_nfields") or self._nfields is None:
            warnings.warn("no nfields set, so this is assuming max of data['fieldid'].")
            self._nfields =self.data["fieldid"].max()

        return self._nfields

    @property
    def fields(self):
        """GeoDataFrame containing the fields coordinates."""
        if not hasattr(self,"_fields"):
            return None
        return self._fields


    @property
    def of_type(self):
        """Kind of survey (name of the class)."""
        return str(type(self)).split("'")[-2].split(".")[-1]

    @property
    def date_range(self):
        """First and last date (mjd) of the survey."""
        return np.min(self.data["mjd"]), np.max(self.data["mjd"])
