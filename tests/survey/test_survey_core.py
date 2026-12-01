import warnings

import numpy as np
import pandas
import pytest

from skysurvey.survey.core import BaseSurvey


@pytest.fixture
def logs():
    """ tiny observing log, NOT sorted by mjd and in 64-bit precision """
    return pandas.DataFrame({"mjd": [3., 1., 2., 4.],
                             "band": ["g", "r", "g", "r"],
                             "skynoise": [1., 2., 3., 4.],
                             "gain": [1., 1., 1., 1.],
                             "zp": [25., 25., 25., 25.],
                             "fieldid": [10, 10, 20, 30]})

@pytest.fixture
def survey(logs):
    return BaseSurvey(logs)


# tests for the class BaseSurvey
def test_init_none():
    survey = BaseSurvey(None)
    assert survey.data is None
    assert survey.fields is None

def test_of_type(survey):
    assert survey.of_type == "BaseSurvey"

def test_metadata(survey):
    assert survey.metadata == {"type": "BaseSurvey"}

def test_array(survey):
    # numpy representation of the data: (nobs, ncolumns)
    assert np.asarray(survey).shape == (4, 6)


# tests for the func set_data
def test_set_data_sort_mjd(survey):
    assert list(survey.data["mjd"]) == [1., 2., 3., 4.]
    # rows are moved, not only the mjd column
    assert list(survey.data["skynoise"]) == [2., 3., 1., 4.]

def test_set_data_no_sort_mjd(logs):
    survey = BaseSurvey(None)
    survey.set_data(logs, sort_mjd=False)
    assert list(survey.data["mjd"]) == [3., 1., 2., 4.]

def test_set_data_decreasing_mjd_kept(logs):
    # monotonic decreasing data are not considered as needing a sort
    decreasing = logs.sort_values("mjd", ascending=False)
    survey = BaseSurvey(decreasing)
    assert list(survey.data["mjd"]) == [4., 3., 2., 1.]

def test_set_data_lower_precision(survey):
    assert survey.data["mjd"].dtype == "float32"
    assert survey.data["fieldid"].dtype == "int32"

def test_set_data_keep_precision(logs):
    survey = BaseSurvey(None)
    survey.set_data(logs, lower_precision=False)
    assert survey.data["mjd"].dtype == "float64"
    assert survey.data["fieldid"].dtype == "int64"

def test_set_data_does_not_modify_input(logs):
    _ = BaseSurvey(logs)
    assert list(logs["mjd"]) == [3., 1., 2., 4.], "input data have been modified"
    assert logs["mjd"].dtype == "float64", "input data have been modified"

def test_set_data_missing_column(logs):
    with pytest.warns(UserWarning, match="missing"):
        _ = BaseSurvey(logs.drop(columns="skynoise"))

def test_set_data_complete_no_warning(logs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _ = BaseSurvey(logs)


# tests for the func get_timerange
def test_get_timerange(survey):
    assert list(survey.get_timerange()) == [1., 4.]


# tests for the func date_range
def test_date_range(survey):
    assert survey.date_range == (1., 4.)


# tests for the func nfields
def test_nfields_from_data(survey):
    # no nfields set: max of data["fieldid"] is used, with a warning.
    with pytest.warns(UserWarning):
        nfields = survey.nfields
    assert nfields == 30


# tests for the func radec_to_fieldid
def test_radec_to_fieldid_not_implemented(survey):
    with pytest.raises(NotImplementedError):
        survey.radec_to_fieldid([10, 20])


# tests for the func show
def test_show_not_implemented(survey):
    with pytest.raises(NotImplementedError):
        survey.show()


# tests for the func get_night_boundary
def get_survey_at(times_of_day, ndays=30):
    """ survey observing at the given times of day (fraction of the UT day), every day """
    mjd = (np.arange(ndays)[:, None] + np.asarray(times_of_day)[None, :]).ravel()
    return BaseSurvey(pandas.DataFrame({"mjd": mjd, "band": "g", "skynoise": 1., "gain": 1., "zp": 25.}))

def test_get_night_boundary_from_logs():
    # observing from 1h to 9h UT: the daytime is from 9h to 25h UT, its middle at 17h UT
    survey = get_survey_at(np.linspace(1, 9, 50) / 24)
    assert np.isclose(survey.get_night_boundary(), 17 / 24, atol=2 / 1440) # 2 minutes (1 minute bins)

def test_get_night_boundary_daytime_across_midnight():
    # observing from 14h to 22h UT: the daytime (22h to 14h) crosses 0h UT, its middle at 6h UT
    survey = get_survey_at(np.linspace(14, 22, 50) / 24)
    assert np.isclose(survey.get_night_boundary(), 6 / 24, atol=2 / 1440)

def test_get_night_boundary_longitude(survey):
    # local mean noon: 12h UT at longitude 0, 12h + 70.75/15 h UT at longitude -70.75 (Rubin)
    assert np.isclose(survey.get_night_boundary(longitude=0), 0.5)
    assert np.isclose(survey.get_night_boundary(longitude=-70.75), (12 + 70.75 / 15) / 24)

def test_get_night_boundary_all_day():
    # observations at all times of day (e.g. space telescope): the longitude is needed
    survey = get_survey_at(np.arange(0, 1, 1 / 1440))
    with pytest.raises(ValueError):
        survey.get_night_boundary()


# tests for the func show_nexposures
def get_nexposures_shown(fig):
    """ number of exposures per bar (night) of each band shown, as {band: heights} """
    ax = fig.axes[0]
    return {container_.get_label(): np.array([bar_.get_height() for bar_ in container_])
            for container_ in ax.containers}

def test_show_nexposures_one_row_per_exposure():
    # no expid (e.g. LSST visits): each row is one exposure.
    # observing from 23h to 1h UT: 0h UT is in the night, which must not be split.
    survey = get_survey_at(np.array([23, 24.5]) / 24, ndays=5)
    shown = get_nexposures_shown(survey.show_nexposures(boundary=0.5))
    assert list(shown) == ["g"]
    np.testing.assert_array_equal(shown["g"], [2, 2, 2, 2, 2]) # 5 nights of 2 exposures (6 UT days)

def test_show_nexposures_expid():
    # several rows per exposure (e.g. ZTF quadrants): exposures counted once
    data = pandas.DataFrame({"mjd": [0.1, 0.1, 0.2, 0.2, 1.1], "band": ["g", "g", "r", "r", "g"],
                             "expid": [1, 1, 2, 2, 3], "skynoise": 1., "gain": 1., "zp": 25.})
    shown = get_nexposures_shown(BaseSurvey(data).show_nexposures(boundary=0.5))
    np.testing.assert_array_equal(shown["g"], [1, 1])
    np.testing.assert_array_equal(shown["r"], [1, 0])

def test_show_nexposures_bands_and_total():
    survey = get_survey_at(np.array([1, 2]) / 24, ndays=3)
    shown = get_nexposures_shown(survey.show_nexposures(bands=["r", "g"], boundary=0.5))
    assert list(shown) == ["r", "g"]
    np.testing.assert_array_equal(shown["r"], [0, 0, 0]) # band not observed: 0
    fig = survey.show_nexposures(perband=False, boundary=0.5)
    assert sum(bar_.get_height() for bar_ in fig.axes[0].patches) == len(survey.data)

def test_show_nexposures_few_exposures_ylim():
    survey = get_survey_at(np.array([1]) / 24, ndays=1)
    assert survey.show_nexposures(boundary=0.5).axes[0].get_ylim()[1] >= 1

def test_show_nexposures_invalid_exposure_key(survey):
    with pytest.raises(ValueError):
        survey.show_nexposures(exposure_key="unknown")

def test_show_nexposures_ccdid_warns(logs):
    with pytest.warns(UserWarning, match="exposure_key"):
        BaseSurvey(logs.assign(ccdid=1)).show_nexposures(boundary=0.5)

def test_show_nexposures_no_daytime_warns():
    survey = get_survey_at(np.arange(0, 1, 1 / 1440), ndays=2)
    with pytest.warns(UserWarning, match="0h UT"):
        survey.show_nexposures()

def test_show_nexposures_ybreak():
    # 1 exposure per night, and 50 on the last night: the y-axis is broken at 5
    mjd = np.concatenate([np.arange(5) + 0.1, 5.1 + np.arange(50) * 0.001])
    survey = BaseSurvey(pandas.DataFrame({"mjd": mjd, "band": "g", "skynoise": 1., "gain": 1., "zp": 25.}))
    ax = survey.show_nexposures(ybreak=5, boundary=0.5).axes[0]
    assert ax.get_yscale() == "function"
    assert ax.get_ylim()[1] >= 50
    # 0 to 5 in the lower 70% of the axis, the rest above
    to_axes = lambda y_: ax.transLimits.transform(ax.transScale.transform([[0, y_]]))[0, 1]
    assert np.isclose(to_axes(5), 0.7)
    assert np.isclose(to_axes(2.5), 0.35)

def test_show_nexposures_ybreak_not_needed():
    survey = get_survey_at(np.array([1, 2]) / 24, ndays=3)
    ax = survey.show_nexposures(ybreak=10, boundary=0.5).axes[0]
    assert ax.get_yscale() == "linear", "no night above ybreak: no break"

# tests for the func set_broken_yscale
def test_set_broken_yscale_invalid():
    import matplotlib.pyplot as plt
    from skysurvey.survey.core import set_broken_yscale
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        set_broken_yscale(ax, ybreak=10, ymax=5)
    plt.close(fig)
