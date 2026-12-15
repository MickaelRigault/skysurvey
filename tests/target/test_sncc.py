import numpy as np
import pytest
from skysurvey.target.sncc import CC_RATE, CC_FRACTIONS, boyne_rate, VincenziModels, SnanaModels, SNeII, SNeIIn, SNeIIb, SNeIb, SNeIc, SNeIcBL
from unittest.mock import patch


# tests for the class VincenziModels
def test_vincenzimodels_attributes():
    class DummyVincenzi(VincenziModels):
        _KIND = "Dummy"

        def set_template(self, templates):
            self._template = templates

    vincenzi = DummyVincenzi()

    assert vincenzi._KIND == "Dummy"
    assert vincenzi._TEMPLATES == "complex"
    assert np.isnan(vincenzi._RATE)

def test_vincenzimodels_template_property(monkeypatch):
    class DummyVincenzi(VincenziModels):
        _KIND = "DummyVincenzi"

        def set_template(self, templates):
            self._template = templates

    vincenzi = DummyVincenzi()

    with patch("skysurvey.target.sncc.get_sncosmo_sourcenames") as mock_get:
        mock_get.return_value = ["vincenzi_template1", "vincenzi_template2"]
        template = vincenzi.template

        mock_get.assert_called_once_with(vincenzi._KIND, startswith="v19", endswith="corr")
        assert template == ["vincenzi_template1", "vincenzi_template2"]
        assert vincenzi.template == ["vincenzi_template1", "vincenzi_template2"]

# tests for the class SnanaModels 
def test_snanamodels_template_property(monkeypatch):
    class DummySnana(SnanaModels):
        _KIND = "DummySnana"

        def set_template(self, templates):
            self._template = templates

    snana = DummySnana()

    with patch("skysurvey.target.sncc.get_sncosmo_sourcenames") as mock_get:
        mock_get.return_value = ["snana_template1", "snana_template2"]
        template = snana.template

        mock_get.assert_called_once_with(snana._KIND, startswith="snana", endswith="")
        assert template == ["snana_template1", "snana_template2"]
        assert snana.template == ["snana_template1", "snana_template2"]

# tests for the class SNeII
def test_sneii_instantiation():
    sneii = SNeII()

    assert sneii.__class__.__name__ == "SNeII"

def test_sneii_attributes():
    sneii = SNeII()

    assert hasattr(sneii, "_KIND")
    assert sneii._KIND == "SN II"

    assert hasattr(sneii, "_RATE")
    assert np.isclose(sneii._RATE(0.5), boyne_rate(0.5) * 0.6732)

    assert hasattr(sneii, "_MAGABS")
    assert sneii._MAGABS == (-16.59, 0.97)

# tests for the class SNeIIn
def test_sneiin_instantiation():
    sneiin = SNeIIn()

    assert sneiin.__class__.__name__ == "SNeIIn"

def test_sneiin_attributes():
    sneiin = SNeIIn()

    assert hasattr(sneiin, "_KIND")
    assert sneiin._KIND == "SN IIn"

    assert hasattr(sneiin, "_RATE")
    assert np.isclose(sneiin._RATE(0.5), boyne_rate(0.5) * 0.0394)

    assert hasattr(sneiin, "_MAGABS")
    assert sneiin._MAGABS == (-17.17, 1.14)

# tests for the class SNeIIb
def test_sneiib_instantiation():
    sneiib = SNeIIb()

    assert sneiib.__class__.__name__ == "SNeIIb"

def test_sneiib_attributes():
    sneiib = SNeIIb()

    assert hasattr(sneiib, "_KIND")
    assert sneiib._KIND == "SN IIb"

    assert hasattr(sneiib, "_RATE")
    assert np.isclose(sneiib._RATE(0.5), boyne_rate(0.5) * 0.0901)

    assert hasattr(sneiib, "_MAGABS")
    assert sneiib._MAGABS == (-16.28, 1.05)

# tests for the class SNeIb
def test_sneib_instantiation():
    sneib = SNeIb()

    assert sneib.__class__.__name__ == "SNeIb"

def test_sneib_attributes():
    sneib = SNeIb()

    assert hasattr(sneib, "_KIND")
    assert sneib._KIND == "SN Ib"

    assert hasattr(sneib, "_RATE")
    assert np.isclose(sneib._RATE(0.5), boyne_rate(0.5) * 0.0913)

    assert hasattr(sneib, "_MAGABS")
    assert sneib._MAGABS == (-16.28, 1.08)

# tests for the class SNeIc
def test_sneic_instantiation():
    sneic = SNeIc()

    assert sneic.__class__.__name__ == "SNeIc"

def test_sneic_attributes():
    sneic = SNeIc()

    assert hasattr(sneic, "_KIND")
    assert sneic._KIND == "SN Ic"

    assert hasattr(sneic, "_RATE")
    assert np.isclose(sneic._RATE(0.5), boyne_rate(0.5) * 0.0793)

    assert hasattr(sneic, "_MAGABS")
    assert sneic._MAGABS == (-17.04, 0.87)

# tests for the class SNeIcBL
def test_sneicbl_instantiation():
    sneicbl = SNeIcBL()

    assert sneicbl.__class__.__name__ == "SNeIcBL"

def test_sneicbl_attributes():
    sneicbl = SNeIcBL()

    assert hasattr(sneicbl, "_KIND")
    assert sneicbl._KIND == "SN Ic-BL"

    assert hasattr(sneicbl, "_RATE")
    assert np.isclose(sneicbl._RATE(0.5), boyne_rate(0.5) * 0.0267)

    assert hasattr(sneicbl, "_MAGABS")
    assert sneicbl._MAGABS == (-17.35, 0.91)

# tests for the CC rates and luminosity functions (Perley et al. 2020)
CC_CLASSES = [SNeII, SNeIIn, SNeIIb, SNeIb, SNeIc, SNeIcBL]

def test_cc_fractions_sum_to_one():
    assert np.isclose(np.sum(list(CC_FRACTIONS.values())), 1), "CC family fractions should add up to 1"
    assert [cls._KIND for cls in CC_CLASSES] == list(CC_FRACTIONS), "one fraction per CC family"

def test_cc_rates_sum_to_boyne_rate():
    z = np.linspace(0, 2, 5)
    total = np.sum([cls._RATE(z) for cls in CC_CLASSES], axis=0)
    assert np.allclose(total, boyne_rate(z)), "CC family rates should add up to boyne_rate"

# tests for the func boyne_rate
def test_boyne_rate_matches_perley_at_z0():
    # rescale=0.63 matches the Perley+2020 local CC rate (1.01e5), to 1.5%
    assert CC_RATE == 1.01e5
    assert boyne_rate(0) == pytest.approx(CC_RATE, rel=0.02)

def test_boyne_rate_published():
    assert boyne_rate(0, rescale=1) == 1.58e5
    assert boyne_rate(1, rescale=1) == pytest.approx(1.58e5 * 2**2.85)

def test_boyne_rate_redshift_evolution():
    assert boyne_rate(1.) / boyne_rate(0.) == pytest.approx(2**2.85)
    assert boyne_rate(0.5, fraction=0.1) == pytest.approx(0.1 * boyne_rate(0.5))

def test_boyne_rate_ignores_rate_options():
    # skysurvey passes options like flatten_ndim to any rate function
    assert boyne_rate(0.5, flatten_ndim=True) == boyne_rate(0.5)

@pytest.mark.parametrize("cls", CC_CLASSES)
def test_cc_rate_not_bound_to_instance(cls):
    # the class rate must stay a function of z, also when read from an instance
    target = cls()
    assert np.isclose(target.rate(0.), CC_FRACTIONS[cls._KIND] * boyne_rate(0.))

def test_cc_number_follows_boyne_rate():
    from skysurvey.target.rates import get_ntargets
    data = SNeII.from_draw(nyears=0.05, zmax=0.1, tstart=59_000).data
    expected = get_ntargets(0.1, rate=SNeII._RATE) * 0.05
    assert np.isclose(len(data), expected, atol=1.5), f"{len(data)=} while {expected=:.1f}"

def test_cc_snia_fraction_magnitude_limited():
    """ In a flux-limited sample at low redshift, ~74% of the SNe are SNe Ia (Perley et al. 2020, Table 1).

    Euclidean counts: N ∝ rate * <10^(-0.6 magabs)> (for a Gaussian magabs:
    exp(-k loc + (k scale)^2 / 2), with k = 0.6 ln(10)).
    """
    from skysurvey import SNeIa

    magabs_snia = SNeIa.from_draw(size=20_000, zmax=0.05).data["magabs"]  # 20 000: MC noise < 0.005 on the fraction
    n_snia = SNeIa._RATE(0.) * np.mean(10**(-0.6 * magabs_snia))

    k = 0.6 * np.log(10)
    n_cc = np.sum([cls._RATE(0.) * np.exp(-k * cls._MAGABS[0] + 0.5 * (k * cls._MAGABS[1])**2)
                   for cls in CC_CLASSES])

    assert n_snia / (n_snia + n_cc) == pytest.approx(0.74, abs=0.03), "SN Ia fraction of a flux-limited sample should be ~74%"
