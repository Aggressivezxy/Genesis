import pytest


def test_optimizable_elastic_exposes_a_positive_youngs_modulus():
    import genesis as gs

    gs.init(backend=gs.gpu, logging_level="error")

    material = gs.materials.MPM.OptimizableElastic(E=2500.0, nu=0.3, rho=200.0)

    assert material.E == pytest.approx(2500.0)
    assert material.nu == pytest.approx(0.3)
    assert material.rho == pytest.approx(200.0)
    material.set_youngs_modulus(4000.0)
    assert material.E == pytest.approx(4000.0)
    assert material.nu == pytest.approx(0.3)

    material.set_poissons_ratio(0.25)
    assert material.E == pytest.approx(4000.0)
    assert material.nu == pytest.approx(0.25)

    material.set_elastic_parameters(E=5000.0, nu=0.2)
    assert material.E == pytest.approx(5000.0)
    assert material.nu == pytest.approx(0.2)
    assert material.rho == pytest.approx(200.0)

    material.set_density(350.0)
    assert material.E == pytest.approx(5000.0)
    assert material.nu == pytest.approx(0.2)
    assert material.rho == pytest.approx(350.0)

    material.set_elastic_parameters(E=4500.0, nu=0.25, rho=275.0)
    assert material.rho == pytest.approx(275.0)

    with pytest.raises(ValueError, match="positive"):
        material.set_youngs_modulus(0.0)
    with pytest.raises(ValueError, match="Poisson"):
        material.set_poissons_ratio(0.5)
    with pytest.raises(ValueError, match="Density"):
        material.set_density(0.0)
