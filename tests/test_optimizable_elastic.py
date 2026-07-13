import pytest


def test_optimizable_elastic_exposes_a_positive_youngs_modulus():
    import genesis as gs

    gs.init(backend=gs.gpu, logging_level="error")

    material = gs.materials.MPM.OptimizableElastic(E=2500.0, nu=0.3, rho=200.0)

    assert material.E == pytest.approx(2500.0)
    material.set_youngs_modulus(4000.0)
    assert material.E == pytest.approx(4000.0)

    with pytest.raises(ValueError, match="positive"):
        material.set_youngs_modulus(0.0)
