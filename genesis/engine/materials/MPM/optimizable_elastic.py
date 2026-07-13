import gstaichi as ti

import genesis as gs

from .elastic import Elastic


@ti.data_oriented
class OptimizableElastic(Elastic):
    """An elastic MPM material whose Young's modulus has a Taichi gradient.

    ``Elastic`` keeps Lamé coefficients as Python scalars, so an MPM backward
    pass cannot differentiate with respect to Young's modulus.  This material
    stores E, mu, and lambda in scalar Taichi fields instead.  Callers update
    E between scene resets and read ``youngs_modulus_grad`` after a backward
    pass.
    """

    def __init__(self, E=3e5, nu=0.2, rho=1000.0, sampler="pbs", model="corotation"):
        if E <= 0.0:
            raise ValueError("Young's modulus must be positive.")
        super().__init__(E=E, nu=nu, rho=rho, sampler=sampler, model=model)
        self._E_field = ti.field(dtype=gs.ti_float, shape=(), needs_grad=True)
        self._mu_field = ti.field(dtype=gs.ti_float, shape=(), needs_grad=True)
        self._lam_field = ti.field(dtype=gs.ti_float, shape=(), needs_grad=True)
        self.set_youngs_modulus(E)

    def set_youngs_modulus(self, E: float) -> None:
        """Set a positive Young's modulus for the next differentiable rollout."""
        E = float(E)
        if E <= 0.0:
            raise ValueError("Young's modulus must be positive.")
        self._E = E
        self._mu = E / (2.0 * (1.0 + self._nu))
        self._lam = E * self._nu / ((1.0 + self._nu) * (1.0 - 2.0 * self._nu))
        self._E_field[None] = self._E
        self._mu_field[None] = self._mu
        self._lam_field[None] = self._lam

    @property
    def youngs_modulus_grad(self) -> float:
        """Return d(loss)/dE accumulated by the latest Genesis backward pass."""
        dmu_dE = 1.0 / (2.0 * (1.0 + self._nu))
        dlam_dE = self._nu / ((1.0 + self._nu) * (1.0 - 2.0 * self._nu))
        return float(self._mu_field.grad[None]) * dmu_dE + float(self._lam_field.grad[None]) * dlam_dE

    def reset_parameter_grad(self) -> None:
        """Clear material-parameter gradients before a new rollout."""
        self._E_field.grad[None] = 0.0
        self._mu_field.grad[None] = 0.0
        self._lam_field.grad[None] = 0.0

    def reset_grad(self) -> None:
        """Participate in the solver-wide differentiable-state reset."""
        self.reset_parameter_grad()

    @ti.func
    def update_stress_corotation(self, U, S, V, F_tmp, F_new, J, Jp, actu, m_dir):
        stress = 2 * self._mu_field[None] * (F_new - U @ V.transpose()) @ F_new.transpose() + ti.Matrix.identity(
            gs.ti_float, 3
        ) * self._lam_field[None] * J * (J - 1)
        return stress

    @ti.func
    def update_stress_neohooken(self, U, S, V, F_tmp, F_new, J, Jp, actu, m_dir):
        stress = self._mu_field[None] * (F_tmp @ F_tmp.transpose()) + ti.Matrix.identity(gs.ti_float, 3) * (
            self._lam_field[None] * ti.log(J) - self._mu_field[None]
        )
        return stress
