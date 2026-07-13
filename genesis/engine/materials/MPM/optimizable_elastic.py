import gstaichi as ti

import genesis as gs

from .elastic import Elastic


@ti.data_oriented
class OptimizableElastic(Elastic):
    """Elastic MPM material with Young's modulus as a differentiable Taichi scalar."""

    def __init__(self, E=3e5, nu=0.2, rho=1000.0, sampler="pbs", model="corotation"):
        if E <= 0.0:
            raise ValueError("Young's modulus must be positive.")
        super().__init__(E=E, nu=nu, rho=rho, sampler=sampler, model=model)
        self._E_field = ti.field(dtype=gs.ti_float, shape=(), needs_grad=True)
        self.set_youngs_modulus(E)

    def set_youngs_modulus(self, E: float) -> None:
        """Set E for the next rollout; E remains the sole differentiable material field."""
        E = float(E)
        if E <= 0.0:
            raise ValueError("Young's modulus must be positive.")
        self._E = E
        self._mu = E / (2.0 * (1.0 + self._nu))
        self._lam = E * self._nu / ((1.0 + self._nu) * (1.0 - 2.0 * self._nu))
        self._E_field[None] = E

    @property
    def youngs_modulus_grad(self) -> float:
        """Return d(loss)/dE from Genesis's actual MPM backward pass."""
        return float(self._E_field.grad[None])

    def reset_parameter_grad(self) -> None:
        self._E_field.grad[None] = 0.0

    def reset_grad(self) -> None:
        self.reset_parameter_grad()

    @ti.func
    def update_stress_corotation(self, U, S, V, F_tmp, F_new, J, Jp, actu, m_dir):
        mu = self._E_field[None] / (2.0 * (1.0 + self._nu))
        lam = self._E_field[None] * self._nu / ((1.0 + self._nu) * (1.0 - 2.0 * self._nu))
        return 2.0 * mu * (F_new - U @ V.transpose()) @ F_new.transpose() + ti.Matrix.identity(
            gs.ti_float, 3
        ) * lam * J * (J - 1.0)

    @ti.func
    def update_stress_neohooken(self, U, S, V, F_tmp, F_new, J, Jp, actu, m_dir):
        mu = self._E_field[None] / (2.0 * (1.0 + self._nu))
        lam = self._E_field[None] * self._nu / ((1.0 + self._nu) * (1.0 - 2.0 * self._nu))
        return mu * (F_tmp @ F_tmp.transpose()) + ti.Matrix.identity(gs.ti_float, 3) * (lam * ti.log(J) - mu)
