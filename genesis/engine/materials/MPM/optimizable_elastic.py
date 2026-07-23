import gstaichi as ti

import genesis as gs

from .elastic import Elastic


@ti.data_oriented
class OptimizableElastic(Elastic):
    """Elastic MPM material with differentiable ``E``, ``nu`` and density ``rho``."""

    def __init__(self, E=3e5, nu=0.2, rho=1000.0, sampler="pbs", model="corotation"):
        if E <= 0.0:
            raise ValueError("Young's modulus must be positive.")
        if not -1.0 < nu < 0.5:
            raise ValueError("Poisson ratio must lie strictly between -1 and 0.5.")
        if rho <= 0.0:
            raise ValueError("Density must be positive.")
        super().__init__(E=E, nu=nu, rho=rho, sampler=sampler, model=model)
        self._E_field = ti.field(dtype=gs.ti_float, shape=(), needs_grad=True)
        self._nu_field = ti.field(dtype=gs.ti_float, shape=(), needs_grad=True)
        self._rho_field = ti.field(dtype=gs.ti_float, shape=(), needs_grad=True)
        self.set_elastic_parameters(E=E, nu=nu, rho=rho)

    def set_elastic_parameters(self, *, E: float, nu: float, rho: float | None = None) -> None:
        """Set differentiable elastic parameters for the next rollout."""
        E = float(E)
        nu = float(nu)
        rho = self._rho if rho is None else float(rho)
        if E <= 0.0:
            raise ValueError("Young's modulus must be positive.")
        if not -1.0 < nu < 0.5:
            raise ValueError("Poisson ratio must lie strictly between -1 and 0.5.")
        if rho <= 0.0:
            raise ValueError("Density must be positive.")
        self._E = E
        self._nu = nu
        self._rho = rho
        self._mu = E / (2.0 * (1.0 + nu))
        self._lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        self._E_field[None] = E
        self._nu_field[None] = nu
        self._rho_field[None] = rho

    def set_youngs_modulus(self, E: float) -> None:
        """Set E while preserving the current Poisson ratio."""
        self.set_elastic_parameters(E=E, nu=self._nu)

    def set_poissons_ratio(self, nu: float) -> None:
        """Set Poisson ratio while preserving the current Young's modulus."""
        self.set_elastic_parameters(E=self._E, nu=nu)

    def set_density(self, rho: float) -> None:
        """Set density while preserving the current elastic moduli."""
        self.set_elastic_parameters(E=self._E, nu=self._nu, rho=rho)

    @property
    def youngs_modulus_grad(self) -> float:
        """Return d(loss)/dE from Genesis's actual MPM backward pass."""
        return float(self._E_field.grad[None])

    @property
    def poissons_ratio_grad(self) -> float:
        """Return d(loss)/d(nu) from Genesis's actual MPM backward pass."""
        return float(self._nu_field.grad[None])

    @property
    def density_grad(self) -> float:
        """Return d(loss)/d(rho) from Genesis's actual MPM backward pass."""
        return float(self._rho_field.grad[None])

    @ti.func
    def get_density(self):
        """Return differentiable density for per-substep particle mass."""
        return self._rho_field[None]

    def reset_parameter_grad(self) -> None:
        self._E_field.grad[None] = 0.0
        self._nu_field.grad[None] = 0.0
        self._rho_field.grad[None] = 0.0

    def reset_grad(self) -> None:
        self.reset_parameter_grad()

    @ti.func
    def update_stress_corotation(self, U, S, V, F_tmp, F_new, J, Jp, actu, m_dir):
        nu = self._nu_field[None]
        mu = self._E_field[None] / (2.0 * (1.0 + nu))
        lam = self._E_field[None] * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return 2.0 * mu * (F_new - U @ V.transpose()) @ F_new.transpose() + ti.Matrix.identity(
            gs.ti_float, 3
        ) * lam * J * (J - 1.0)

    @ti.func
    def update_stress_neohooken(self, U, S, V, F_tmp, F_new, J, Jp, actu, m_dir):
        nu = self._nu_field[None]
        mu = self._E_field[None] / (2.0 * (1.0 + nu))
        lam = self._E_field[None] * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return mu * (F_tmp @ F_tmp.transpose()) + ti.Matrix.identity(gs.ti_float, 3) * (lam * ti.log(J) - mu)
