"""Mass-resolved contributions of each mixture component: p(m_1) eta_k(m_1).

Every model in this project has the form

    p(m_1, q, spins) = p(m_1) sum_k eta_k(m_1) p_k(q, spins),

with sum_k eta_k(m_1) = 1 at every m_1. ComponentMassContributions evaluates
f_k(m_1) = p(m_1) eta_k(m_1) and integrates it over mass ranges:

    integral(params, (lo, hi))[k] = int_lo^hi p(m_1) eta_k(m_1) dm_1

Because the eta_k sum to one, the K integrals sum to P(lo < m_1 < hi): the
vector is a simplex scaled by the population's probability in that range.
normalize=True divides that factor out, giving the relative abundance of each
component among BBHs with lo < m_1 < hi. Over the full mass range
(m_min, m_max) the scale is ~1, and the integrals are the component fractions
w_k = int p(m_1) eta_k(m_1) dm_1 used to build mass-marginalised PPDs.

Integrals use a log-spaced grid and the trapezoid rule in u = ln m_1, so the
integrand carries the Jacobian dm_1/du = m_1 (see _jacobian).

Hyperparameters can be one draw (a dict of scalars) or many: a dict of
(D,) arrays or a DataFrame of hyperposterior samples. Batched inputs return an
extra leading axis of length D.
"""
import jax
import jax.numpy as jnp
import numpy as np

MASS_KEY = "mass_1_source"


class ComponentMassContributions:
    """p(m_1) eta_k(m_1) for every mixture component k, and its mass integrals.

    Parameters
    ----------
    mass_model
        Primary-mass model; mass_model(data, params) returns p(m_1) on data[MASS_KEY].
    mixing_model
        Fraction model; mixing_model.weights_normalized(data, params) returns
        eta_k(m_1) with shape (N, K).
    m_min, m_max
        Mass range of the default log grid (and of the mass model's normalisation).
    n_grid
        Number of log-spaced grid points used for evaluation and integration.
    chunk_size
        Hyperposterior draws evaluated at once for batched inputs (bounds memory:
        chunk_size * K * n_grid floats).
    """

    def __init__(self, mass_model, mixing_model, m_min=3.0, m_max=300.0, n_grid=600, chunk_size=2000):
        if not 0 < m_min < m_max:
            raise ValueError(f"need 0 < m_min < m_max, got {m_min}, {m_max}")
        self.mass_model = mass_model
        self.mixing_model = mixing_model
        self.m_min = float(m_min)
        self.m_max = float(m_max)
        self.n_grid = int(n_grid)
        self.chunk_size = int(chunk_size)
        self.grid = self.log_grid(self.m_min, self.m_max)
        self.hyper_var_names = sorted(
            set(mass_model.hyper_var_names) | set(mixing_model.hyper_var_names)
        )

    # ------------------------------------------------------------------ grids

    def log_grid(self, m_lo, m_hi, n_grid=None):
        """{'mass_1_source': (N,) array} of log-spaced masses from m_lo to m_hi."""
        n_grid = self.n_grid if n_grid is None else int(n_grid)
        return {MASS_KEY: jnp.geomspace(float(m_lo), float(m_hi), n_grid)}

    @staticmethod
    def _jacobian(grid):
        """dm_1/du at each grid point, for u = ln m_1 (the log grid's uniform coordinate)."""
        return grid[MASS_KEY]

    # ------------------------------------------------------------ evaluation

    def _params(self, params):
        """Hyperparameters as {name: jnp array}, and whether they are batched."""
        if hasattr(params, "columns"):  # DataFrame of hyperposterior draws
            params = {name: params[name].to_numpy() for name in params.columns}
        missing = [name for name in self.hyper_var_names if name not in params]
        if missing:
            raise KeyError("Missing hyperparameters: " + ", ".join(missing))
        arrays = {name: jnp.asarray(params[name]) for name in self.hyper_var_names}
        if any(value.ndim > 1 for value in arrays.values()):
            raise ValueError("hyperparameters must be scalars or 1-D arrays over draws")
        lengths = {value.shape[0] for value in arrays.values() if value.ndim == 1}
        if len(lengths) > 1:
            raise ValueError(f"hyperparameter arrays have different numbers of draws: {sorted(lengths)}")
        if not lengths:
            return arrays, False
        # a batch may mix per-draw arrays with shared scalars (e.g. a fixed mmax)
        n_draws = lengths.pop()
        arrays = {name: jnp.broadcast_to(value, (n_draws,)) for name, value in arrays.items()}
        return arrays, True

    def _evaluate_one(self, grid, params):
        mass_density = self.mass_model(grid, params)                       # (N,)
        fractions = self.mixing_model.weights_normalized(grid, params)     # (N, K)
        return (mass_density[:, None] * fractions).T                       # (K, N)

    def evaluate(self, grid=None, params=None):
        """p(m_1) eta_k(m_1) on grid[MASS_KEY].

        Returns shape (K, N) for one hyperparameter draw, (D, K, N) for D draws.
        grid defaults to the class's log grid from m_min to m_max.
        """
        grid = self.grid if grid is None else {MASS_KEY: jnp.asarray(grid[MASS_KEY])}
        arrays, batched = self._params(params)
        if not batched:
            return np.asarray(self._evaluate_one(grid, arrays))
        n_draws = len(next(iter(arrays.values())))
        evaluate_many = jax.vmap(lambda p: self._evaluate_one(grid, p))
        chunks = [
            np.asarray(evaluate_many({k: v[start:start + self.chunk_size] for k, v in arrays.items()}))
            for start in range(0, n_draws, self.chunk_size)
        ]
        return np.concatenate(chunks, axis=0)

    # ------------------------------------------------------------ integration

    def _integrate_on_grid(self, values, grid):
        """int f dm_1 = int f(m_1) m_1 du, trapezoid rule in u = ln m_1."""
        u = np.log(np.asarray(grid[MASS_KEY]))
        return np.trapezoid(values * np.asarray(self._jacobian(grid)), u, axis=-1)

    def integral(self, params, mass_range=None, normalize=False):
        """int_{m_lo}^{m_hi} p(m_1) eta_k(m_1) dm_1 for each component k.

        mass_range=(m_lo, m_hi) defaults to (m_min, m_max). Returns shape (K,)
        for one draw, (D, K) for D draws. The K values sum to
        P(m_lo < m_1 < m_hi); with normalize=True they are divided by that sum,
        giving each component's relative abundance within the range.
        """
        m_lo, m_hi = (self.m_min, self.m_max) if mass_range is None else mass_range
        if not self.m_min <= m_lo < m_hi <= self.m_max:
            raise ValueError(
                f"mass_range {mass_range} must lie within ({self.m_min}, {self.m_max}), "
                "the range the mass model is normalised over"
            )
        grid = self.log_grid(m_lo, m_hi)
        integrals = self._integrate_on_grid(self.evaluate(grid, params), grid)
        if normalize:
            integrals = integrals / integrals.sum(axis=-1, keepdims=True)
        return integrals

    def population_fraction(self, params, mass_range=None):
        """Fraction of ALL BBHs that have m_lo < m_1 < m_hi and are in component k.

        integral(params, mass_range) divided by the total over (m_min, m_max)
        for the same draw, so that the full range sums to exactly 1. Evaluated,
        p(m_1) integrates to 1 only to within a few per cent (0.96-1.05 across
        the fiducial draws); this removes that error. Shape (K,) or (D, K); the
        sum over k is the fraction of all BBHs in the range.
        """
        total = self.probability(params)
        return self.integral(params, mass_range) / np.asarray(total)[..., None]

    def probability(self, params, mass_range=None):
        """P(m_lo < m_1 < m_hi) = sum_k of integral(...): shape () or (D,)."""
        return self.integral(params, mass_range).sum(axis=-1)

    def component_fractions(self, params):
        """w_k = int p(m_1) eta_k(m_1) dm_1 over (m_min, m_max), normalised to sum to 1."""
        return self.integral(params, normalize=True)
