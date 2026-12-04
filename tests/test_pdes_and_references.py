import numpy as np
import pytest
import torch
from problems import ALL, BURGERS, HEAT, POISSON, WAVE

from diagfid.pdes import heat2d, make_problem, poisson2d, wave1d
from diagfid.reference.references import build_reference
from diagfid.reference.spectral import burgers_cole_hopf, burgers_operators, solve_periodic
from diagfid.utils.autodiff import partials

EXACT = {
    "poisson2d": (POISSON, poisson2d.manufactured_solution),
    "heat2d": (HEAT, heat2d.exact_solution),
    "wave1d": (WAVE, wave1d.exact_solution),
}


@pytest.mark.parametrize("family", sorted(EXACT))
def test_exact_solutions_satisfy_pde_and_data(family, gen):
    params, exact = EXACT[family]
    pb = make_problem(family, params)

    def u(X):
        return exact(params, X)

    X = pb.sample_interior(500, gen, torch.float64, "cpu")
    assert pb.residual(u, X).abs().max() < 1e-9
    Xb = pb.sample_boundary(200, gen, torch.float64, "cpu")
    assert (u(Xb) - pb.dirichlet_value(Xb)).abs().max() < 1e-12
    if pb.time_order >= 1:
        X0 = pb.sample_initial(200, gen, torch.float64, "cpu")
        assert (u(X0) - pb.initial_value(X0)).abs().max() < 1e-12
    if pb.time_order == 2:
        d0 = partials(u, X0, pb.domain.names, {"u_t"})
        assert d0["u_t"].abs().max() < 1e-10


@pytest.mark.parametrize("family", sorted(ALL))
def test_loss_terms_are_finite(family, gen):
    pb = make_problem(family, ALL[family])
    net = torch.nn.Sequential(torch.nn.Linear(pb.domain.dim, 8), torch.nn.Tanh(),
                              torch.nn.Linear(8, 1))
    batch = {
        "interior": pb.sample_interior(64, gen, torch.float64, "cpu"),
        "boundary": pb.sample_boundary(32, gen, torch.float64, "cpu"),
        "periodic": pb.sample_periodic(32, gen, torch.float64, "cpu"),
        "initial": pb.sample_initial(32, gen, torch.float64, "cpu"),
    }
    terms, r = pb.loss_terms(lambda X: net(X).squeeze(-1), batch)
    assert r.shape == (64,)
    assert all(torch.isfinite(v) for v in terms.values())
    expected = {"res"} | ({"bc"} if pb.dirichlet_dims else set())
    expected |= {"per"} if pb.periodic_dims else set()
    if pb.time_order >= 1:
        expected |= {"ic"}
    if pb.time_order == 2:
        expected |= {"ict"}
    assert set(terms) == expected


def test_spectral_burgers_matches_cole_hopf():
    nu, T = 0.05, 0.5
    lin, nl = burgers_operators(nu)
    sol = solve_periodic(lambda x: -np.sin(np.pi * x), lin, nl, -1.0, 2.0, 256, T, 1e-3, 5)
    exact = burgers_cole_hopf(sol.x, T, nu, n_quad=300)
    assert np.abs(sol.u[-1] - exact).max() < 1e-8


def test_spectral_reference_reports_accuracy():
    ref = build_reference("burgers1d", BURGERS, {"nx": 64, "nt": 11, "N": 256, "dt": 1e-3})
    assert ref.values.shape == (64, 11)
    assert ref.accuracy < 1e-8
    np.testing.assert_allclose(ref.values[:, 0], -np.sin(np.pi * ref.axes[0]) + 0.3 * np.sin(
        2 * np.pi * ref.axes[0] + 0.5), atol=1e-12)


def test_allen_cahn_reference_converges():
    params = {"D": 1e-3, "gamma": 3.0, "T": 0.5, "ic_shape": "cos", "scale": 0.8}
    ref = build_reference("allen_cahn1d", params, {"nx": 64, "nt": 11, "N": 512, "dt": 1e-3})
    assert ref.accuracy < 1e-7
