"""The principal-point prior's gradient and Hessian against autograd."""

import torch

from epo.lm_helpers.prior import principal_point_prior


def test_principal_point_prior_matches_autograd():
    """``g`` is the cost's gradient and ``H`` its (diagonal) Hessian, per axis."""
    gen = torch.Generator().manual_seed(0)
    C, off, n = 3, 7, 30
    ref = torch.randn(C, 2, generator=gen, dtype=torch.float64)
    weight = torch.rand(C, generator=gen, dtype=torch.float64) + 0.1
    for axes in ([0, 1], [0], [1]):
        c = torch.randn(C, 2, generator=gen, dtype=torch.float64, requires_grad=True)
        cost, H, g = principal_point_prior({"c": c}, ref, weight, axes, n, off)
        (grad,) = torch.autograd.grad(cost, c)

        def prior_cost(x, ax=axes):
            return principal_point_prior({"c": x}, ref, weight, ax, n, off)[0]

        hess = torch.autograd.functional.hessian(prior_cost, c.detach())
        hess = hess.reshape(2 * C, 2 * C)
        g_ref = torch.zeros(n, dtype=torch.float64)
        H_ref = torch.zeros(n, dtype=torch.float64)
        for a in (0, 1):
            g_ref[off + a * C : off + (a + 1) * C] = grad[:, a]
            # hess is indexed (camera, axis) x (camera, axis); its diagonal
            # holds every second derivative of a separable quadratic.
            H_ref[off + a * C : off + (a + 1) * C] = hess.diagonal().view(C, 2)[:, a]
        torch.testing.assert_close(g, g_ref)
        torch.testing.assert_close(H, H_ref)
        assert torch.count_nonzero(hess - torch.diag(hess.diagonal())) == 0


if __name__ == "__main__":
    test_principal_point_prior_matches_autograd()
    print("ok")


def test_principal_point_prior_cost_is_the_indexed_sum():
    """The prior's cost over the moving axes, as ``d[:, axes]`` gives it, bit for bit."""
    g = torch.Generator().manual_seed(3)
    c = torch.randn(3, 2, generator=g, dtype=torch.float64)
    ref = torch.randn(3, 2, generator=g, dtype=torch.float64)
    weight = torch.rand(3, generator=g, dtype=torch.float64)
    for axes in ([0, 1], [0], [1]):
        cost = principal_point_prior({"c": c}, ref, weight, axes, 20, 4, False)[0]
        expect = 0.5 * (weight[:, None] * (c - ref)[:, axes] ** 2).sum()
        assert torch.equal(cost, expect), axes
