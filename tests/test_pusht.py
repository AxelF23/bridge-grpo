"""Functional checks for PushT bridge estimators without a simulator or GPU."""

import unittest
from importlib.util import find_spec

if find_spec("torch") is not None:
    import torch

    from bridge_grpo.pusht.bridge import Bridge, kl, log_ratio
    from bridge_grpo.pusht.controllers import fit_corrector, leave_one_out, potential
    from bridge_grpo.pusht.probe import weighted_sliced_w1
    from bridge_grpo.pusht.simulator import sample_branch_groups


@unittest.skipUnless(find_spec("torch") is not None, "PushT requires PyTorch")
class PushTMathTest(unittest.TestCase):
    def setUp(self):
        self.model = Bridge(horizon=2, steps=4, sigma=0.5, width=8, features=4)
        self.rng = torch.Generator().manual_seed(7)

    def test_branching_shares_only_the_prefix(self):
        condition = torch.zeros((8, self.model.condition_dim))
        path, weights, steps = sample_branch_groups(self.model, condition, self.rng, group=4)
        self.assertEqual(steps, 26)
        branched = torch.where(weights[:, 0] == 0)[0]
        self.assertEqual(len(branched), 4)
        prefix = path.states[branched, :3]
        torch.testing.assert_close(prefix, prefix[:1].expand_as(prefix))
        self.assertFalse(torch.allclose(path.states[branched[0], 3], path.states[branched[1], 3]))
        torch.testing.assert_close(weights[:, :2].mean(0), torch.ones(2))
        torch.testing.assert_close(weights[:, 2:], torch.ones((8, 2)))

    def test_adjoint_matches_explicit_frozen_drift_jacobian(self):
        def linear_drift(x, t, condition, reverse=False):
            return 2 * x

        self.model.drift = linear_drift
        condition = torch.zeros((2, self.model.condition_dim))
        path = self.model.sample(condition, self.rng, trace=True)
        terminal = torch.ones_like(path.endpoint)
        actual = self.model.lean_adjoint(path, condition, terminal)
        expected = 0.25 * torch.tensor([1.5**3, 1.5**2, 1.5, 1])
        torch.testing.assert_close(actual, expected[None, :, None].expand_as(actual))

    def test_corrector_is_gradient_of_its_potential(self):
        endpoint = torch.randn((256, self.model.dim), generator=self.rng)
        condition = torch.randn((256, self.model.condition_dim), generator=self.rng)
        coefficients = torch.randn(
            (self.model.dim, self.model.condition_dim + 2), generator=self.rng
        )
        desired = (
            torch.cat((torch.ones((len(endpoint), 1)), condition), dim=1) @ coefficients[:, :-1].T
        )
        desired += endpoint * coefficients[:, -1]
        initial = endpoint + self.model.sigma**2 * desired
        fitted = fit_corrector(self.model, condition, initial, endpoint, ridge=1e-6)
        endpoint.requires_grad_()
        (gradient,) = torch.autograd.grad(potential(endpoint, condition, fitted).sum(), endpoint)
        torch.testing.assert_close(gradient, desired, atol=2e-5, rtol=2e-5)

    def test_leave_one_out_and_log_ratio(self):
        values = torch.tensor([[[1.0, 5.0], [3.0, 1.0], [8.0, 0.0]]])
        torch.testing.assert_close(
            leave_one_out(values), torch.tensor([[[-4.5, 4.5], [-1.5, -1.5], [6.0, -3.0]]])
        )
        zero = torch.zeros((2, 3))
        torch.testing.assert_close(log_ratio(zero, torch.ones_like(zero)), kl(zero))

    def test_weighted_endpoint_wasserstein(self):
        generated = torch.tensor([[[0.0], [2.0]]])
        reference = torch.tensor([[[0.0], [2.0]]])
        direction = torch.ones((1, 1))
        value = weighted_sliced_w1(generated, reference, torch.tensor([[0.75, 0.25]]), direction)
        torch.testing.assert_close(value, torch.tensor([0.5]))
