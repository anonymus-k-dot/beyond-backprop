"""Parallel counterfactual trial-and-keep."""
import torch
import torch.nn.functional as Fn

from shared.baselines.mlp import C, D, DEV, aug, forward
from shared.baselines.trials import Base, ce_rows, span_noise


class PCTK(Base):
    """Parallel counterfactual trial-and-keep (proposed).
    Per minibatch:
      1. cached forward pass: a = X W1^T, h = relu(a), z = [h,1] W2^T, base loss L0
      2. hidden neurons: perturb every row of W1 independently (D1); for each neuron j the
         logits with ONLY neuron j changed are z + (relu(a_j + X d_j) - h_j) * W2[:, j]
         -> a (B, H, C) tensor of counterfactual logits -> loss L_j for every j
      3. output neurons: perturb every row of W2 independently; logits with only output c
         changed -> loss L_c for every c
      4. keep each neuron's perturbation iff L_j < L0 (resp. L_c < L0); apply all kept ones.
    With wd > 0 each L_j also carries that neuron's penalty change; with anti=True each
    neuron also tries -d_j and keeps the better sign.
    No derivatives are computed anywhere; each decision is an exact objective comparison."""

    def __init__(self, data, H, seed, sigma=0.5, B=256, decay=False, merge_check=False, span=0,
                 wd=0.0, anti=False):
        super().__init__(data, H, seed)
        self.sigma, self.B, self.decay, self.merge_check = sigma, B, decay, merge_check
        self.span = span        # 0: isotropic perturbations; m>0: drawn from span of m batch inputs
        self.wd, self.anti = wd, anti

    @torch.no_grad()
    def step(self):
        X, y = self.batch(self.B)
        g, H, B = self.gen, self.H, self.B
        sig = self.sigma * self.sched()
        a, h, z = forward(self.W1, self.W2, X)
        ha = aug(h)
        L0 = Fn.cross_entropy(z, y)
        # hidden layer: one perturbation per neuron, evaluated in isolation
        if self.span:
            D1 = span_noise(H, X[:self.span], sig * self.s1, g)
        else:
            D1 = sig * self.s1 * torch.randn(H, D + 1, device=DEV, generator=g)
        XD = X @ D1.T                                                       # B x H
        W2h = self.W2[:, :H].T[None, :, :]                                  # 1 x H x C

        def hidden(sign):
            dh = torch.relu(a + sign * XD) - h                              # B x H
            return ce_rows(z[:, None, :] + dh[:, :, None] * W2h, y) + self.pen(self.W1, sign * D1)

        J1 = hidden(1.0)
        if self.anti:
            J1m = hidden(-1.0)
            s1 = J1m < J1
            J1, D1 = torch.where(s1, J1m, J1), torch.where(s1[:, None], -D1, D1)
        keep1 = J1 < L0
        # output layer: one perturbation per output neuron, evaluated in isolation
        if self.span:
            D2 = span_noise(C, ha[:self.span], sig * self.s2, g)
        else:
            D2 = sig * self.s2 * torch.randn(C, H + 1, device=DEV, generator=g)
        dz = ha @ D2.T                                                      # B x C

        def output(sign):
            return ce_rows(z[:, None, :] + torch.diag_embed(sign * dz), y) + self.pen(self.W2, sign * D2)

        J2 = output(1.0)
        if self.anti:
            J2m = output(-1.0)
            s2 = J2m < J2
            J2, D2 = torch.where(s2, J2m, J2), torch.where(s2[:, None], -D2, D2)
        keep2 = J2 < L0
        U1, U2 = D1 * keep1[:, None], D2 * keep2[:, None]
        F = D * H + H * C
        trial = H * (D + 1) + 4 * H * C + C * (H + 1) + 4 * C * C
        if self.anti:                                  # X @ D1 and ha @ D2 shared; extra logits + CE
            trial += 4 * H * C + 4 * C * C
        if self.merge_check:   # the merged change is itself a trial: keep it iff it helps
            Jm = Fn.cross_entropy(forward(self.W1 + U1, self.W2 + U2, X)[2], y)
            if self.wd:
                Jm = Jm + self.pen(self.W1, U1).sum() + self.pen(self.W2, U2).sum()
            ok = Jm < L0
            U1, U2 = U1 * ok, U2 * ok
            keep1, keep2 = keep1 & ok, keep2 & ok
            trial += F
        self.W1 += U1
        self.W2 += U2
        self.accepted += keep1.sum() + keep2.sum()
        self.macs += B * (F + trial) + self.span * (H * (D + 1) + C * (H + 1)) + self.pen_macs()
        self.steps += 1
        self.decisions += H + C
