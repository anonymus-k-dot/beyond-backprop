"""Training methods. All share: same init, same minibatch sampler over the same 50k
training examples, and explicit multiply-add (MAC) accounting of every training computation.

  BP     backpropagation + SGD with momentum (reference)
  TK     trial-and-keep baseline: perturb a random block of k weights, evaluate the minibatch
         loss before/after with full forward passes, keep the change iff the loss went down
  TKSeq  TK with neuron-row blocks and incremental evaluation from cached activations,
         trials done one after another (Gauss-Seidel).  This is the strong prior-art baseline
         (cf. caching in Monte-Carlo training, arXiv 2607.08406): same per-decision work as
         PCTK, but sequential.
  PCTK   parallel counterfactual trial-and-keep (proposed): every neuron gets its own
         perturbation; the loss of "the network with only that neuron changed" is computed
         for all neurons at once from one cached forward pass; each change is kept iff it
         alone lowers the minibatch loss.

Options shared by the trial-and-keep methods (all off by default = original behaviour):
  wd    weight penalty. The objective each keep/reject decision compares is
        minibatch cross-entropy + (wd/2)*|W|^2, i.e. the same objective BP minimises with
        SGD weight_decay=wd. Only the penalty change of the perturbed row matters, so a
        trial is kept iff  L_new + (wd/2)*(2 w.d + |d|^2) < L_old.
  anti  two-sided trials (TKSeq, PCTK): each neuron tries both +d and -d (sharing the
        expensive X @ d product) and keeps the better of the two iff it beats the current
        objective. Still one decision per neuron.
"""
import torch
import torch.nn.functional as Fn

from common import DEV, D, C, Sampler, aug, forward, init_params, init_std


def ce_rows(Z, y):
    """Mean over examples of cross-entropy, for Z of shape (B, K, C): returns (K,)."""
    lse = torch.logsumexp(Z, -1)                                   # B x K
    zy = Z.gather(-1, y.view(-1, 1, 1).expand(-1, Z.shape[1], 1)).squeeze(-1)
    return (lse - zy).mean(0)


def span_noise(n, Xs, scale, gen):
    """n random perturbation vectors drawn from the span of the rows of Xs (m x dim):
    d = eps^T Xs with eps ~ N(0, 1/m), rescaled so that E|d|^2 = scale^2 * dim, i.e. the
    same expected size as an isotropic N(0, scale^2 I) perturbation."""
    m, dim = Xs.shape
    eps = torch.randn(n, m, device=DEV, generator=gen) / m ** 0.5
    norm = (dim / Xs.pow(2).sum(1).mean()) ** 0.5
    return (eps @ Xs) * (scale * norm)


class Base:
    def __init__(self, data, H, seed):
        self.gen = torch.Generator(device=DEV).manual_seed(seed)
        self.W1, self.W2 = init_params(H, self.gen)
        self.X, self.y = data["Xtr"], data["ytr"]
        self.sampler = Sampler(len(self.X), self.gen)
        self.H = H
        self.macs = 0
        self.steps = 0
        self.decisions = 0                       # number of accept/reject decisions made
        self.accepted = torch.zeros((), device=DEV)
        self.s1 = init_std(D + 1)                # perturbation scale reference per layer
        self.s2 = init_std(H + 1)
        self.progress = 0.0                      # fraction of budget used, set by run loop
        self.decay = False                       # linear decay of step size to 0 over budget
        self.wd = 0.0                            # weight penalty (see module docstring)
        self.anti = False                        # two-sided trials (see module docstring)

    def sched(self):
        return 1.0 - self.progress if self.decay else 1.0

    def params(self):
        return self.W1, self.W2

    def batch(self, B):
        idx = self.sampler(B)
        return self.X[idx], self.y[idx]

    def pen(self, W, Dm):
        """Change of (wd/2)|w|^2 when each row w of W becomes w + d (rows of Dm): returns (K,)
        for 2-D inputs, a scalar for 1-D inputs, or 0 when wd == 0."""
        if not self.wd:
            return 0.0
        return 0.5 * self.wd * (2 * (W * Dm).sum(-1) + Dm.pow(2).sum(-1))

    def pen_macs(self):
        """MACs (per step, not per example) spent on the penalty terms."""
        if not self.wd:
            return 0
        return 2 * (self.H * (D + 1) + C * (self.H + 1)) * (2 if self.anti else 1)


class BP(Base):
    def __init__(self, data, H, seed, lr=0.1, B=128, momentum=0.9, decay=False, wd=0.0):
        super().__init__(data, H, seed)
        self.lr, self.decay, self.wd = lr, decay, wd
        self.W1.requires_grad_(True)
        self.W2.requires_grad_(True)
        self.opt = torch.optim.SGD([self.W1, self.W2], lr=lr, momentum=momentum, weight_decay=wd)
        self.B = B

    def params(self):
        return self.W1.detach(), self.W2.detach()

    def step(self):
        X, y = self.batch(self.B)
        loss = Fn.cross_entropy(forward(self.W1, self.W2, X)[2], y)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        for pg in self.opt.param_groups:
            pg["lr"] = self.lr * self.sched()
        self.opt.step()
        F = D * self.H + self.H * C
        self.macs += 3 * F * self.B              # forward + backward (input grads + weight grads)
        self.steps += 1


class TK(Base):
    """Baseline trial-and-keep. Block = k random weights of one random row of one layer
    (layer chosen in proportion to its size). Two full forward passes per trial."""

    def __init__(self, data, H, seed, sigma=1.0, k=16, B=256, decay=False, wd=0.0):
        super().__init__(data, H, seed)
        self.decay, self.wd = decay, wd
        self.sigma, self.k, self.B = sigma, k, B
        n1, n2 = self.W1.numel(), self.W2.numel()
        self.p1 = n1 / (n1 + n2)

    @torch.no_grad()
    def step(self):
        X, y = self.batch(self.B)
        g = self.gen
        if torch.rand((), device=DEV, generator=g).item() < self.p1:
            W, s = self.W1, self.s1
        else:
            W, s = self.W2, self.s2
        r = torch.randint(W.shape[0], (1,), device=DEV, generator=g)
        cols = torch.randint(W.shape[1], (self.k,), device=DEV, generator=g)
        delta = self.sigma * self.sched() * s * torch.randn(self.k, device=DEV, generator=g)
        L0 = Fn.cross_entropy(forward(self.W1, self.W2, X)[2], y)
        old = W[r, cols].clone()
        W[r, cols] = old + delta
        L1 = Fn.cross_entropy(forward(self.W1, self.W2, X)[2], y)
        keep = L1 + self.pen(old, delta) < L0
        W[r, cols] = torch.where(keep, old + delta, old)
        self.accepted += keep
        F = D * self.H + self.H * C
        self.macs += 2 * F * self.B + (2 * self.k if self.wd else 0)
        self.steps += 1
        self.decisions += 1


class TKSeq(Base):
    """Neuron-row trial-and-keep with incremental evaluation, sequential.
    Per minibatch: one cached forward pass, then one sweep of H + C trials in random order,
    each perturbing one neuron's whole fan-in row and updating the cache if kept."""

    def __init__(self, data, H, seed, sigma=0.5, B=256, decay=False, span=0, wd=0.0, anti=False):
        super().__init__(data, H, seed)
        self.sigma, self.B, self.decay, self.span = sigma, B, decay, span
        self.wd, self.anti = wd, anti

    @torch.no_grad()
    def step(self):
        X, y = self.batch(self.B)
        g, H, B = self.gen, self.H, self.B
        sig = self.sigma * self.sched()
        a, h, z = forward(self.W1, self.W2, X)
        ha = aug(h)
        L = Fn.cross_entropy(z, y)
        order = torch.randperm(H + C, generator=torch.Generator().manual_seed(
            int(torch.randint(2**31, (1,), device=DEV, generator=g).item()))).tolist()
        for u in order:
            if u < H:   # hidden neuron u: whole fan-in row of W1
                if self.span:
                    d = span_noise(1, X[:self.span], sig * self.s1, g)[0]
                else:
                    d = sig * self.s1 * torch.randn(D + 1, device=DEV, generator=g)
                xd = X @ d
                w2u = self.W2[:, u][None, :]

                def trial(sign):
                    an = a[:, u] + sign * xd
                    hn = torch.relu(an)
                    zn = z + (hn - h[:, u])[:, None] * w2u
                    Ln = Fn.cross_entropy(zn, y)
                    return an, hn, zn, Ln, Ln + self.pen(self.W1[u], sign * d)

                an, hn, zn, Ln, J = trial(1.0)
                if self.anti:
                    an2, hn2, zn2, Ln2, J2 = trial(-1.0)
                    s = J2 < J
                    an, hn, zn = torch.where(s, an2, an), torch.where(s, hn2, hn), torch.where(s, zn2, zn)
                    Ln, J, d = torch.where(s, Ln2, Ln), torch.where(s, J2, J), torch.where(s, -d, d)
                keep = J < L
                self.W1[u] += d * keep
                a[:, u] = torch.where(keep, an, a[:, u])
                h[:, u] = torch.where(keep, hn, h[:, u])
                ha[:, u] = h[:, u]
            else:       # output neuron c: whole fan-in row of W2
                c = u - H
                if self.span:
                    d = span_noise(1, ha[:self.span], sig * self.s2, g)[0]
                else:
                    d = sig * self.s2 * torch.randn(H + 1, device=DEV, generator=g)
                dz = ha @ d

                def trial(sign):
                    zn = z.clone()
                    zn[:, c] += sign * dz
                    Ln = Fn.cross_entropy(zn, y)
                    return zn, Ln, Ln + self.pen(self.W2[c], sign * d)

                zn, Ln, J = trial(1.0)
                if self.anti:
                    zn2, Ln2, J2 = trial(-1.0)
                    s = J2 < J
                    zn, Ln, J, d = torch.where(s, zn2, zn), torch.where(s, Ln2, Ln), torch.where(s, J2, J), torch.where(s, -d, d)
                keep = J < L
                self.W2[c] += d * keep
            z = torch.where(keep, zn, z)
            L = torch.where(keep, Ln, L)
            self.accepted += keep
        F = D * H + H * C
        trial_macs = H * (D + 1 + 4 * C) + C * (H + 1 + 4 * C)   # MACs per example for the sweep
        if self.anti:                                            # X @ d shared; extra logits + CE
            trial_macs += H * 4 * C + C * 4 * C
        self.macs += B * (F + trial_macs) + self.span * (H * (D + 1) + C * (H + 1)) + self.pen_macs()
        self.steps += 1
        self.decisions += H + C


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


METHODS = dict(BP=BP, TK=TK, TKSeq=TKSeq, PCTK=PCTK)
