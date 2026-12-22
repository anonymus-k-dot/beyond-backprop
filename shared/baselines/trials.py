"""MLP baselines and common operations for neuron-wise perturbations."""
import torch
import torch.nn.functional as Fn

from .mlp import DEV, D, C, Sampler, aug, forward, init_params, init_std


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
        self.wd = 0.0                            # weight penalty
        self.anti = False                        # two-sided trials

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
