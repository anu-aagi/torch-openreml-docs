#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch

torch.set_default_dtype(torch.float64)
torch.set_printoptions(precision=4, sci_mode=False)

from torch_openreml import MixedModelREML
from torch_openreml.covariance import ScalarMatrix, SimpleMatrix

def simulate(K=2000, n=3, seed=7):
    gen = torch.Generator().manual_seed(seed)
    N = K * n
    g = torch.arange(K).repeat_interleave(n)
    Cc = torch.rand(K, 2, generator=gen)
    c1, c2 = Cc[:, 0], Cc[:, 1]
    sG = 1.00 + 0.45 * c1 + 0.35 * c2 + 0.10 * (c1**2 + c2**2) + 0.15 * c1 * c2
    G = sG**2
    u = torch.randn(K, generator=gen) * torch.sqrt(G)

    def draw_X():
        x1, x2, x3 = (torch.randn(N, generator=gen) for _ in range(3))
        return torch.stack((x1, x2, x3, Cc[g, 0], Cc[g, 1]), dim=1)

    X = draw_X()
    Xte = draw_X()
    mu, mu_te = 2.0 * X.sum(dim=1), 2.0 * Xte.sum(dim=1)
    eps = torch.randn(N, generator=gen) * 0.5**0.5
    eps_te = torch.randn(N, generator=gen) * 0.5**0.5
    y = mu + u[g] + eps
    yte = mu_te + u[g] + eps_te
    return {"X": X, "y": y, "Xte": Xte, "yte": yte, "Cc": Cc, "Gtrue": G,
            "K": K, "n": n, "N": N}

d = simulate()
X, y, Cc, Gtrue = d["X"], d["y"], d["Cc"], d["Gtrue"]
K, n, N = d["K"], d["n"], d["N"]

print(f"K = {K}, n = {n}, N = {N}")
print(f"Gtrue range: [{Gtrue.min():.4f}, {Gtrue.max():.4f}]  mean {Gtrue.mean():.4f}  sd {Gtrue.std():.4f}")


# In[2]:


from torch.nn.functional import linear, relu

def G_cov(theta):
    W1 = theta[0:6].reshape(3, 2)
    b1 = theta[6:9]
    w2 = theta[9:12].reshape(1, 3)
    b2 = theta[12:13]
    h = relu(linear(Cc, W1, b1))
    v = linear(h, w2, b2)[:, 0]
    return torch.diag(torch.exp(v))


# In[3]:


def init_theta(seed, sd=0.5):
    gen = torch.Generator().manual_seed(seed)
    return torch.cat([
        (torch.randn(3, 2, generator=gen) * sd).reshape(-1),
        torch.zeros(3),
        (torch.randn(1, 3, generator=gen) * sd).reshape(-1),
        torch.zeros(1),
        torch.zeros(1),
    ])

Z = torch.kron(torch.eye(K), torch.ones(n, 1))
model = MixedModelREML((Z, SimpleMatrix(13, G_cov)))

names, theta = model.optimize(y, X, init_values=init_theta(1), verbose=1)


# In[4]:


Ghat = torch.diag(G_cov(theta[:13]))
corr = torch.corrcoef(torch.stack([Ghat, Gtrue]))[0, 1]
rmse = torch.sqrt(((Ghat - Gtrue) ** 2).mean())

print(f"corr(Ghat, Gtrue): {corr:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"sigma_R^2: {torch.exp(2 * theta[13]):.4f}  (true 0.5)")


# In[5]:


qs = torch.tensor([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
print(f"{'quantile':>8} {'Gtrue':>10} {'Ghat':>10}")
for q in qs:
    print(f"{q.item():>8.2f} "
          f"{torch.quantile(Gtrue, q).item():>10.4f} "
          f"{torch.quantile(Ghat, q).item():>10.4f}")

