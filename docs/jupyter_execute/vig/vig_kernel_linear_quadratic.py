#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import torch

from torch_openreml import MixedModelREML
from torch_openreml.covariance import DummyMatrix, Product, ScalarMatrix, Sum
from torch_openreml.example_data import load_wheat_marker_100

torch.set_default_dtype(torch.float64)
torch.set_printoptions(precision=3, sci_mode=False)
pd.set_option("display.precision", 3)

data = load_wheat_marker_100()
data.shape


# In[2]:


genotype = data["genotype"].tolist()
M = torch.tensor(data.drop(columns="genotype").values)

D = M + 1.0
p = D.mean(dim=0) / 2.0
Z = D - 2.0 * p

d = 2.0 * (p * (1.0 - p)).sum()
K1 = Z @ Z.T / d
K2 = K1 * K1

print("genotypes:", len(genotype))
print("markers:", M.shape[1])
print("VanRaden d:", d.item())
print("K1 shape:", tuple(K1.shape))
print("K1 diagonal mean:", K1.diag().mean().item())
print("K2 diagonal mean:", K2.diag().mean().item())


# In[3]:


i, j = torch.triu_indices(len(genotype), len(genotype), offset=1)
print("K1/K2 correlation:", torch.corrcoef(torch.stack([K1[i, j], K2[i, j]]))[0, 1])


# In[4]:


n_rep = 3
seed = 2027
generator = torch.Generator().manual_seed(seed)

genotype_index = torch.arange(len(genotype)).repeat_interleave(n_rep)
obs_genotype = [genotype[i] for i in genotype_index.tolist()]
n_obs = len(obs_genotype)

G_true = 0.3 * K1 + 0.2 * K2
L = torch.linalg.cholesky(G_true + 1e-8 * torch.eye(len(genotype)))
g = L @ torch.randn(len(genotype), generator=generator)
e = torch.sqrt(torch.tensor(0.5)) * torch.randn(n_obs, generator=generator)
y = 1.0 + g[genotype_index] + e

sim = pd.DataFrame({"genotype": obs_genotype, "y": y.numpy()})
sim.head()


# In[5]:


Z_obs = DummyMatrix(obs_genotype)()
X = torch.ones(n_obs, 1)

print("Z_obs shape:", tuple(Z_obs.shape))
print("observations:", n_obs)


# In[6]:


G_linear = Product(
    scale=ScalarMatrix(obs_genotype),
    known=K1,
)

reml_linear = MixedModelREML(random=(Z_obs, G_linear))
reml_linear.optimize(y, X)

reml_linear.build_params(out_format="dict")


# In[7]:


G_joint = Sum(
    additive=Product(
        scale=ScalarMatrix(obs_genotype),
        known=K1,
    ),
    quadratic=Product(
        scale=ScalarMatrix(obs_genotype),
        known=K2,
    ),
)

reml_joint = MixedModelREML(random=(Z_obs, G_joint))
reml_joint.optimize(y, X)

reml_joint.build_params(out_format="dict")


# In[8]:


ll_linear = reml_linear.loglik()[0]
ll_joint = reml_joint.loglik()[0]

print("linear loglik:", ll_linear)
print("joint loglik:", ll_joint)
print("gain:", ll_joint - ll_linear)

