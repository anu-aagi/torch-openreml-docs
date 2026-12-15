#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch import nn
from torch_openreml.covariance import ModuleMatrix

class Covariance(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(2, 3)
        self.l2 = nn.Linear(3, 1)

    def forward(self, x):
        z = torch.tanh(self.l1(x))
        return torch.diag(torch.exp(self.l2(z).squeeze(-1)))

net = Covariance()
covariates = torch.ones(3, 2)
G = ModuleMatrix(net, covariates)


# In[2]:


G()


# In[3]:


G.grad()

