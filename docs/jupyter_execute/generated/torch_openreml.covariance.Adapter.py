#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch_openreml.covariance import DiagonalMatrix, Adapter
from torch_openreml.covariance.transform import TransformIdentity

# Wrap a 2x2 diagonal matrix so that both variances share a
# single parameter (sum-to-one constraint).
adaptee = DiagonalMatrix(2)

def param_map(params):
    # DiagonalMatrix expects log standard deviations.
    p = torch.sigmoid(params[0])
    return 0.5 * torch.log(torch.stack([p, 1 - p]))

param_specs = {
    "logit": {
        "fixed": False,
        "default": torch.tensor([0.0]),
        "trans": TransformIdentity(),
    }
}

adapter = Adapter(adaptee, param_specs, param_map)
adapter(torch.tensor([0.0]))


# In[2]:


import torch
from torch_openreml.covariance import DiagonalMatrix, Adapter
from torch_openreml.covariance.transform import TransformIdentity

adaptee = DiagonalMatrix(2)

def param_map(params):
    p = torch.sigmoid(params[0])
    return 0.5 * torch.log(torch.stack([p, 1 - p]))

param_specs = {
    "logit": {
        "fixed": False,
        "default": torch.tensor([0.0]),
        "trans": TransformIdentity(),
    }
}

adapter = Adapter(adaptee, param_specs, param_map)
adapter.manual_inverse(torch.tensor([0.0]))


# In[3]:


import torch
from torch_openreml.covariance import DiagonalMatrix, Adapter
from torch_openreml.covariance.transform import TransformIdentity

adaptee = DiagonalMatrix(2)

def param_map(params):
    p = torch.sigmoid(params[0])
    return 0.5 * torch.log(torch.stack([p, 1 - p]))

param_specs = {
    "logit": {
        "fixed": False,
        "default": torch.tensor([0.0]),
        "trans": TransformIdentity(),
    }
}

adapter = Adapter(adaptee, param_specs, param_map)
adapter.manual_cholesky(torch.tensor([0.0]))

