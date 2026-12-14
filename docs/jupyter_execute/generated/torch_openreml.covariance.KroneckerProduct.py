#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch_openreml.covariance import AR1Matrix, ScalarMatrix, KroneckerProduct

op = KroneckerProduct(time=AR1Matrix(2), subject=ScalarMatrix(2))
params = torch.tensor([1.0, 1.0, 1.0])
op(params)


# In[2]:


import torch
from torch_openreml.covariance import AR1Matrix, KroneckerProduct, ScalarMatrix

op = KroneckerProduct(time=AR1Matrix(2), subject=ScalarMatrix(2))
free_params = torch.tensor([1.0, 1.0, 1.0])
op.manual_inverse(free_params)


# In[3]:


import torch
from torch_openreml.covariance import AR1Matrix, KroneckerProduct, ScalarMatrix

op = KroneckerProduct(time=AR1Matrix(2), subject=ScalarMatrix(2))
free_params = torch.tensor([1.0, 1.0, 1.0])
op.manual_cholesky(free_params)


# In[4]:


import torch
from torch_openreml.covariance import AR1Matrix, ScalarMatrix, KroneckerProduct

op = KroneckerProduct(time=AR1Matrix(2), subject=ScalarMatrix(2))
params = torch.tensor([1.0, 1.0, 1.0])
grad, grad_names = op.manual_grad(params)
grad


# In[5]:


grad_names

