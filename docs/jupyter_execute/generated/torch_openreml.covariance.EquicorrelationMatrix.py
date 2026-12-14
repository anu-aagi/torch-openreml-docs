#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch_openreml.covariance import EquicorrelationMatrix

mat = EquicorrelationMatrix(3)
mat


# In[2]:


free_params = torch.tensor([0.0])
mat(free_params)


# In[3]:


mat.grad(free_params)


# In[4]:


import torch
from torch_openreml.covariance import EquicorrelationMatrix

mat = EquicorrelationMatrix(3)
free_params = torch.tensor([0.5])
mat.manual_inverse(free_params)


# In[5]:


import torch
from torch_openreml.covariance import EquicorrelationMatrix

mat = EquicorrelationMatrix(3)
free_params = torch.tensor([0.5])
mat.manual_cholesky(free_params)

