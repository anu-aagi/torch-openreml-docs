#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
from torch_openreml.covariance import AR1Matrix

mat = AR1Matrix(4)
mat


# In[2]:


free_params = torch.tensor([0.5, 1.0])
mat(free_params)


# In[3]:


import torch
from torch_openreml.covariance import AR1Matrix

mat = AR1Matrix(4)
free_params = torch.tensor([0.5, 1.0])
mat.manual_inverse(free_params)


# In[4]:


import torch
from torch_openreml.covariance import AR1Matrix

mat = AR1Matrix(4)
free_params = torch.tensor([0.5, 1.0])
mat.manual_cholesky(free_params)

