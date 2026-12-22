#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml.utils import numeric_to_design_matrix

# Each row contains one person's height and weight.
height = [170, 165, 180]
weight = [65, 55, 80]
numeric_to_design_matrix(height, weight)

