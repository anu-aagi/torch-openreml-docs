#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml.utils import interaction

replicate = ["R1", "R1", "R2"]
block = ["B1", "B2", "B1"]
interaction(replicate, block, sep="-")

