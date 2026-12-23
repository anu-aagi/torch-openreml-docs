#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml import LmerModel
from torch_openreml.example_data import john_alpha

design = LmerModel("yield ~ rep + (1 | gen) + (1 | rep:block)").build(john_alpha)
info = design.random_info[0]
info.term_id


# In[2]:


info.term


# In[3]:


info.coefficients


# In[4]:


info.group_levels

