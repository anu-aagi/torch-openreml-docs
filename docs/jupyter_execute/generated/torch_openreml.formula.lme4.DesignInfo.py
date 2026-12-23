#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml import LmerModel
from torch_openreml.example_data import john_alpha

design = LmerModel("yield ~ rep + (1 | gen)").build(john_alpha)
info = design.fixed_info
info.effects


# In[2]:


info.levels


# In[3]:


info.column_names


# In[4]:


info.term_slices


# In[5]:


info.columns


# In[6]:


info.dropped_columns

