#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml import LmerModel
from torch_openreml.example_data import john_alpha

design = LmerModel("yield ~ rep + (1 | gen)").build(john_alpha)
info = design.fixed_info
print(info.levels["rep"])


# In[2]:


print(info.column_names[info.term_slices["rep"]])

