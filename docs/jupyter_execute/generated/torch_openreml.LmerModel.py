#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml import LmerModel
from torch_openreml.example_data import john_alpha

model = LmerModel("yield ~ rep + (1 | gen) + (1 | rep:block)")
design = model.build(john_alpha)
fit = model.fit(john_alpha)
fit.summary()

