#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml import lmer
from torch_openreml.example_data import john_alpha

fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
print(fit.summary())


# In[2]:


print(fit.ranef()["gen"].head())


# In[3]:


fit.predict(john_alpha.head(3))

