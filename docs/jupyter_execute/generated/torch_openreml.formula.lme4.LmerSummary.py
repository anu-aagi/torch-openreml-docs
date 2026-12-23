#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml import lmer
from torch_openreml.example_data import john_alpha

fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
report = fit.summary()
report.formula


# In[2]:


report.fixed_effects


# In[3]:


report.random_effects["gen"].head()


# In[4]:


report.variance_components


# In[5]:


report.correlations


# In[6]:


report.scaled_residuals


# In[7]:


report.groups


# In[8]:


report.fit_statistics


# In[9]:


report.convergence

