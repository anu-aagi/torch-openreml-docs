#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml.formula.lme4 import parse_formula

spec = parse_formula("y ~ a*b + (1 | g/h)")
spec.formula


# In[2]:


spec.response


# In[3]:


spec.fixed


# In[4]:


spec.random

