#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml.formula.lme4 import parse_formula

spec = parse_formula("y ~ a*b + (1 | g/h)")
print(spec.fixed.terms)


# In[2]:


print([term.group for term in spec.random])


# In[3]:


print([term.label for term in parse_formula("y ~ x + (x || g)").random])

