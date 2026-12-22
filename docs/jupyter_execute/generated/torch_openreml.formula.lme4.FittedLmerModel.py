#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml import lmer
from torch_openreml.example_data import john_alpha

fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
fit.fixef()


# In[2]:


from torch_openreml import lmer
from torch_openreml.example_data import john_alpha

fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
print(fit.ranef()["gen"].head())


# In[3]:


print(fit.ranef()["rep:block"].head())


# In[4]:


from torch_openreml import lmer
from torch_openreml.example_data import john_alpha

fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
report = fit.summary()
print(report.convergence)


# In[5]:


print(report.fit_statistics["restricted_log_likelihood"])


# In[6]:


report.fixed_effects


# In[7]:


from torch_openreml import lmer
from torch_openreml.example_data import john_alpha

fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
new = john_alpha.take([2, 0, 2])[["gen", "block", "rep", "plot"]].copy()
new["conditional"] = fit.predict(new)["predicted"].to_numpy()
fixed = fit.predict(new[["rep"]], re_form="~0")
new["population"] = fixed["predicted"].to_numpy()
new[["plot", "conditional", "population"]]

