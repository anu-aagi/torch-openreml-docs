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
fit.vcov()


# In[3]:


from torch_openreml import lmer
from torch_openreml.example_data import john_alpha

fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
fit.ranef()["gen"].head()


# In[4]:


fit.ranef()["rep:block"].head()


# In[5]:


from torch_openreml import lmer
from torch_openreml.example_data import john_alpha

fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
fit.varcorr()


# In[6]:


from torch_openreml import lmer
from torch_openreml.example_data import john_alpha

fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
report = fit.summary()
report.convergence


# In[7]:


report.fit_statistics["restricted_log_likelihood"]


# In[8]:


report.fixed_effects


# In[9]:


from torch_openreml import lmer
from torch_openreml.example_data import john_alpha

fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
fit.fitted()


# In[10]:


from torch_openreml import lmer
from torch_openreml.example_data import john_alpha

fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
fit.residuals()


# In[11]:


from torch_openreml import lmer
from torch_openreml.example_data import john_alpha

fit = lmer("yield ~ rep + (1 | gen) + (1 | rep:block)", john_alpha)
new = john_alpha[["rep", "gen", "block"]].head(3)
new["conditional"] = fit.predict(new)["predicted"].to_numpy()
new["population"] = fit.predict(new, re_form="~0")["predicted"].to_numpy()
new

