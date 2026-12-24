#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml import LmerModel, lmer
from torch_openreml.example_data import john_alpha
import pandas as pd

print(john_alpha[["plot", "rep", "block", "gen", "yield"]].head())


# In[2]:


formula = "yield ~ rep + (1 | gen) + (1 | rep:block)"
fit = lmer(formula, data=john_alpha)
report = fit.summary()
report


# In[3]:


coefficients = fit.fixef(se=True)
print(coefficients)


# In[4]:


covariance = fit.vcov()
print(covariance)


# In[5]:


effects = fit.ranef()
print(effects["rep:block"])


# In[6]:


print(effects["gen"])


# In[7]:


fitted = fit.fitted()
print(fitted)


# In[8]:


residuals = fit.residuals()
print(residuals)


# In[9]:


new = john_alpha.take([2, 0, 2])[["gen", "block", "rep", "plot"]].copy()
all_effects = fit.predict(new)
print(all_effects)


# In[10]:


fixed_only = fit.predict(new, re_form="~0")
print(fixed_only)


# In[11]:


with_genotype = fit.predict(new, re_form="~(1 | gen)", return_type="tensor")
print(with_genotype)


# In[12]:


new_genotype = new.assign(gen="new")
print(fit.predict(new_genotype, allow_new_levels=True))


# In[13]:


selection = "~(1 | gen)"
means, pec = fit.predict(new, re_form=selection, se_fit=True, return_cov=True)
print(means)
print(pec)


# In[14]:


_, sed_matrix = fit.predict(new, re_form=selection, return_sed=True)
print(sed_matrix)
print(fit.ranef(se=True)["gen"].head())


# In[15]:


from torch_openreml.post import sed

_, pec_tensor = fit.predict(new, re_form=selection, return_cov=True, return_type="tensor")
print(sed(pec_tensor))


# In[16]:


print(fit.predict(new, interval="confidence", level=0.95))
print(fit.predict(new, interval="prediction", level=0.95))


# In[17]:


from math import cos, sin

time = list(range(-2, 3)) * 8
subject = [i // 5 + 1 for i in range(40)]
response = [
    3 + 2 * sin(s) + (1.5 + cos(s + 1)) * t + sin(7 * i)
    for i, (s, t) in enumerate(zip(subject, time), 1)
]
visits = pd.DataFrame(dict(subject=subject, time=time, response=response))
print(visits.head())


# In[18]:


slopes = lmer("response ~ time + (time | subject)", visits)
print(slopes.fixef())


# In[19]:


print(slopes.ranef()["subject"].head())


# In[20]:


independent = lmer("response ~ time + (time || subject)", visits)
print(slopes.varcorr())


# In[21]:


print(independent.varcorr())


# In[22]:


full = lmer("response ~ time + us(time | subject)", visits)
diagonal = lmer("response ~ time + diag(time | subject)", visits)
print(diagonal.varcorr())

