#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml import LmerModel, lmer
from torch_openreml.example_data import john_alpha

john_alpha[["plot", "rep", "block", "gen", "yield"]].head()


# In[2]:


formula = "yield ~ rep + (1 | gen) + (1 | rep:block)"
fit = lmer(formula, data=john_alpha)
report = fit.summary()
print(report)


# In[3]:


coefficients = fit.fixef()
covariance = fit.vcov().set_index("Coefficient")
coefficients.assign(std_error=covariance.to_numpy().diagonal() ** 0.5)


# In[4]:


effects = fit.ranef()
print(effects["gen"].head())
blocks = effects["rep:block"]
blocks[blocks["block"] == "B1"]


# In[5]:


comparison = fit.fitted().merge(fit.residuals(), on="row")
comparison["observed"] = john_alpha["yield"].to_numpy()[comparison["row"]]
comparison[["row", "observed", "fitted", "residual"]].head()


# In[6]:


new = john_alpha.take([2, 0, 2])[["gen", "block", "rep", "plot"]].copy()
all_effects = fit.predict(new)
fixed_only = fit.predict(new[["rep"]], re_form="~0")
with_genotype = fit.predict(new[["rep", "gen"]], re_form="~(1 | gen)")
new.assign(
    fixed_only=fixed_only["predicted"].to_numpy(),
    with_genotype=with_genotype["predicted"].to_numpy(),
    all_effects=all_effects["predicted"].to_numpy(),
)


# In[7]:


new_genotype = new.assign(gen="new")
fit.predict(new_genotype, allow_new_levels=True)


# In[8]:


from torch_openreml.formula.lme4 import parse_formula

spec = parse_formula("yield ~ rep * row + (1 | gen) + (1 | rep:block)")
print(spec.fixed.terms)
print([term.label for term in spec.random])


# In[9]:


model = LmerModel(formula)
design = model.build(john_alpha)
print(design.fixed_info.column_names, design.X.shape)
for term in design.random_info:
    print(term.group, design.Z_terms[term.term_id].shape)


# In[10]:


import pandas as pd

reordered = john_alpha.assign(
    rep=pd.Categorical(john_alpha["rep"], categories=["R2", "R1", "R3"])
)
model.fit(reordered).fixef()


# In[11]:


incomplete = john_alpha.assign(notes=None)
incomplete.loc[incomplete["plot"] == 2, "yield"] = float("nan")
partial = model.fit(incomplete)
print("First five positions used", partial.design.row_positions[:5])
print("Positions skipped", partial.design.dropped_positions)
partial.fitted().head()


# In[12]:


import warnings

duplicate = john_alpha.assign(rep_copy=john_alpha["rep"].to_numpy())
redundant = LmerModel("yield ~ rep + rep_copy + (1 | gen)")
with warnings.catch_warnings(record=True) as caught:
    reduced = redundant.fit(duplicate)
for warning in caught:
    print(warning.message)
print("Kept", reduced.fixed_info.column_names)
print("Dropped", reduced.fixed_info.dropped_columns)


# In[13]:


from math import cos, sin

time = list(range(-2, 3)) * 8
subject = [i // 5 + 1 for i in range(40)]
response = [
    3 + 2 * sin(s) + (1.5 + cos(s + 1)) * t + sin(7 * i)
    for i, (s, t) in enumerate(zip(subject, time), 1)
]
visits = pd.DataFrame(dict(subject=subject, time=time, response=response))
visits.head()


# In[14]:


slopes = lmer("response ~ time + (time | subject)", visits)
print(slopes.fixef())
slopes.ranef()["subject"].head()


# In[15]:


independent = lmer("response ~ time + (time || subject)", visits)
print(slopes.varcorr())
print(independent.varcorr())


# In[16]:


rows = visits.head(5)
population = slopes.predict(rows, re_form="~0")
baseline = slopes.predict(rows, re_form="~(1 | subject)")
conditional = slopes.predict(rows)
rows[["time"]].assign(
    population=population["predicted"].to_numpy(),
    baseline=baseline["predicted"].to_numpy(),
    conditional=conditional["predicted"].to_numpy(),
)

