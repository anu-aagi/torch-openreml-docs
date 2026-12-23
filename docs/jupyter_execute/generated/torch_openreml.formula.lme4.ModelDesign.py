#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml import LmerModel
from torch_openreml.example_data import john_alpha

model = LmerModel("yield ~ rep + (1 | gen) + (1 | rep:block)")
design = model.build(john_alpha)
design.spec


# In[2]:


design.row_positions[:5]


# In[3]:


design.dropped_positions


# In[4]:


design.y[:5]


# In[5]:


design.X[:3]


# In[6]:


design.fixed_info.column_names


# In[7]:


design.random_info[0]


# In[8]:


{key: z.shape for key, z in design.Z_terms.items()}


# In[9]:


{key: g.shape for key, g in design.G_terms.items()}


# In[10]:


design.R.shape

