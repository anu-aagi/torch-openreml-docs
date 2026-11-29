#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml.example_data import john_alpha
print(john_alpha)


# In[2]:


from torch_openreml.example_data import fa_met

fa_met.head()


# In[3]:


from torch_openreml.example_data import fa_met_params

fa_met_params


# In[4]:


from torch_openreml.example_data import load_wheat_marker_100

markers = load_wheat_marker_100()
markers.shape

