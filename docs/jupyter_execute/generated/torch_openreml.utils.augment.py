#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml.covariance import DummyMatrix
from torch_openreml.utils import augment, numeric_to_design_matrix

# The three plots have both a rainfall measurement and a soil type.
rainfall = numeric_to_design_matrix([45, 38, 52])
soil = DummyMatrix(["clay", "sand", "clay"])
augment(rainfall, soil())

