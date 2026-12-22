#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch_openreml.covariance import DummyMatrix

rep = ["rep1", "rep2", "rep2"]
block = ["block1", "block2", "block1"]

mat = DummyMatrix(rep, block)
print(mat())


# In[2]:


print(mat.colnames)


# In[3]:


mat = DummyMatrix(rep, block, drop_first=True)
print(mat())


# In[4]:


print(mat.colnames)


# In[5]:


mat = DummyMatrix(rep, block, levels=[["rep1", "rep2", "rep3"], ["block1", "block2"]])
print(mat())


# In[6]:


print(mat.colnames)


# In[7]:


# The supplied levels exclude rep2, so those rows trigger a warning.
levels = [["rep3", "rep1"], ["block1", "block2"]]
mat = DummyMatrix(rep, block, levels=levels, lex_order=False)
print(mat())


# In[8]:


print(mat.colnames)


# In[9]:


mat = DummyMatrix(rep, block, levels=[["rep2", "rep1"], ["block1", "block2"]], lex_order=False, drop_empty_cols=True)
print(mat())


# In[10]:


print(mat.colnames)


# In[11]:


import torch
from torch_openreml.covariance import DummyMatrix

rep = ["rep1", "rep2", "rep2"]
mat = DummyMatrix(rep)
mat()


# In[12]:


mat(torch.tensor([], dtype=torch.float64))


# In[13]:


import torch
from torch_openreml.covariance import DummyMatrix

mat = DummyMatrix(["rep1", "rep2", "rep1"])
mat.colnames


# In[14]:


# The first row selects rep2. The new group rep3 gets a zero row.
mat.transform(["rep2", "rep3"])


# In[15]:


mat.transform(["rep2", "rep3"], dtype=torch.float64, device="cpu")

