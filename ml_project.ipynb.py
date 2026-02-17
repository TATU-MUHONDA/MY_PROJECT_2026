#!/usr/bin/env python
# coding: utf-8

# In[ ]:


IMPORT LIBRARIES


# In[39]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# In[6]:


cwd = os.getcwd()
print(cwd)


# In[13]:


os.chdir("C:\\Users\\TATU\\OneDrive\\Desktop\\ml_T2_project")


# In[14]:


pwd


# LOAD DATA

# In[16]:


df=pd.read_csv('Teachers Attendance.csv')
df


# DATA PREPROCESSING

# In[17]:


df.info()


# In[18]:


df.describe()


# In[21]:


df.head()


# In[22]:


df.tail()


# In[23]:


df.shape


# In[24]:


df.isnull().sum()


# In[ ]:


# Drop non-predictive columns
df_clean = df.drop(['Teacher_ID'], axis=1)


# In[26]:


# CATEGORICAL ENCORDING
df_clean['Gender'] = df_clean['Gender'].map({'Male': 0, 'Female': 1})
df_clean['Location'] = df_clean['Location'].map({'Urban': 0, 'Sub-Urban': 1, 'Rural': 2})
df_clean['Housing_Provided'] = df_clean['Housing_Provided'].map({'No': 0, 'Yes': 1})
df_clean['Health_Status'] = df_clean['Health_Status'].map({'Unhealthy': 0, 'Healthy': 1})


# In[52]:


print(df_clean.head())


# In[ ]:





# In[53]:


print(df_clean.info())


# FEATURES AND TARGET

# In[61]:


X = df.drop(['Teacher_ID', 'Absentee_Days'], axis=1)
y = df['Absentee_Days']


# In[62]:


print(X)


# In[63]:


print(y)


# DATA_TRAIN_SPLIT

# In[64]:


X = df_clean.drop('Absentee_Days', axis=1)
y = df_clean['Absentee_Days']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# MODEL TRAINING

# (a)Linear Regression

# In[30]:


lr_model = LinearRegression()
lr_model.fit(X_train, y_train)


# (b)Decission Tree Regressor

# In[31]:


dt_model = DecisionTreeRegressor(random_state=42)
dt_model.fit(X_train, y_train)


# EVALUATION AND COMPARISON

# (a)Linear Regression

# In[40]:


lr_mse = mean_squared_error(y_test, lr_pred)
lr_mae = mean_absolute_error(y_test, lr_pred)
lr_r2 = r2_score(y_test, lr_pred)


# (b)Decission Tree Regressor

# In[41]:


dt_mse = mean_squared_error(y_test, dt_pred)
dt_mae = mean_absolute_error(y_test, dt_pred)
dt_r2 = r2_score(y_test, dt_pred)


# (c)display comparison table

# In[45]:


performance_comparison = pd.DataFrame({
    'Metric': ['Mean Squared Error (MSE)', 'Mean Absolute Error (MAE)', 'R2 Score'],
    'Linear Regression': [round(lr_mse, 4), round(lr_mae, 4), round(lr_r2, 4)],
    'Decision Tree': [round(dt_mse, 4), round(dt_mae, 4), round(dt_r2, 4)]
})

print("--- Model Performance Comparison ---")
print(performance_comparison)


# SELECT THE BEST MODEL

# In[46]:


if dt_r2 > lr_r2:
    best_model = dt_model
    print("\nDecision Tree is the BEST performing model.")
else:
    best_model = lr_model
    print("\nLinear Regression is the BEST performing model.")


# VISUALIZE RESULTS

# In[49]:


plt.figure(figsize=(8, 5))
metrics_plot = performance_comparison.set_index('Metric')[['Linear Regression', 'Decision Tree']]
metrics_plot.loc[['Mean Squared Error (MSE)']].plot(kind='bar')
plt.title("Model Comparison: MSE (Lower is Better)")
plt.ylabel("Error Value")
plt.xticks(rotation=0)
plt.show()


# SAVES THE BEST MODEL

# In[60]:


with open('model.pkl', 'wb') as f:
    pickle.dump(dt_model, f)

print("Best model saved as model.pkl")


# In[ ]:




