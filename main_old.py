import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

# 1. Load the Dataset
housing=pd.read_csv("housing.csv")

# 2. Create a stratified Test Set
housing['income_cat']=pd.cut(housing['median_income'],bins=[0,1.5,3,4.5,6,np.inf],labels=[1,2,3,4,5]) 
split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)
for train_index,test_index in split.split(housing,housing['income_cat']):
    strat_train_set=housing.loc[train_index].drop("income_cat",axis=1)
    strat_test_set=housing.loc[test_index].drop("income_cat",axis=1)

# We will work on copy of train data
housing=strat_train_set.copy()

# 3. Seperate Features and Labels
housing_labels = housing["median_house_value"].copy()
housing = housing.drop("median_house_value", axis=1)

#print(housing,housing_labels)

# 4. Seperate Numerical and Categorical Columns
num_attribs=housing.drop("ocean_proximity",axis=1).columns.tolist()
cat_attribs=["ocean_proximity"]

# 5. Let's make the pipeline

# Numerical pipeline
num_pipeline= Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical pipeline
cat_pipeline= Pipeline([
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

# Construct full pipeline
full_pipeline= ColumnTransformer([
    ("num",num_pipeline,num_attribs),
    ("cat",cat_pipeline,cat_attribs)
])

# 6. Transfrom the Data
housing_prepared= full_pipeline.fit_transform(housing)
print(housing_prepared.shape)

# 7. Train the data

# Linear Regression Model
lin_reg= LinearRegression()
lin_reg.fit(housing_prepared,housing_labels)
lin_preds=lin_reg.predict(housing_prepared)
lin_rmse=root_mean_squared_error(housing_labels,lin_preds)
print(f"The root mean squared error for linear regression is {lin_rmse}")

# Decision Tree Model
dec_reg= DecisionTreeRegressor()
dec_reg.fit(housing_prepared,housing_labels)
dec_preds=dec_reg.predict(housing_prepared)
dec_rmse=root_mean_squared_error(housing_labels,dec_preds)
print(f"The root mean squared error for decision tree regression is {dec_rmse}")
dec_rmses= -cross_val_score(dec_reg,housing_prepared,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
print(pd.Series(dec_rmses).describe())

# Random Forest Model
random_reg= RandomForestRegressor()
random_reg.fit(housing_prepared,housing_labels)
random_preds=random_reg.predict(housing_prepared)
random_rmse=root_mean_squared_error(housing_labels,random_preds)
print(f"The root mean squared error for random forest regression is {random_rmse}")


