import pandas as pd  
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

###### Preprocessing the data ######
# Load the dataset
df = pd.read_csv("../data/raw/train.csv")
df.head()

# Split the data into features and target variable
X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]

# Identify numeric and categorical columns
num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object"]).columns

num_imputer = SimpleImputer(strategy="median")
cat_imputer = SimpleImputer(strategy="most_frequent")

# Create an instance of the OneHotEncoder
encoder = OneHotEncoder(handle_unknown="ignore")

#Create pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_imputer, num_cols),
        ("cat", encoder, cat_cols)
    ]
)

##### Train the model #####
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create a pipeline that combines the preprocessor and the linear regression model
model1 = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

model2 = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))
])

model3 = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", XGBRegressor(random_state=42))
])

# Fit the model to the training data
model1.fit(X_train, y_train)
model2.fit(X_train, y_train)
model3.fit(X_train, y_train)

###### Evaluate the model ######

from sklearn.metrics import mean_squared_error
import numpy as np
# Make predictions on the test set
y_pred1 = model1.predict(X_test)
y_pred2 = model2.predict(X_test)
y_pred3 = model3.predict(X_test)

# Calculate the root mean squared error (RMSE)
rmse1 = np.sqrt(mean_squared_error(y_test, y_pred1))
rmse2 = np.sqrt(mean_squared_error(y_test, y_pred2))
rmse3 = np.sqrt(mean_squared_error(y_test, y_pred3))

print("RMSE (Linear Regression):", rmse1)
print("RMSE (Random Forest):", rmse2)
print("RMSE (XGBoost):", rmse3)

##### Visualize the best results ######
import matplotlib.pyplot as plt

plt.scatter(y_test, y_pred3)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted Prices")
plt.show()

#Tree-based models significantly outperform linear regression. 
#XGBoost achieved the best performance, indicating its ability to capture complex patterns.



