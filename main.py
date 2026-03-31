# import numpy as np

# import pandas as pd

# import seaborn as sns

# import matplotlib.pyplot as plt

# import warnings


# warnings.filterwarnings('ignore')

# df = pd.read_csv('insurance.csv')

# print(df)

# #EDA

# print(df.shape)

# print(df.head)

# print(df.describe()) 

# print(df.isnull().sum()) 

# print(df.columns)

# numeric_columns = ['age', 'bmi', 'charges']

# for col in numeric_columns:
#     plt.figure(figsize=(6,4))   
#     sns.histplot(df[col],kde=True,bins = 20)
#     plt.title(col)
#     plt.show()

#     sns.countplot(x=df['children'])
#     plt.show()

#     sns.countplot(x=df['sex'])
#     plt.show()

# for col in numeric_columns:
#     sns.boxplot(x=df[col])
#     plt.show()

#     plt.figure(figsize=(8,6))
#     sns.heatmap(df.corr(numeric_only=True),annot=True)
#     plt.show()

# #data cleaning and preprocessing :- 

# df_cleaned = df.copy()
# print(df_cleaned.head())

# print(df_cleaned.drop_duplicates(inplace=True))

# print(df_cleaned.dtypes) 

# print(df_cleaned['sex'].value_counts())


# # encode,ale to 0 anmd female to 1

# df_cleaned['sex']=df_cleaned['sex'].map({"male":0,"female" : 1})
# print(df_cleaned['sex'])
# print(df_cleaned.head())

# df_cleaned['smoker'] = df_cleaned['smoker'].map({"yes":1,"no":0})
# print(df_cleaned['smoker'])
# print(df_cleaned.head())

# df_cleaned.rename(columns={
#     'sex' : 'is_female',
#     'smoker' : 'is_smoker'
# },inplace=True)

# print(df_cleaned.head())

# print(df['region'].value_counts())

# df_cleaned = pd.get_dummies(df_cleaned,columns=['region'],drop_first=True)

# print(df_cleaned.head())

# df_cleaned = df_cleaned.astype(int)
# print(df_cleaned)



# #Feature enigneering and extraction 


# sns.histplot(df['bmi'])
# plt.show()

# df_cleaned['bmi_category'] = pd.cut(
#     df_cleaned['bmi'],
#     bins=[0, 18.5, 24.9, 29.9, float('inf')],
#     labels=['Underweight', 'Normal', 'OverWeight', 'Obese']
# )

# print(df_cleaned)

# df_cleaned = pd.get_dummies(
#     df_cleaned,
#     columns=[ 'region', 'bmi_category'],
#     drop_first=True
# )

# print(df_cleaned.head())


# print(df_cleaned.columns)

# from sklearn.preprocessing import StandardScaler
# cols = ['age','bmi','children']

# scaler = StandardScaler()
# df_cleaned[cols] = scaler.fit_transform(df_cleaned[cols])

# print(df_cleaned.head())


# from scipy.stats import pearsonr

# selected_fearures = [
#     'age', 'is_female', 'bmi', 'children', 'is_smoker', 'charges',
#     'region_northwest', 'region_southeast', 'region_southwest',
#     'bmi_category_Normal', 'bmi_category_OverWeight', 'bmi_category_Obese'
# ]

# correlations = {
#     feature: pearsonr(df_cleaned[feature],df_cleaned['charges']) [0]
#     for feature in selected_fearures
# }

# correlation_df = pd.DataFrame(list(correlations.items()),columns = ['Feature','Pearson Correlation'])

# print(correlation_df.sort_values(by='Pearson Correlation',ascending=True))


# ==============================
# 📌 1. Import Libraries
# ==============================

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')


# ==============================
# 📌 2. Load Dataset
# ==============================

df = pd.read_csv('insurance.csv')

print("First 5 Rows:\n", df.head())
print("\nShape:", df.shape)
print("\nColumns:", df.columns)
print("\nData Info:")
print(df.info())

print("\nStatistical Summary:\n", df.describe())
print("\nMissing Values:\n", df.isnull().sum())


# ==============================
# 📌 3. Exploratory Data Analysis (EDA)
# ==============================

# -------- Univariate Analysis --------

numeric_columns = ['age', 'bmi', 'charges']

for col in numeric_columns:
    plt.figure(figsize=(6,4))
    sns.histplot(df[col], kde=True, bins=20)
    plt.title(f'Distribution of {col}')
    plt.xlabel(col)
    plt.ylabel('Frequency')
    plt.show()


# -------- Categorical Analysis --------

plt.figure(figsize=(6,4))
sns.countplot(x=df['children'])
plt.title("Children Count")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x=df['sex'])
plt.title("Gender Count")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x=df['smoker'])
plt.title("Smoker Count")
plt.show()


# -------- Boxplots (Outlier Detection) --------

for col in numeric_columns:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df[col])
    plt.title(f'Boxplot of {col}')
    plt.show()


# -------- Correlation Heatmap --------

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


# ==============================
# 📌 4. Data Cleaning
# ==============================

df_cleaned = df.copy()

# Remove duplicates
df_cleaned.drop_duplicates(inplace=True)

print("\nAfter Removing Duplicates:", df_cleaned.shape)


# ==============================
# 📌 5. Encoding Categorical Variables
# ==============================

# Binary Encoding
df_cleaned['sex'] = df_cleaned['sex'].map({'male': 0, 'female': 1})
df_cleaned['smoker'] = df_cleaned['smoker'].map({'no': 0, 'yes': 1})

# Rename columns
df_cleaned.rename(columns={
    'sex': 'is_female',
    'smoker': 'is_smoker'
}, inplace=True)

# One-Hot Encoding for region
df_cleaned = pd.get_dummies(df_cleaned, columns=['region'], drop_first=True)

print("\nAfter Encoding:\n", df_cleaned.head())


# ==============================
# 📌 6. Feature Engineering
# ==============================

# BMI Category Creation
df_cleaned['bmi_category'] = pd.cut(
    df_cleaned['bmi'],
    bins=[0, 18.5, 24.9, 29.9, float('inf')],
    labels=['Underweight', 'Normal', 'Overweight', 'Obese']
)

# One-Hot Encoding BMI Category
df_cleaned = pd.get_dummies(
    df_cleaned,
    columns=['bmi_category'],
    drop_first=True
)

print("\nAfter Feature Engineering:\n", df_cleaned.head())


# ==============================
# 📌 7. Correlation Analysis (Before Scaling)
# ==============================

from scipy.stats import pearsonr

selected_features = [
    'age', 'is_female', 'bmi', 'children', 'is_smoker', 'charges',
    'region_northwest', 'region_southeast', 'region_southwest',
    'bmi_category_Normal', 'bmi_category_Overweight', 'bmi_category_Obese'
]

correlations = {
    feature: pearsonr(df_cleaned[feature], df_cleaned['charges'])[0]
    for feature in selected_features
}

correlation_df = pd.DataFrame(
    list(correlations.items()),
    columns=['Feature', 'Pearson Correlation']
)

print("\nFeature Correlation with Charges:\n")
print(correlation_df.sort_values(by='Pearson Correlation', ascending=False))


# ==============================
# 📌 8. Feature Scaling
# ==============================

from sklearn.preprocessing import StandardScaler

cols = ['age', 'bmi', 'children']

scaler = StandardScaler()
df_cleaned[cols] = scaler.fit_transform(df_cleaned[cols])

print("\nAfter Scaling:\n", df_cleaned.head())


# ==============================
# 📌 9. Final Dataset Info
# ==============================

print("\nFinal Dataset Shape:", df_cleaned.shape)
print("\nFinal Columns:\n", df_cleaned.columns)
