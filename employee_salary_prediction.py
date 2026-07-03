import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# EMPLOYEE SALARY PREDICTION PROJECT
# ==========================================

print("=" * 60)
print("      EMPLOYEE SALARY PREDICTION PROJECT")
print("=" * 60)

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("data/employee_salary.csv")

print("\nDataset Loaded Successfully!")

# ==========================================
# DISPLAY FIRST 5 ROWS
# ==========================================

print("\n========== FIRST 5 ROWS ==========\n")
print(df.head())

# ==========================================
# DATASET SHAPE
# ==========================================

print("\n========== DATASET SHAPE ==========")
print(df.shape)

# ==========================================
# COLUMN NAMES
# ==========================================

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# ==========================================
# DATASET INFORMATION
# ==========================================

print("\n========== DATASET INFORMATION ==========\n")
df.info()

# ==========================================
# MISSING VALUES
# ==========================================

print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())

# ==========================================
# STATISTICAL SUMMARY
# ==========================================

print("\n========== STATISTICAL SUMMARY ==========\n")
print(df.describe())

# ==========================================
# SALARY ANALYSIS
# ==========================================

print("\n========== SALARY ANALYSIS ==========\n")

print(f"Minimum Salary : {df['Salary'].min():,.0f}")
print(f"Maximum Salary : {df['Salary'].max():,.0f}")
print(f"Average Salary : {df['Salary'].mean():,.2f}")
print(f"Median Salary  : {df['Salary'].median():,.2f}")

print("\nEmployees having Salary less than 1000:\n")
print(df[df["Salary"] < 1000])

# ==========================================
# DATA CLEANING
# ==========================================

print("\n========== DATA CLEANING ==========\n")

df = df.dropna()

print("Dataset Shape After Cleaning:")
print(df.shape)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# ==========================================
# REMOVE OUTLIERS
# ==========================================

print("\n========== REMOVE OUTLIERS ==========\n")

df = df[df["Salary"] >= 1000]

print("Dataset Shape After Removing Salary Outliers:")
print(df.shape)

print("\nNew Minimum Salary:")
print(df["Salary"].min())

# ==========================================
# GRAPH 1 : SALARY DISTRIBUTION
# ==========================================

plt.figure(figsize=(10,6))

plt.hist(df["Salary"], bins=30, edgecolor="black")

plt.title("Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Number of Employees")

plt.tight_layout()

plt.savefig("images/salary_distribution.png")

plt.show()
plt.close()

print("\nSalary Distribution Graph Saved.")

# ==========================================
# GRAPH 2 : AGE VS SALARY
# ==========================================

plt.figure(figsize=(10,6))

plt.scatter(df["Age"], df["Salary"], alpha=0.6)

plt.title("Age vs Salary")
plt.xlabel("Age")
plt.ylabel("Salary")

plt.grid(True)

plt.tight_layout()

plt.savefig("images/age_vs_salary.png")

plt.show()
plt.close()

print("Age vs Salary Graph Saved.")

# ==========================================
# GRAPH 3 : EXPERIENCE VS SALARY
# ==========================================

plt.figure(figsize=(10,6))

plt.scatter(
    df["Years of Experience"],
    df["Salary"],
    alpha=0.6,
    color="green"
)

plt.title("Experience vs Salary")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")

plt.grid(True)

plt.tight_layout()

plt.savefig("images/experience_vs_salary.png")

plt.show()
plt.close()

print("Experience vs Salary Graph Saved.")

# ==========================================
# CORRELATION
# ==========================================

print("\n========== CORRELATION ==========\n")

numeric_df = df.select_dtypes(include="number")

print(numeric_df.corr())

print("\nEDA Completed Successfully!")

# ==========================================
# END OF PART 1
# ==========================================


# ==========================================
# MACHINE LEARNING
# ==========================================

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
)
import joblib

print("\n========== LABEL ENCODING ==========\n")

# Create Label Encoders
gender_encoder = LabelEncoder()
education_encoder = LabelEncoder()
job_encoder = LabelEncoder()

# Encode Categorical Columns
df["Gender"] = gender_encoder.fit_transform(df["Gender"])
df["Education Level"] = education_encoder.fit_transform(df["Education Level"])
df["Job Title"] = job_encoder.fit_transform(df["Job Title"])

print("Encoding Completed Successfully!")

# ==========================================
# FEATURES & TARGET
# ==========================================

X = df[
    [
        "Age",
        "Gender",
        "Education Level",
        "Job Title",
        "Years of Experience",
    ]
]

y = df["Salary"]

print("\nFeatures Shape :", X.shape)
print("Target Shape   :", y.shape)

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ==========================================
# MODEL TRAINING
# ==========================================

model = LinearRegression()

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# ==========================================
# PREDICTION
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# MODEL EVALUATION
# ==========================================

print("\n========== MODEL PERFORMANCE ==========\n")

print("R2 Score :", round(r2_score(y_test, y_pred), 4))

print(
    "MAE :",
    round(mean_absolute_error(y_test, y_pred), 2),
)

print(
    "MSE :",
    round(mean_squared_error(y_test, y_pred), 2),
)

rmse = mean_squared_error(
    y_test,
    y_pred,
) ** 0.5

print("RMSE :", round(rmse, 2))

# ==========================================
# SAVE MODEL
# ==========================================

joblib.dump(model, "model/salary_prediction_model.pkl")

print("\nModel Saved Successfully!")

# ==========================================
# USER PREDICTION
# ==========================================

# ==========================================
# FINAL SALARY PREDICTION (MENU BASED)
# ==========================================

print("\n========== SALARY PREDICTION ==========\n")

# Age
age = float(input("Enter Age : "))

# -------------------------
# Gender
# -------------------------
print("\nSelect Gender")
print("1. Male")
print("2. Female")

gender_choice = input("Enter Choice : ")

if gender_choice == "1":
    gender = "Male"
elif gender_choice == "2":
    gender = "Female"
else:
    print("Invalid Choice!")
    exit()

# -------------------------
# Education
# -------------------------

education_list = list(education_encoder.classes_)

print("\nSelect Education Level")

for i, edu in enumerate(education_list, start=1):
    print(f"{i}. {edu}")

edu_choice = int(input("Enter Choice : "))

if edu_choice < 1 or edu_choice > len(education_list):
    print("Invalid Choice!")
    exit()

education = education_list[edu_choice - 1]

# -------------------------
# Job Title
# -------------------------

job_list = list(job_encoder.classes_)

print("\nAvailable Job Titles")

for i, job_name in enumerate(job_list, start=1):
    print(f"{i}. {job_name}")

job_choice = int(input("Enter Choice : "))

if job_choice < 1 or job_choice > len(job_list):
    print("Invalid Choice!")
    exit()

job = job_list[job_choice - 1]

# -------------------------
# Experience
# -------------------------

experience = float(input("\nEnter Years of Experience : "))

# Encode

gender = gender_encoder.transform([gender])[0]
education = education_encoder.transform([education])[0]
job = job_encoder.transform([job])[0]

# Prediction

prediction = model.predict([[
    age,
    gender,
    education,
    job,
    experience
]])

print("\n" + "=" * 50)
print("Predicted Salary : ₹{:,.2f}".format(prediction[0]))
print("=" * 50)

print("\nPROJECT COMPLETED SUCCESSFULLY!")