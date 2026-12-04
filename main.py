
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# GLOBAL VARIABLES

df = None
X = None
y = None

X_train = None
X_test = None
y_train = None
y_test = None

model = None
y_pred = None


# LOAD DATASET

def load_dataset():

    global df

    if df is None:
        try:
            df = pd.read_csv("student-mat.csv")
            print("\nDataset loaded successfully!")

        except FileNotFoundError:
            print("\nError: student-mat.csv file not found!")
            print("Keep the CSV file in the same folder as main.py.")
            return False

    return True


# TASK 1: DATASET UNDERSTANDING

def dataset_understanding():

    if not load_dataset():
        return

    print("\n========== TASK 1: DATASET UNDERSTANDING ==========")

    print("\nFirst 10 Records:")
    print(df.head(10).to_string())

    print("\nDataset Shape:")
    print("Number of Records:", df.shape[0])
    print("Number of Features:", df.shape[1])

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nTotal Missing Values:")
    print(df.isnull().sum().sum())

    print("\nNumerical Variables:")
    print(df.select_dtypes(include=["number"]).columns.tolist())

    print("\nCategorical Variables:")
    print(df.select_dtypes(include=["object"]).columns.tolist())

    global X, y

    X = df.drop("Final Grade", axis=1)
    y = df["Final Grade"]

    print("\nInput Features (X):")
    print(X.columns.tolist())

    print("\nTarget Variable (y):")
    print(y.name)

    print("\nNumber of Input Features:", X.shape[1])

    print("\n========== TASK 1 COMPLETED ==========")


# TASK 2: EXPLORATORY DATA ANALYSIS

def exploratory_data_analysis():

    if not load_dataset():
        return

    print("\n========== TASK 2: EXPLORATORY DATA ANALYSIS ==========")

    # Graph 1: Distribution of Final Grades

    plt.figure(figsize=(8, 5))
    plt.hist(df["Final Grade"], bins=20, edgecolor="black")
    plt.title("Distribution of Final Grades")
    plt.xlabel("Final Grade")
    plt.ylabel("Number of Students")
    plt.show()

    # Graph 2: Correlation Heatmap

    correlation = df.corr(numeric_only=True)

    plt.figure(figsize=(10, 7))
    plt.imshow(correlation, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")

    plt.xticks(range(len(correlation.columns)),
               correlation.columns, rotation=45, ha="right")
    plt.yticks(range(len(correlation.columns)), correlation.columns)

    for i in range(len(correlation.columns)):
        for j in range(len(correlation.columns)):
            plt.text(j, i, round(correlation.iloc[i, j], 2),
                     ha="center", va="center")

    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    # Graph 3: Weekly Study Time vs Final Grade

    plt.figure(figsize=(8, 5))
    plt.boxplot(
        [df[df["Weekly Study Time"] == value]["Final Grade"]
         for value in sorted(df["Weekly Study Time"].dropna().unique())],
        tick_labels=sorted(df["Weekly Study Time"].dropna().unique())
    )
    plt.title("Weekly Study Time vs Final Grade")
    plt.xlabel("Weekly Study Time")
    plt.ylabel("Final Grade")
    plt.show()

    # Graph 4: School Absences vs Final Grade

    plt.figure(figsize=(8, 5))
    plt.scatter(df["School Absences"], df["Final Grade"])
    plt.title("School Absences vs Final Grade")
    plt.xlabel("School Absences")
    plt.ylabel("Final Grade")
    plt.show()

    # Graph 5: First and Second Period Grades vs Final Grade

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.scatter(df["First Period Grade"], df["Final Grade"])
    plt.title("First Period Grade vs Final Grade")
    plt.xlabel("First Period Grade")
    plt.ylabel("Final Grade")

    plt.subplot(1, 2, 2)
    plt.scatter(df["Second Period Grade"], df["Final Grade"])
    plt.title("Second Period Grade vs Final Grade")
    plt.xlabel("Second Period Grade")
    plt.ylabel("Final Grade")

    plt.tight_layout()
    plt.show()

    # Identify important features

    important_features = (
        correlation["Final Grade"]
        .drop("Final Grade")
        .abs()
        .sort_values(ascending=False)
    )

    print("\nMost Relevant Features:")
    print(important_features)

    print("\n========== TASK 2 COMPLETED ==========")


# TASK 3: DATA PREPROCESSING

def data_preprocessing():

    global X, y
    global X_train, X_test, y_train, y_test

    if not load_dataset():
        return

    print("\n========== TASK 3: DATA PREPROCESSING ==========")

    # Separate input and target columns

    X = df.drop("Final Grade", axis=1)
    y = df["Final Grade"]

    # Handle missing values

    X = X.fillna(X.median())
    y = y.fillna(y.median())

    print("\nMissing values handled successfully.")

    # Split dataset into training and testing data

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("\nData Split Completed!")

    print("Training Records:", X_train.shape[0])
    print("Testing Records:", X_test.shape[0])

    print("\nInput Features:", X.shape[1])

    print("\n========== TASK 3 COMPLETED ==========")


# TASK 4: TRAIN LINEAR REGRESSION MODEL

def train_model():

    global model

    if X_train is None:
        print("\nPlease perform Task 3 first.")
        return

    print("\n========== TASK 4: MODEL TRAINING ==========")

    # Create Linear Regression model

    model = LinearRegression()

    # Train the model

    model.fit(X_train, y_train)

    print("\nLinear Regression Model Trained Successfully!")

    print("\nModel Intercept:", model.intercept_)

    print("\n========== TASK 4 COMPLETED ==========")


# TASK 5: MODEL EVALUATION

def model_evaluation():

    global y_pred

    if model is None:
        print("\nPlease perform Task 3 and Task 4 first.")
        return

    print("\n========== TASK 5: MODEL EVALUATION ==========")

    # Predict test data

    y_pred = model.predict(X_test)

    # Calculate evaluation metrics

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("\nMean Absolute Error (MAE):", round(mae, 2))
    print("Mean Squared Error (MSE):", round(mse, 2))
    print("Root Mean Squared Error (RMSE):", round(rmse, 2))
    print("R2 Score:", round(r2, 2))

    print("\n========== TASK 5 COMPLETED ==========")


# TASK 6: DATA VISUALIZATION

def data_visualization():

    if model is None:
        print("\nPlease perform Task 3 and Task 4 first.")
        return

    print("\n========== TASK 6: DATA VISUALIZATION ==========")

    predictions = model.predict(X_test)

    # Graph 1: Actual vs Predicted Grades

    plt.figure(figsize=(8, 5))
    plt.scatter(y_test, predictions)
    plt.plot([0, 20], [0, 20], linestyle="--")
    plt.title("Actual Grades vs Predicted Grades")
    plt.xlabel("Actual Grades")
    plt.ylabel("Predicted Grades")
    plt.show()

    # Graph 2: Prediction Errors

    errors = y_test - predictions

    plt.figure(figsize=(8, 5))
    plt.hist(errors, bins=15, edgecolor="black")
    plt.title("Distribution of Prediction Errors")
    plt.xlabel("Prediction Error")
    plt.ylabel("Number of Students")
    plt.show()

    # Graph 3: Feature Importance using Model Coefficients

    plt.figure(figsize=(10, 5))
    plt.bar(X.columns, model.coef_)
    plt.title("Linear Regression Feature Coefficients")
    plt.xlabel("Features")
    plt.ylabel("Coefficient")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

    print("\n========== TASK 6 COMPLETED ==========")


# TASK 7: PREDICT STUDENT FINAL GRADE

def predict_student_grade():

    if model is None:
        print("\nPlease perform Task 3 and Task 4 first.")
        return

    print("\n========== TASK 7: STUDENT GRADE PREDICTION ==========")

    print("\nEnter the student's information:")

    try:
        age = float(input("Student Age: "))
        study_time = float(input("Weekly Study Time (1-4): "))
        failures = float(input("Number of Past Failures: "))
        absences = float(input("School Absences: "))
        first_grade = float(input("First Period Grade (0-20): "))
        second_grade = float(input("Second Period Grade (0-20): "))

        # Create input data for prediction

        student_data = pd.DataFrame([[
            age,
            study_time,
            failures,
            absences,
            first_grade,
            second_grade
        ]], columns=X.columns)

        # Predict final grade

        prediction = model.predict(student_data)

        print("\nPredicted Final Grade:", round(prediction[0], 2))

        print("\n========== PREDICTION COMPLETED ==========")

    except ValueError:
        print("\nInvalid input! Please enter numbers only.")


# MAIN MENU

while True:

    print("\n========================================")
    print("     STUDENT PERFORMANCE PREDICTION")
    print("========================================")

    print("1. Dataset Understanding")
    print("2. Exploratory Data Analysis")
    print("3. Data Preprocessing")
    print("4. Train Linear Regression Model")
    print("5. Model Evaluation")
    print("6. Data Visualization")
    print("7. Predict Student Final Grade")
    print("0. Exit")

    choice = input("\nEnter your choice: ")

    if choice == "1":
        dataset_understanding()

    elif choice == "2":
        exploratory_data_analysis()

    elif choice == "3":
        data_preprocessing()

    elif choice == "4":
        train_model()

    elif choice == "5":
        model_evaluation()

    elif choice == "6":
        data_visualization()

    elif choice == "7":
        predict_student_grade()

    elif choice == "0":
        print("\nThank you for using Student Performance Prediction!")
        break

    else:
        print("\nInvalid choice! Please enter a number from 0 to 7.")
