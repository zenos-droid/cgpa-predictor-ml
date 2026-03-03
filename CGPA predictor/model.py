import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("student.csv")

while True:

    X = df[["StudyHours", "Attendance"]]
    y = df["CGPA"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nModel Evaluation:")
    print("MAE:", round(mae, 3))
    print("R2 Score:", round(r2, 3))

    study = float(input("\nEnter study hours: "))
    attendance = float(input("Enter attendance percentage: "))

    prediction = model.predict([[study, attendance]])
    predicted_cgpa = round(prediction[0], 2)

    print("\nPredicted CGPA:", predicted_cgpa)

    real = float(input("Enter actual CGPA (after result): "))

    new_row = {
        "StudyHours": study,
        "Attendance": attendance,
        "CGPA": real
    }

    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    df.to_csv("student.csv", index=False)

    print("\nModel updated with new data ✅")

    cont = input("\nDo you want to predict again? (yes/no): ")
    if cont.lower() != "yes":
        break