import streamlit as lit
import pandas as pd
import joblib


# title
lit.title("Student Performance Prediction Dashboard")

# instructions
lit.write("Upload your data and press GO!")

# load model

model = joblib.load("model/LogReg.pkl")
scale = joblib.load("model/scale.pkl")

# allows user to upload csv file

file = lit.file_uploader("UPLOAD HERE", type=["csv"])

# checks if file is uploaded

if file is not None:

    # loads dataset
    df = pd.read_csv(file)

    lit.write("UPLOAD SUCESSFUL")

    # shows user dataset is loaded
    lit.dataframe(df.head())

    # runs model on their data
    if lit.button("go"):
        features = ["previous_score", "math_prev_score", "science_prev_score", "language_prev_score", "attendance_percentage", "homework_completion_rate"]

        # performs predictions using my model
        x = df[features]
        x_scaled = scale.transform(x)
        predictions = model.predict(x_scaled)

        # df["Prediction"] = predictions
        df["Prediction"] = ["At risk" if p == 1 else "Not at risk" for p in predictions]

        # reorganises columns

        # putting prediction at the front
        columns = list(df.columns)
        columns.remove("Prediction")
        df = df[["Prediction"] + columns]

        # putting id at the front
        columns = list(df.columns)
        columns.remove("student_id")
        df = df[["student_id"] + columns]


        # shows predictions

        total = len(df)
        at_risk = len(df[df["Prediction"] == "At risk"])
        stat = round(at_risk / total *100)

        lit.write("Total Students: ", total)
        lit.write("Total Students at risk: ", at_risk)
        lit.write("Percentage at risk: ", stat, "%")

        # lit.dataframe(df)

        # At risk only Students
        lit.subheader("At Risk Students")
        lit.dataframe(df[df["Prediction"] == "At risk"])

        # graphs

        lit.subheader("At risk vs Not at risk")
        num1 = df["Prediction"].value_counts()
        lit.bar_chart(num1)
        

        lit.download_button("Download Results", df.to_csv(index=False), "results.csv")
        lit.subheader("DISCLAIMER")
        lit.write("This is only a prediction and not a fact!")