from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# ==========================
# Load Model Files
# ==========================
model = pickle.load(
    open("absenteeism_model.pkl", "rb")
)

scaler = pickle.load(
    open("scaler.pkl", "rb")
)

label_encoders = pickle.load(
    open("label_encoders.pkl", "rb")
)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    age = int(request.form["age"])
    department = int(request.form["department"])
    job_role = int(request.form["job_role"])
    years_company = float(
        request.form["years_company"]
    )
    income = float(
        request.form["income"]
    )
    distance = float(
        request.form["distance"]
    )
    satisfaction = int(
        request.form["satisfaction"]
    )
    health = int(
        request.form["health"]
    )
    previous_absence = float(
        request.form["previous_absence"]
    )

    features = np.array([[
        age,
        department,
        job_role,
        years_company,
        income,
        distance,
        satisfaction,
        health,
        previous_absence
    ]])

    scaled_data = scaler.transform(
        features
    )

    prediction = model.predict(
        scaled_data
    )[0]

    confidence = np.max(
        model.predict_proba(
            scaled_data
        )
    ) * 100

    if prediction == 1:
        result = "Likely to be Absent"
        risk = "High Risk"
    else:
        result = "Not Likely to be Absent"
        risk = "Low Risk"

    return render_template(
        "result.html",
        prediction=result,
        confidence=round(confidence, 2),
        risk=risk
    )


if __name__ == "__main__":
    app.run(debug=True)