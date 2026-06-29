from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model
model = joblib.load("model (1).pkl")

# Uncomment only if your model was trained on scaled data
# scaler = joblib.load("scaler.pkl")

# Wine dataset feature names
feature_names = [
    "Alcohol",
    "Malic Acid",
    "Ash",
    "Alcalinity of Ash",
    "Magnesium",
    "Total Phenols",
    "Flavanoids",
    "Nonflavanoid Phenols",
    "Proanthocyanins",
    "Color Intensity",
    "Hue",
    "OD280/OD315",
    "Proline"
]


@app.route("/")
def home():
    return render_template("index.html", features=feature_names)


@app.route("/predict", methods=["POST"])
def predict():

    values = []

    for feature in feature_names:
        values.append(float(request.form[feature]))

    values = np.array(values).reshape(1, -1)

    # Uncomment if scaler is required
    # values = scaler.transform(values)

    prediction = model.predict(values)[0]

    confidence = None

    if hasattr(model, "predict_proba"):
        confidence = round(np.max(model.predict_proba(values))*100,2)

    return render_template(
        "index.html",
        features=feature_names,
        prediction=prediction,
        confidence=confidence
    )


if __name__ == "__main__":
    app.run(debug=True)