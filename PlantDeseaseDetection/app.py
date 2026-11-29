import os
import uuid
from flask import Flask, render_template, request

from predict import predict_disease
from disease_info import disease_information

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# -----------------------------
# Format disease names
# -----------------------------
def format_disease_name(name):
    return (
        name.replace("___", " ")
            .replace("__", " ")
            .replace("_", " ")
            .title()
    )


# -----------------------------
# Disease Severity
# -----------------------------
def get_severity(disease):

    healthy = [
        "Pepper__bell___healthy",
        "Potato___healthy",
        "Tomato_healthy"
    ]

    high = [
        "Potato___Late_blight",
        "Tomato_Late_blight",
        "Tomato__Tomato_YellowLeaf__Curl_Virus",
        "Tomato__Tomato_mosaic_virus"
    ]

    if disease in healthy:
        return "🟢 Healthy"

    elif disease in high:
        return "🔴 High"

    else:
        return "🟡 Moderate"


# -----------------------------
# Recommendation
# -----------------------------
def get_recommendation(disease):

    if "healthy" in disease.lower():
        return "Continue proper irrigation, balanced nutrition, and regular monitoring."

    if "virus" in disease.lower():
        return "Remove infected plants immediately and control insect vectors."

    if "blight" in disease.lower():
        return "Apply recommended fungicides and remove infected leaves."

    if "bacterial" in disease.lower():
        return "Use copper-based bactericides and avoid overhead watering."

    return "Monitor the plant regularly and follow recommended agricultural practices."


# -----------------------------
# Home Page
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------
# Prediction
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "No image uploaded."

    file = request.files["image"]

    if file.filename == "":
        return "No image selected."

    extension = os.path.splitext(file.filename)[1]

    filename = str(uuid.uuid4()) + extension

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(filepath)

    # Prediction
    disease, confidence, img, top3 = predict_disease(filepath)

    # Unknown plant detection
    if confidence < 70:

        return render_template(
            "result.html",
            image=filename,
            disease="Unknown Plant",
            confidence=round(confidence, 2),
            symptoms="Unable to confidently identify this plant.",
            treatment="Please upload a clearer image.",
            prevention="Use a leaf image belonging to the supported dataset.",
            severity="⚪ Unknown",
            recommendation="Capture the leaf in good lighting.",
            top3=top3
        )

    info = disease_information.get(
        disease,
        {
            "symptoms": "Information not available.",
            "treatment": "Information not available.",
            "prevention": "Information not available."
        }
    )

    return render_template(

        "result.html",

        image=filename,

        disease=format_disease_name(disease),

        confidence=round(confidence, 2),

        symptoms=info["symptoms"],

        treatment=info["treatment"],

        prevention=info["prevention"],

        severity=get_severity(disease),

        recommendation=get_recommendation(disease),

        top3=top3

    )


# -----------------------------
# Run Flask
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)