from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

# Create Flask app
app = Flask(__name__)

# Enable CORS so frontend can call the API
CORS(app)

# Load trained ML model
model = joblib.load("model/spam_model.pkl")


# Home route (just to check if API is running)
@app.route("/")
def home():
    return "AI Fake Message Detection API is running"


# Prediction route
@app.route("/predict", methods=["POST"])
def predict():

    # Get message from request
    data = request.get_json()
    message = data["message"]

    # Make prediction
    prediction = model.predict([message])[0]

    # Confidence score
    probability = model.predict_proba([message])[0][1]

    # Convert prediction to readable text
    if prediction == 1:
        result = "⚠ Fake / Spam Message"
    else:
        result = "✅ Legitimate Message"

    # Return response
    return jsonify({
        "prediction": result,
        "confidence": round(probability * 100, 2)
    })


# Run server
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
