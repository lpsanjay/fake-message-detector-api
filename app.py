from flask import Flask, request, jsonify
import joblib

# Create Flask app
app = Flask(__name__)

# Load trained machine learning model
model = joblib.load("model/spam_model.pkl")


@app.route("/predict", methods=["POST"])
def predict():

    # Get message from request
    data = request.json
    message = data["message"]

    # Predict result
    prediction = model.predict([message])[0]

    # Get confidence score
    probability = model.predict_proba([message])[0][1]

    # Convert prediction to readable text
    if prediction == 1:
        result = "⚠️ Fake / Spam Message"
    else:
        result = "✅ Legitimate Message"

    # Return result as JSON
    return jsonify({
        "result": result,
        "confidence": float(probability)
    })


@app.route("/")
def home():
    return "AI Fake Message Detection API is running"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
