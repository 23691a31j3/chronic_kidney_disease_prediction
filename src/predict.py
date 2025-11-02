# src/predict.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import traceback
import os
from predict_model import predict_ckd

app = Flask(__name__)
CORS(app)

@app.route("/health")
def health():
    return jsonify({"status": "ok", "service": "ckd-predictor"})

@app.route("/predict", methods=["POST"])
def predict_route():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON payload provided"}), 400

        # Expect either a dict of features or list for batch
        if isinstance(data, list):
            results = []
            for item in data:
                results.append(predict_ckd(item))
            return jsonify({"results": results})
        else:
            res = predict_ckd(data)
            return jsonify(res)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
