from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd

app = Flask(__name__)
CORS(app)

model = pickle.load(open("model/model.pkl", "rb"))

def extract_features(file):
    df = pd.read_csv(file, header=None)
    row = df.iloc[0].values.tolist()

    # SAFETY CHECK
    if len(row) != 80:
        raise ValueError(f"EMG file must have exactly 80 values, found {len(row)}")

    return row

@app.route("/predict", methods=["POST"])
def predict():
    try:
        age = float(request.form["age"])
        hba1c = float(request.form["hba1c"])
        fasting = float(request.form["fasting"])
        pp = float(request.form["pp"])
        ncv = float(request.form["ncv"])

        file = request.files.get("file")

        if not file:
            return jsonify({"error": "EMG file is required"})

        emg_features = extract_features(file)

        final_features = [age, hba1c, fasting, pp, ncv] + emg_features

        prediction = model.predict([final_features])[0]

        #confidence
        proba = model.predict_proba([final_features])[0]
        confidence = round(max(proba) * 100, 2)

        result_map = {
            0: "No Neuropathy",
            1: "Mild Neuropathy",
            2: "Moderate Neuropathy",
            3: "Severe Neuropathy"
        }

        result = result_map.get(prediction, "Unknown")

        return jsonify({
            "result": result,
            "confidence": confidence
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True, port=5001)