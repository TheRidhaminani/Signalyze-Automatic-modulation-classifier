import os, sys, pickle, logging
import numpy as np
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(__file__))

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("amc.server")

model = None
label_encoder = None

def load_model():
    global model, label_encoder
    try:
        import tensorflow as tf
        ckpt = "checkpoints/best_model.keras"
        if not os.path.exists(ckpt):
            log.warning(f"No model at {ckpt} — run training first")
            return False
        model = tf.keras.models.load_model(ckpt)
        le_path = "data/processed/label_encoder.pkl"
        with open(le_path, "rb") as f:
            label_encoder = pickle.load(f)
        log.info(f"Model loaded — classes: {list(label_encoder.classes_)}")
        return True
    except Exception as e:
        log.error(f"Model load failed: {e}")
        return False

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/status")
def status():
    return jsonify({
        "model_loaded": model is not None,
        "classes": list(label_encoder.classes_) if label_encoder else [],
        "version": "1.0.0"
    })

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 503
    try:
        # ── Accept JSON (synthetic signal) ──────────────
        if request.is_json:
            data = request.get_json()
            I = np.array(data["I"], dtype=np.float32)
            Q = np.array(data["Q"], dtype=np.float32)
            iq = np.stack([I, Q], axis=-1)          # (128, 2)

        # ── Accept .npy file upload ──────────────────────
        elif "file" in request.files:
            f = request.files["file"]
            tmp = "/tmp/upload.npy"
            f.save(tmp)
            arr = np.load(tmp, allow_pickle=True)
            if arr.shape == (2, 128):
                arr = arr.T                           # → (128, 2)
            elif arr.shape != (128, 2):
                return jsonify({"error": f"Bad shape {arr.shape}, expected (128,2) or (2,128)"}), 400
            iq = arr.astype(np.float32)

        else:
            return jsonify({"error": "Send JSON with I/Q arrays or a .npy file"}), 400

        # ── Normalise ────────────────────────────────────
        mean = iq.mean(axis=0, keepdims=True)
        std  = iq.std(axis=0, keepdims=True) + 1e-8
        iq   = (iq - mean) / std

        # ── Predict ──────────────────────────────────────
        x = iq[np.newaxis, ...]                      # (1, 128, 2)
        probs = model.predict(x, verbose=0)[0]
        pred_idx  = int(np.argmax(probs))
        pred_class = label_encoder.classes_[pred_idx]
        confidence = float(probs[pred_idx])

        prob_dict = {
            label_encoder.classes_[i]: float(probs[i])
            for i in range(len(label_encoder.classes_))
        }

        log.info(f"Predicted: {pred_class} ({confidence:.3f})")
        return jsonify({
            "prediction":    pred_class,
            "confidence":    confidence,
            "probabilities": prob_dict
        })

    except Exception as e:
        log.error(f"Prediction error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    load_model()
    app.run(host="0.0.0.0", port=5000, debug=False)