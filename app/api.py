from flask import Blueprint, request, jsonify
from collections import OrderedDict
import time
import torch
import time as system_time

from app.services.predictor import TransformerPredictor
from src.config import Config

api = Blueprint("api", __name__)

predictor = TransformerPredictor()

THRESHOLD = 0.5

# Track service start time
START_TIME = system_time.time()


@api.route("/api/health", methods=["GET"])
def health():
    """
    Lightweight health check endpoint.
    Does NOT run inference.
    """

    uptime_seconds = round(system_time.time() - START_TIME, 2)

    return jsonify({
        "status": "healthy",
        "model_loaded": predictor is not None,
        "device": Config.DEVICE.type,
        "gpu_available": torch.cuda.is_available(),
        "uptime_seconds": uptime_seconds
    }), 200


@api.route("/api/predict", methods=["POST"])
def predict():

    if not request.is_json:
        return jsonify({
            "error": "Request must be JSON",
            "example": {"text": "You are an idiot"}
        }), 400

    data = request.get_json()

    if "text" not in data:
        return jsonify({
            "error": "Missing 'text' field in request body"
        }), 400

    text = data["text"]

    if not isinstance(text, str) or len(text.strip()) == 0:
        return jsonify({
            "error": "Text must be a non-empty string"
        }), 400

    # ---------------------------
    # Start timing
    # ---------------------------
    start_time = time.perf_counter()

    raw_result = predictor.predict(text)

    if Config.DEVICE.type == "cuda":
        torch.cuda.synchronize()

    end_time = time.perf_counter()
    inference_time_ms = (end_time - start_time) * 1000

    clean_result = {
        k: float(v) for k, v in raw_result.items()
    }

    sorted_items = sorted(
        clean_result.items(),
        key=lambda x: x[1],
        reverse=True
    )

    sorted_result = OrderedDict(sorted_items)

    predicted_labels = [
        label for label, score in sorted_items
        if score >= THRESHOLD
    ]

    response = {
        "input_text": text,
        "probabilities": sorted_result,
        "predicted_labels": predicted_labels,
        "threshold": THRESHOLD,
        "max_confidence": sorted_items[0][1],
        "inference_time_ms": round(inference_time_ms, 3),
        "device": Config.DEVICE.type
    }

    return jsonify(response), 200