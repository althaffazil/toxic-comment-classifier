from flask import Blueprint, render_template, request, redirect, url_for, session
from app.services.predictor import TransformerPredictor

main = Blueprint("main", __name__)

predictor = TransformerPredictor()

THRESHOLD = 0.5


@main.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":
        text = request.form.get("comment")

        if text:
            raw_result = predictor.predict(text)

            clean_result = {
                k: float(v) for k, v in raw_result.items()
            }

            session["result"] = clean_result
            session["text"] = text

        return redirect(url_for("main.home"))

    # GET request
    raw_result = session.pop("result", None)
    text = session.pop("text", "")

    result = None
    predicted_labels = []
    max_score = None

    if raw_result:
        # 🔥 SORT HERE (guaranteed correct order)
        sorted_items = sorted(
            raw_result.items(),
            key=lambda x: x[1],
            reverse=True
        )

        result = dict(sorted_items)

        predicted_labels = [
            label for label, score in sorted_items
            if score >= THRESHOLD
        ]

        max_score = sorted_items[0][1]

    return render_template(
        "index.html",
        result=result,
        predicted_labels=predicted_labels,
        max_score=max_score,
        text=text
    )