from flask import Flask, render_template, request
from transformers import pipeline
from PIL import Image

app = Flask(__name__)

detector = pipeline(
    "image-classification",
    model="umm-maybe/AI-image-detector"
)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files["image"]
    image = Image.open(file).convert("RGB")
    result = detector(image)
    label = result[0]["label"]
    score = result[0]["score"] * 100
    return render_template(
        "index.html",
        result=label,
        confidence=f"{score:.2f}%"
    )

if __name__ == "__main__":
    app.run(debug=False)