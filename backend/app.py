
import os
import sys
import io
import base64
import torch

from flask import Flask, jsonify, request
from flask_cors import CORS
from torchvision.utils import make_grid, save_image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "dcgan-mnist")
CHECKPOINT_PATH = os.path.join(
    BASE_DIR, "checkpoints", "generator.pth"
)

sys.path.insert(0, MODEL_DIR)
import model

app = Flask(__name__)
CORS(app)

LATENT_DIM = 100
DEVICE = torch.device("cpu")

generator = model.DCGANModelGenerator(LATENT_DIM).to(DEVICE)

generator.load_state_dict(
    torch.load(CHECKPOINT_PATH, map_location=DEVICE)
)

generator.eval()

print("DCGAN Generator loaded successfully!")


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "AI Handwritten Digit Generator API is running!"
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model": "DCGAN",
        "device": str(DEVICE)
    })


@app.route("/generate", methods=["POST"])
def generate_digits():

    data = request.get_json(silent=True) or {}

    try:
        num_images = int(data.get("num_images", 16))
    except (ValueError, TypeError):
        return jsonify({"error": "num_images must be an integer"}), 400

    if num_images not in [4, 8, 16, 32]:
        return jsonify({
            "error": "Choose 4, 8, 16, or 32 images"
        }), 400

    noise = torch.randn(num_images, LATENT_DIM, device=DEVICE)

    with torch.no_grad():
        generated_images = generator(noise)

    # Create a grid of generated digits
    grid = make_grid(
        generated_images,
        nrow=4,
        normalize=True,
        value_range=(-1, 1)
    )

    # Convert grid to PNG in memory
    image_buffer = io.BytesIO()
    save_image(grid, image_buffer, format="PNG")
    image_buffer.seek(0)

    image_base64 = base64.b64encode(
        image_buffer.getvalue()
    ).decode("utf-8")

    return jsonify({
        "success": True,
        "num_images": num_images,
        "image": image_base64
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
