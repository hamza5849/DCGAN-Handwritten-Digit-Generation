
import os
import sys
import torch
from torchvision.utils import save_image

# Import the model from dcgan-mnist folder
sys.path.append(os.path.join(os.path.dirname(__file__), "dcgan-mnist"))
import model

LATENT_DIM = 100
NUM_IMAGES = 16

DEVICE = torch.device("cpu")

# Create output folder
os.makedirs("generated", exist_ok=True)

# Load trained generator
generator = model.DCGANModelGenerator(LATENT_DIM).to(DEVICE)

generator.load_state_dict(
    torch.load(
        "checkpoints/generator.pth",
        map_location=DEVICE
    )
)

generator.eval()

# Generate new random noise
noise = torch.randn(NUM_IMAGES, LATENT_DIM, device=DEVICE)

# Generate handwritten digits
with torch.no_grad():
    generated_images = generator(noise)

# Save generated images
save_image(
    generated_images,
    "generated/random_digits.png",
    nrow=4,
    normalize=True,
    value_range=(-1, 1)
)

print("Successfully generated new handwritten digits!")
print("Image saved at: generated/random_digits.png")
