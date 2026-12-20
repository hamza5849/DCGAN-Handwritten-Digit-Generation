
import torch
import os
import sys

# Import the correct DCGAN architecture
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DCGANModelGenerator


def main():

    # Project paths
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    checkpoint_path = os.path.join(
        project_root, "checkpoints", "generator.pth"
    )

    output_dir = os.path.join(project_root, "frontend", "public", "models")
    output_path = os.path.join(output_dir, "generator.onnx")

    os.makedirs(output_dir, exist_ok=True)

    # Model configuration
    latent_dim = 100

    # Load trained generator
    print("Loading trained DCGAN generator...")

    model = DCGANModelGenerator(latent_dim)

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    # Example input
    dummy_input = torch.randn(1, latent_dim)

    # Export ONNX
    print("Exporting generator to ONNX...")

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["noise"],
        output_names=["generated_images"],
        dynamic_axes={
            "noise": {0: "batch_size"},
            "generated_images": {0: "batch_size"}
        },
        opset_version=17,
        dynamo=False
    )

    print("\nONNX export successful!")
    print("Saved at:", output_path)


if __name__ == "__main__":
    main()
