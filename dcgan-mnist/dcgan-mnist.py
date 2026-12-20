
import os
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as datasets
import torchvision.transforms as transforms

from torchvision.utils import save_image
from torch.utils.data import DataLoader, Subset

import model


# ---------------- CONFIGURATION ----------------

EPOCHS = 40
BATCH_SIZE = 64
LATENT_DIM = 100
NUM_TRAIN_IMAGES = 40000

LEARNING_RATE_G = 0.0002
LEARNING_RATE_D = 0.0001

DEVICE = torch.device("cpu")

# Reproducibility
torch.manual_seed(42)

# Output folders
os.makedirs("results", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

print("Using device:", DEVICE)


# ---------------- DATASET ----------------

transform = transforms.Compose([
    transforms.Resize(32),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

train_dataset = Subset(
    train_dataset,
    range(NUM_TRAIN_IMAGES)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True,
    num_workers=0
)


# ---------------- MODELS ----------------

G = model.DCGANModelGenerator(LATENT_DIM).to(DEVICE)
D = model.DCGANModelDiscriminator().to(DEVICE)

optimizer_G = optim.Adam(
    G.parameters(),
    lr=LEARNING_RATE_G,
    betas=(0.5, 0.999)
)

optimizer_D = optim.Adam(
    D.parameters(),
    lr=LEARNING_RATE_D,
    betas=(0.5, 0.999)
)

criterion = nn.BCEWithLogitsLoss()

fixed_noise = torch.randn(
    16, LATENT_DIM, device=DEVICE
)

loss_history = []


# ---------------- TRAINING ----------------

print("\nStarting DCGAN training...\n")

for epoch in range(1, EPOCHS + 1):

    G.train()
    D.train()

    total_g_loss = 0.0
    total_d_loss = 0.0

    for real_images, _ in train_loader:

        real_images = real_images.to(DEVICE)
        current_batch = real_images.size(0)

        real_labels = torch.full(
            (current_batch,),
            0.9,
            device=DEVICE
        )

        fake_labels = torch.zeros(
            current_batch,
            device=DEVICE
        )

        # ===== Train Discriminator =====

        optimizer_D.zero_grad(set_to_none=True)

        noise = torch.randn(
            current_batch,
            LATENT_DIM,
            device=DEVICE
        )

        fake_images = G(noise)

        real_output = D(real_images)
        fake_output = D(fake_images.detach())

        d_real_loss = criterion(
            real_output,
            real_labels
        )

        d_fake_loss = criterion(
            fake_output,
            fake_labels
        )

        d_loss = d_real_loss + d_fake_loss

        d_loss.backward()
        optimizer_D.step()

        # ===== Train Generator =====

        optimizer_G.zero_grad(set_to_none=True)

        for parameter in D.parameters():
            parameter.requires_grad_(False)

        noise = torch.randn(
            current_batch,
            LATENT_DIM,
            device=DEVICE
        )

        generated_images = G(noise)
        output = D(generated_images)

        g_loss = criterion(
            output,
            torch.ones_like(output)
        )

        g_loss.backward()
        optimizer_G.step()

        for parameter in D.parameters():
            parameter.requires_grad_(True)

        total_g_loss += g_loss.item()
        total_d_loss += d_loss.item()

    # Average losses
    avg_g_loss = total_g_loss / len(train_loader)
    avg_d_loss = total_d_loss / len(train_loader)

    loss_history.append([
        epoch,
        avg_g_loss,
        avg_d_loss
    ])

    print(
        f"Epoch [{epoch}/{EPOCHS}] "
        f"Generator Loss: {avg_g_loss:.4f} "
        f"Discriminator Loss: {avg_d_loss:.4f}"
    )

    # ===== Save Generated Images =====

    G.eval()

    with torch.no_grad():

        generated = G(fixed_noise)
        generated = (generated + 1) / 2

        save_image(
            generated,
            f"results/epoch_{epoch}.png",
            nrow=4
        )

    # ===== Save Checkpoints =====

    torch.save(
        G.state_dict(),
        "checkpoints/generator.pth"
    )

    torch.save(
        D.state_dict(),
        "checkpoints/discriminator.pth"
    )


# ---------------- SAVE LOSS HISTORY ----------------

with open("loss_history.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Epoch",
        "Generator Loss",
        "Discriminator Loss"
    ])

    writer.writerows(loss_history)


# ---------------- COMPLETION ----------------

print("\nTraining completed successfully!")
print("Generated images: results/")
print("Model checkpoints: checkpoints/")
print("Loss history: loss_history.csv")
