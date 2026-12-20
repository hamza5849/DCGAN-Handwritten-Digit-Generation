
import torch
import torch.nn as nn


# ---------------- GENERATOR ----------------

class DCGANModelGenerator(nn.Module):

    def __init__(self, latent_dim):

        super(DCGANModelGenerator, self).__init__()

        self.latent_dim = latent_dim

        self.network = nn.Sequential(

            # 1 x 1 -> 4 x 4
            nn.ConvTranspose2d(
                latent_dim, 256,
                kernel_size=4,
                stride=1,
                padding=0,
                bias=False
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            # 4 x 4 -> 8 x 8
            nn.ConvTranspose2d(
                256, 128,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            # 8 x 8 -> 16 x 16
            nn.ConvTranspose2d(
                128, 64,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            # 16 x 16 -> 32 x 32
            nn.ConvTranspose2d(
                64, 1,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),

            nn.Tanh()
        )

        self.apply(self.initialize_weights)

    def initialize_weights(self, module):

        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(module.weight.data, 0.0, 0.02)

        elif isinstance(module, nn.BatchNorm2d):
            nn.init.normal_(module.weight.data, 1.0, 0.02)
            nn.init.constant_(module.bias.data, 0)

    def forward(self, x):

        x = x.view(-1, self.latent_dim, 1, 1)

        return self.network(x)


# ---------------- DISCRIMINATOR ----------------

class DCGANModelDiscriminator(nn.Module):

    def __init__(self):

        super(DCGANModelDiscriminator, self).__init__()

        self.network = nn.Sequential(

            # 32 x 32 -> 16 x 16
            nn.Conv2d(
                1, 64,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.LeakyReLU(0.2, inplace=True),

            # 16 x 16 -> 8 x 8
            nn.Conv2d(
                64, 128,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # 8 x 8 -> 4 x 4
            nn.Conv2d(
                128, 256,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            # 4 x 4 -> 1 x 1
            nn.Conv2d(
                256, 1,
                kernel_size=4,
                stride=1,
                padding=0,
                bias=False
            )
        )

        self.apply(self.initialize_weights)

    def initialize_weights(self, module):

        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(module.weight.data, 0.0, 0.02)

        elif isinstance(module, nn.BatchNorm2d):
            nn.init.normal_(module.weight.data, 1.0, 0.02)
            nn.init.constant_(module.bias.data, 0)

    def forward(self, x):

        x = self.network(x)

        return x.view(-1)
