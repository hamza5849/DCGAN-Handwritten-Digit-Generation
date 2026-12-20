# AI Handwritten Digit Generator using DCGAN

An AI-powered handwritten digit generator built using a Deep Convolutional Generative Adversarial Network (DCGAN). The model is trained on the MNIST dataset using PyTorch and generates new handwritten digit images from random noise.

The application uses ONNX Runtime Web to run the trained model directly in the browser, allowing users to generate handwritten digits without requiring a Python backend.

## Live Demo

**Website:** https://dcgan-handwritten-digit-generation.vercel.app/

**GitHub Repository:** https://github.com/hamza5849/DCGAN-Handwritten-Digit-Generation

## Project Overview

This project demonstrates how Generative Adversarial Networks can learn patterns from handwritten digit images and generate new samples.

The DCGAN architecture consists of two neural networks:

- **Generator:** Takes random noise as input and generates synthetic handwritten digit images.
- **Discriminator:** Learns to distinguish between real MNIST images and generated images.

During training, both networks compete against each other. The generator gradually improves its ability to create realistic handwritten digits.

After training, the generator is exported to ONNX format and integrated into a React application using ONNX Runtime Web.

## Features

- Generate new handwritten digit images using a trained DCGAN model.
- Generate 4, 8, 16, or 32 images at a time.
- Browser-based AI inference using ONNX Runtime Web.
- No Python backend required for the live application.
- Download generated images in PNG format.
- Responsive and user-friendly interface.
- Random noise input for generating different results.

## Technologies Used

### Machine Learning and Deep Learning
- Python
- PyTorch
- Torchvision
- Deep Convolutional Generative Adversarial Network (DCGAN)
- MNIST Dataset

### Model Deployment
- ONNX
- ONNX Runtime Web

### Frontend
- React.js
- JavaScript
- Vite
- HTML5
- CSS3

### Backend and Testing
- Flask
- Flask-CORS
- Python

### Hosting and Version Control
- Git
- GitHub
- Vercel

## Model Architecture

The project uses a DCGAN architecture with a latent dimension of 100.

### Generator

The generator receives a random noise vector of 100 dimensions and transforms it into a 32 × 32 grayscale image.

Architecture:

1. Transposed Convolution: 100 to 256 channels.
2. Batch Normalization and ReLU.
3. Transposed Convolution: 256 to 128 channels.
4. Batch Normalization and ReLU.
5. Transposed Convolution: 128 to 64 channels.
6. Batch Normalization and ReLU.
7. Transposed Convolution: 64 to 1 channel.
8. Tanh activation.

### Discriminator

The discriminator receives a 32 × 32 grayscale image and learns to identify whether it is real or generated.

It uses convolutional layers, Batch Normalization, and LeakyReLU activation.

## Dataset

The model is trained using the MNIST handwritten digit dataset.

Dataset information:

- Dataset: MNIST
- Image format: Grayscale
- Image size: 28 × 28 originally
- Model input image size: 32 × 32
- Number of classes: 10 (digits 0–9)
- Training epochs: 50

The original MNIST images are resized to 32 × 32 before being passed to the model.

## Project Structure

```text
DCGAN-Handwritten-Digit-Generation/
│
├── backend/
│   ├── app.py
│   └── test_api.py
│
├── checkpoints/
│   ├── generator.pth
│   └── discriminator.pth
│
├── dcgan-mnist/
│   ├── model.py
│   ├── dcgan-mnist.py
│   ├── export-onnx.py
│   ├── generated-images.py
│   └── README.md
│
├── frontend/
│   ├── public/
│   │   └── models/
│   │       └── generator.onnx
│   │
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── index.css
│   │
│   ├── package.json
│   └── index.html
│
├── generate.py
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/hamza5849/DCGAN-Handwritten-Digit-Generation.git
```

Navigate to the project directory:

```bash
cd DCGAN-Handwritten-Digit-Generation
```

### 2. Set Up the Frontend

Navigate to the frontend directory:

```bash
cd frontend
```

Install the required dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Open the local development URL provided by Vite, usually:

```text
http://localhost:5173
```

### 3. Generate Handwritten Digits

1. Open the application in your browser.
2. Select the desired number of images.
3. Click the Generate Digits button.
4. Wait for the model to generate the images.
5. Download the generated images using the Download PNG button.

The frontend loads the trained ONNX model and performs inference directly in the browser.

## How It Works

The application follows this workflow:

1. Random noise is generated with a latent dimension of 100.
2. The noise is passed to the trained DCGAN generator.
3. The generator produces 32 × 32 grayscale images.
4. ONNX Runtime Web executes the model inside the browser.
5. The generated image data is converted into PNG format.
6. Users can view and download the generated images.

## Model Export

The trained PyTorch generator is exported to ONNX format.

The exported model is located at:

```text
frontend/public/models/generator.onnx
```

This allows the trained generator to run in the browser without requiring a separate Python inference server.

## Deployment

The frontend is deployed on Vercel.

Deployment configuration:

- Framework: Vite
- Root Directory: frontend
- Build Command: npm run build
- Output Directory: dist

The trained ONNX model is included in the frontend's public directory and is loaded by the application at runtime.

## Important Notes

- The live application does not require a running Flask server.
- Model inference takes place on the visitor's device.
- Generation speed depends on the visitor's hardware and browser.
- Generated digits are synthetic samples, not copied images from the dataset.
- The model was trained for educational and demonstration purposes.

## Future Improvements

- Improve the quality and clarity of generated digits.
- Experiment with different GAN architectures.
- Increase training epochs and evaluate model performance.
- Explore GPU acceleration for faster model training.
- Improve browser-based inference performance.

## Author

**Hamza Asghar**

BS Computer Science Student | Web Developer | AI/ML Enthusiast

- GitHub: https://github.com/hamza5849
- LinkedIn: https://www.linkedin.com/in/hamza-a-asghar/
- Portfolio: https://sites.google.com/view/hamzaasghar

## License

This project is intended for educational and learning purposes. Please check the licenses of the original code and datasets before redistributing their components.
