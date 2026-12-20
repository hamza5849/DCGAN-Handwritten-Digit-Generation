
import { useState } from "react";
import * as ort from "onnxruntime-web";
import "./App.css";

function App() {
  const [numImages, setNumImages] = useState(16);
  const [generatedImage, setGeneratedImage] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [session, setSession] = useState(null);

  const loadModel = async () => {
    if (session) return session;

    const newSession = await ort.InferenceSession.create(
      "/models/generator.onnx",
      {
        executionProviders: ["wasm"],
      }
    );

    setSession(newSession);
    return newSession;
  };

  const generateDigits = async () => {
    setLoading(true);
    setError("");

    try {
      const model = await loadModel();

      // Generate random noise for the DCGAN
      const noise = new Float32Array(numImages * 100);

      for (let i = 0; i < noise.length; i++) {
        // Standard normal distribution using Box-Muller
        const u1 = Math.random() || 0.000001;
        const u2 = Math.random();

        noise[i] =
          Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      }

      const inputTensor = new ort.Tensor("float32", noise, [
        numImages,
        100,
      ]);

      const results = await model.run({
        noise: inputTensor,
      });

      const output = results.generated_images.data;

      // Create a canvas containing all generated digits
      const columns = Math.min(4, numImages);
      const rows = Math.ceil(numImages / columns);
      const digitSize = 32;
      const gap = 8;

      const canvas = document.createElement("canvas");
      canvas.width = columns * digitSize + (columns + 1) * gap;
      canvas.height = rows * digitSize + (rows + 1) * gap;

      const context = canvas.getContext("2d");

      context.fillStyle = "#ffffff";
      context.fillRect(0, 0, canvas.width, canvas.height);

      for (let imageIndex = 0; imageIndex < numImages; imageIndex++) {
        const column = imageIndex % columns;
        const row = Math.floor(imageIndex / columns);

        const imageData = context.createImageData(digitSize, digitSize);

        for (let pixel = 0; pixel < digitSize * digitSize; pixel++) {
          const value = output[
            imageIndex * digitSize * digitSize + pixel
          ];

          // Convert model output (-1 to 1) into grayscale (0 to 255)
          const grayscale = Math.round(
            Math.max(0, Math.min(255, (value + 1) * 127.5))
          );

          const offset = pixel * 4;

          imageData.data[offset] = grayscale;
          imageData.data[offset + 1] = grayscale;
          imageData.data[offset + 2] = grayscale;
          imageData.data[offset + 3] = 255;
        }

        const imageCanvas = document.createElement("canvas");
        imageCanvas.width = digitSize;
        imageCanvas.height = digitSize;

        imageCanvas.getContext("2d").putImageData(imageData, 0, 0);

        context.imageSmoothingEnabled = false;

        context.drawImage(
          imageCanvas,
          gap + column * (digitSize + gap),
          gap + row * (digitSize + gap),
          digitSize,
          digitSize
        );
      }

      setGeneratedImage(canvas.toDataURL("image/png"));
    } catch (err) {
      console.error("Generation error:", err);
      setError(
        err.message || "Something went wrong while generating digits."
      );
    } finally {
      setLoading(false);
    }
  };

  const downloadImage = () => {
    if (!generatedImage) return;

    const link = document.createElement("a");
    link.href = generatedImage;
    link.download = "generated-handwritten-digits.png";
    link.click();
  };

  return (
    <div className="app">
      <header className="navbar">
        <div className="brand">
          <span className="brand-icon">✦</span>
          <span>DigitGen AI</span>
        </div>

        <span className="model-badge">DCGAN Model</span>
      </header>

      <main className="main-content">
        <section className="hero">
          <p className="eyebrow">GENERATIVE AI PROJECT</p>

          <h1>
            AI Handwritten
            <span> Digit Generator</span>
          </h1>

          <p className="hero-description">
            Discover how artificial intelligence creates handwritten
            digits from random noise using a Deep Convolutional
            Generative Adversarial Network.
          </p>
        </section>

        <section className="generator-card">
          <div className="section-heading">
            <div>
              <h2>Generate new digits</h2>
              <p>Choose how many images you want to create.</p>
            </div>

            <span className="status-indicator">
              <span className="status-dot"></span>
              Browser-based AI
            </span>
          </div>

          <div className="options">
            {[4, 8, 16, 32].map((number) => (
              <button
                key={number}
                className={`option-button ${
                  numImages === number ? "active" : ""
                }`}
                onClick={() => setNumImages(number)}
                disabled={loading}
              >
                {number} Images
              </button>
            ))}
          </div>

          <button
            className="generate-button"
            onClick={generateDigits}
            disabled={loading}
          >
            {loading ? "Generating..." : "✦ Generate Digits"}
          </button>

          {error && <p className="error-message">{error}</p>}

          <div className="result-section">
            <div className="result-heading">
              <h3>Generated Results</h3>

              {generatedImage && (
                <button
                  className="download-button"
                  onClick={downloadImage}
                >
                  ↓ Download PNG
                </button>
              )}
            </div>

            <div className="image-container">
              {loading ? (
                <div className="placeholder">
                  <div className="loader"></div>
                  <p>Your AI is creating new digits...</p>
                </div>
              ) : generatedImage ? (
                <img
                  src={generatedImage}
                  alt="AI generated handwritten digits"
                  className="generated-image"
                />
              ) : (
                <div className="placeholder">
                  <div className="placeholder-icon">✧</div>
                  <h3>Your results will appear here</h3>
                  <p>
                    Click Generate Digits to create your first images.
                  </p>
                </div>
              )}
            </div>
          </div>
        </section>

        <section className="info-section">
          <div className="info-card">
            <span className="info-icon">🧠</span>
            <h3>Deep Learning</h3>
            <p>Powered by a Deep Convolutional GAN architecture.</p>
          </div>

          <div className="info-card">
            <span className="info-icon">🔢</span>
            <h3>MNIST Dataset</h3>
            <p>Trained on handwritten digit images from MNIST.</p>
          </div>

          <div className="info-card">
            <span className="info-icon">⚡</span>
            <h3>Random Generation</h3>
            <p>Creates new digit samples from random noise.</p>
          </div>
        </section>

        <footer className="footer">
          Built with React, PyTorch and ONNX Runtime Web
        </footer>
      </main>
    </div>
  );
}

export default App;
