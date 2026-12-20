
import { useState } from "react";
import "./App.css";

function App() {
  const [numImages, setNumImages] = useState(16);
  const [generatedImage, setGeneratedImage] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const generateDigits = async () => {
    setLoading(true);
    setError("");

    try {
      const response = await fetch("http://127.0.0.1:5000/generate", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          num_images: numImages,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || "Failed to generate digits.");
      }

      setGeneratedImage(`data:image/png;base64,${data.image}`);
    } catch (err) {
      setError(
        err.message === "Failed to fetch"
          ? "Cannot connect to the backend. Make sure Flask is running."
          : err.message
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
              Model ready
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
                  <p>Click Generate Digits to create your first images.</p>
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
          Built with React, Flask and PyTorch
        </footer>
      </main>
    </div>
  );
}

export default App;
