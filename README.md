# ✍️ Handwriting Digit Recognition Console

An interactive web application that classifies hand-drawn digits (0-9) using a custom **Convolutional Neural Network (CNN)** trained on the MNIST database. Built with a Python **Flask** backend and a high-fidelity **TensorFlow** model, it features pixel centering, image scaling preprocessing, and instant real-time predictions.

---

## 🚀 Key Features

- **Live Drawing Canvas** — Draw digits with custom brush sizes, undo/redo state stacks, and responsive desktop/mobile touch gestures.
- **Real-time Inference** — Toggle instant prediction while drawing or manually run inference on stroke release.
- **Advanced Digit Preprocessing** — Normalizes transparent canvas strokes, locates the bounding box of the drawn digit, centers it, and rescales it to a 28x28 grayscale grid (exactly mirroring the MNIST format) for high-accuracy predictions.
- **Visual CNN Feedback** — Preview the exact 28x28 pixel visual input sent to the neural network alongside the output classification.
- **Background Trainer** — Automatically fits the CNN model on Flask startup if no saved weights exist, tracking metrics across epochs without blocking server startup.

---

## 🛠️ Technology Stack

- **Backend**: Python 3.12, Flask
- **Machine Learning**: TensorFlow 2.x, NumPy
- **Image Processing**: Pillow (PIL)
- **Frontend**: HTML5 Canvas, Vanilla CSS, Vanilla JavaScript

---

## 🤖 CNN Model Architecture

The model is a high-accuracy Convolutional Neural Network trained for 5 epochs on the 60,000-image MNIST digit dataset, achieving a validation accuracy of **~99%**:

1. **Input Layer**: `28x28x1` (Grayscale image)
2. **Conv2D Layer 1**: 32 filters, 3x3 kernel, ReLU activation (extracts base edge features)
3. **MaxPooling2D 1**: 2x2 pool size (downsamples feature maps)
4. **Conv2D Layer 2**: 64 filters, 3x3 kernel, ReLU activation (extracts complex shape features)
5. **MaxPooling2D 2**: 2x2 pool size (further downsampling)
6. **Flatten Layer**: Converts 2D feature maps to a 1D vector
7. **Dense Layer 1**: 128 units, ReLU activation (fully connected reasoning)
8. **Dropout**: 25% rate (prevents overfitting)
9. **Output Layer (Dense)**: 10 units, Softmax activation (returns probabilities for digits 0-9)

---

## 📦 Installation & Setup

### 1. Initialize Virtual Environment
Navigate to the directory and set up a Python 3.12 environment:
```bash
python3.12 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Server
```bash
python app.py
```
*Note: The server will check for `mnist_model.keras`. If it does not exist, it will download the MNIST dataset and train the CNN in a background thread. This initial training takes ~15–30 seconds.*

### 4. Access the Web App
Open your browser and navigate to:
```
http://localhost:8080
```

---

## 📂 Project Structure

```
├── app.py                  # Flask server, digit preprocessing, & CNN model manager
├── requirements.txt        # Pinned python package dependencies
├── mnist_model.keras       # Compiled & saved TensorFlow CNN model weights
├── templates/
│   └── index.html          # Sleek frontend layout & canvas draws
└── static/
    ├── css/
    │   └── style.css       # Neon glassmorphism dark dashboard UI styles
    └── js/
        └── main.js         # Canvas draw interactions & asynchronous API controller
```
# DigitPredictionUsingPython
# DigitPredictionUsingPython
# DigitPredictionUsingPython
