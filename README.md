---
title: Trace The Truth
emoji: ✍️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 8000
---

# ✍️ Trace The Truth — AI-Powered Offline Signature Verification

**Trace The Truth** is a deep learning web application that verifies the authenticity of handwritten signatures. Using an ensemble of two **Siamese Neural Networks** (ResNet-34 and EfficientNet-B0), it compares a questioned signature against a baseline of 5 or more genuine reference signatures and delivers an instant **Genuine** or **Forged** verdict with a detailed similarity breakdown.

🔗 **Live Demo:** [Hugging Face Spaces](https://huggingface.co/spaces/manishvem/trace-the-truth)

---

## ✨ Key Features

- **Dual-Backbone Ensemble:** Combines **ResNet-34** and **EfficientNet-B0** Siamese architectures to generate L2-normalized 128-dimensional embeddings for robust feature extraction.
- **Multi-Reference Verification:** Evaluates the test signature against 5+ known genuine samples to account for natural human writing variation.
- **Detailed Similarity Breakdown:** Returns the overall average similarity, highest single-match score, and individual pairwise scores for every reference signature.
- **Broad Image Format Support:** Handles standard image formats (PNG, JPG, WebP) as well as Apple **HEIC/HEIF** images out of the box via `pillow-heif`.
- **Clean, Responsive UI:** Drag-and-drop upload zones with live image previews, animated confidence bars, and expandable per-signature scoring built with Tailwind CSS.
- **Container-Ready:** Includes a lightweight `Dockerfile` for one-command deployment on Hugging Face Spaces, Render, or any cloud provider.

---

## 🧠 How It Works

1. **Preprocessing:** Uploaded images are converted to RGB, resized to `224×224`, converted to 3-channel grayscale, and normalized using ImageNet statistics.
2. **Embedding Extraction:** Both `SiameseNetworkResNet` (`adv_siamese_resnet.pth`) and `SiameseNetworkEfficientNet` (`adv_siamese_efficientnet.pth`) project each signature into a 128-D L2-normalized embedding space.
3. **Distance & Scoring:** Pairwise Euclidean distance $d$ between the test embedding and each genuine embedding is converted into a similarity percentage:
   $$\text{Similarity (\%)} = \max\left(0,\; 1 - \frac{d}{2}\right) \times 100$$
4. **Ensemble Verdict:** Scores from both models are averaged. A signature is classified as **Genuine** if:
   - **Average Similarity** $\ge 90\%$, **or**
   - **Highest Single Match** $\ge 95\%$
   
   Otherwise, it is flagged as **Forged**.

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Deep Learning** | PyTorch, Torchvision (ResNet-34, EfficientNet-B0), NumPy |
| **Backend** | FastAPI, Uvicorn, Python-Multipart |
| **Image Processing** | Pillow, `pillow-heif` |
| **Frontend** | HTML5, Tailwind CSS, Vanilla JavaScript |
| **Deployment** | Docker (`python:3.11-slim`), Git LFS, Hugging Face Spaces |

---

## 📁 Project Structure

```text
trace-the-truth/
├── models/
│   ├── adv_siamese_resnet.pth        # Trained ResNet-34 Siamese weights (Git LFS)
│   └── adv_siamese_efficientnet.pth  # Trained EfficientNet-B0 Siamese weights (Git LFS)
├── Dockerfile                        # Container configuration (port 8000)
├── index.html                        # Frontend UI
├── main.py                           # FastAPI app & inference pipeline
├── requirements.txt                  # Python dependencies
├── .gitattributes                    # Git LFS tracking rules
└── README.md