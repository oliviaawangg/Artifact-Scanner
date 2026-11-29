# Artifact-Scanner
A PyTorch-based computer vision pipeline designed to detect synthetic image anomalies and AI-generated artifacts using Convolutional Neural Networks and Transfer Learning.

## Project Overview
As generative models become increasingly advanced, detecting synthetic image anomalies is a critical cybersecurity challenge. This project benchmarks a custom Convolutional Neural Network against a pre-trained ResNet18 architecture to identify pixel-level synthetic artifacts in human faces.

## Tech Stack
- **Language:** Python 3
- **Deep Learning Framework:** PyTorch, Torchvision
- **Data Processing:** PIL, NumPy
- **Visualization:** Matplotlib
- **Environment:** Google Colab (T4 GPU)

## Methodology
1. **Data Pipeline:** Utilized the CelebA dataset to source real human faces. Programmatically generated an "Anomaly" class by injecting spatial distortions and high-frequency noise to simulate generative artifacts.
2. **Baseline CNN:** Built a custom 3-layer Convolutional Neural Network (Conv2d-> ReLU-> MaxPool) with Dropout for binary classification (Real vs. Anomaly).
3. **Transfer Learning:** Implemented a ResNet18 architecture pre-trained on ImageNet.
4. **Fine-Tuning:** Initially froze base layers to train the classification head. Later, unfroze `layer4` to fine-tune deeper feature maps with a lower learning rate (1e-4) for better adaptation to synthetic anomalies.

## Results
The models were evaluated on a hold-out test set to measure generalizability:
- **Custom CNN:** 100.00% Accuracy (Test Set)
- **ResNet18 (Frozen Backbone):** 96.85% Accuracy (Validation Phase)
- **ResNet18 (Fine-Tuned Layer 4 + FC):** 96.00% Accuracy (Test Set)

*Analysis:* The custom CNN perfectly identified the high-frequency noise artifacts, while the ResNet18 required fine-tuning to adapt its ImageNet features to synthetic pixel-level anomalies.

## How to Run
1. Clone the repository.
2. Open `Artifact_Scanner.ipynb` in Google Colab.
3. Ensure Runtime is set to T4 GPU.
4. Run all cells. The dataset will download automatically.

## Future Improvements
- Train on a real Deepfake dataset (ex. FaceForensics++) rather than simulated anomalies.
- Implement Grad-CAM to visualize which pixels the CNN is using to make decisions.
- Deploy the model as a web app using Streamlit for real-time image uploads.

<img width="647" height="582" alt="image" src="https://github.com/user-attachments/assets/cc32490b-53c5-48bc-9975-e29a326dc9a9" />

