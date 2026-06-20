# 🌿 Plant Disease Detection

AI-powered plant leaf disease detection using MobileNetV2, Grad-CAM, and Streamlit.

## Based on
Mohanty et al. 2016 — "Using Deep Learning for Image-Based Plant Disease Detection"
arXiv:1604.03169 · Frontiers in Plant Science

## Dataset
PlantVillage (augmented) — 87,867 images · 38 disease classes · 14 crops

## Our 4 Improvements
1. MobileNetV2 (3.4M params) replacing AlexNet (61M params)
2. Real-world augmentation — ColorJitter, GaussianBlur, RandomRotation
3. Grad-CAM heatmap — shows WHERE disease is on the leaf
4. Confidence threshold (70%) + treatment recommendation for all 38 classes

## Results
| Model | Val Accuracy | Parameters | Mobile Ready |
|-------|-------------|------------|--------------|
| AlexNet (paper) | ~87% | 61M | No |
| VGG11 | ~91% | 133M | No |
| MobileNetV2 (ours) | **94.38%** | **3.4M** | **Yes** |

## Tech Stack
Python · PyTorch · MobileNetV2 · pytorch-grad-cam · Streamlit · Kaggle GPU

## Run the app
pip install streamlit torch torchvision grad-cam pillow
streamlit run app/app.py

## Trained model
Download mobilenetv2_best.pth from: https://drive.google.com/file/d/1lhTDgsQuUQ-BzYjJ5g90od60Rb2J_Pq_/view?usp=drive_link