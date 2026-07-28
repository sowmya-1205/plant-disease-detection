# 🌿 Plant Disease Detection

An AI-powered web application for **plant leaf disease detection** using **MobileNetV2**, **PyTorch**, **Grad-CAM**, and **Streamlit**.

The system predicts diseases from plant leaf images and generates visual explanations using Grad-CAM, helping users understand which regions of the leaf influenced the prediction.

---

# 📖 Research Background

This project is inspired by:

> **Using Deep Learning for Image-Based Plant Disease Detection**
>
> Mohanty et al., 2016
>
> Frontiers in Plant Science
>
> arXiv:1604.03169

The original work used AlexNet and GoogleNet architectures for disease classification.

Our project extends this work using a lightweight deep learning model suitable for deployment on resource-constrained devices.

---

# 🌱 Dataset

**Dataset:** PlantVillage (Augmented)

- 87,867 images
- 38 disease classes
- 14 crop species
- RGB leaf images

Example crops include:

- Apple
- Tomato
- Potato
- Corn
- Pepper
- Grape
- Peach
- Cherry
- Orange
- Strawberry

---

# 🚀 Key Improvements

Compared to the original paper, our implementation introduces:

### ✅ MobileNetV2

- Only **3.4 Million parameters**
- Faster inference
- Mobile-friendly deployment

### ✅ Advanced Data Augmentation

To improve real-world performance:

- ColorJitter
- Gaussian Blur
- Random Rotation
- Horizontal Flip
- Random Crop

### ✅ Grad-CAM Explainability

Generates heatmaps highlighting infected regions of the leaf, making predictions more interpretable.

### ✅ Confidence Threshold

Predictions below **70% confidence** are treated cautiously to reduce unreliable classifications.

### ✅ Treatment Recommendation

Provides disease-specific treatment suggestions for all 38 classes.

---

# 📊 Results

| Model | Validation Accuracy | Parameters | Mobile Ready |
|--------|--------------------|-----------|--------------|
| AlexNet (Paper) | ~87% | 61M | ❌ |
| VGG11 | ~91% | 133M | ❌ |
| **MobileNetV2 (Our Model)** | **94.38%** | **3.4M** | ✅ |

---

# 🛠️ Tech Stack

- Python
- PyTorch
- TorchVision
- MobileNetV2
- Grad-CAM
- Streamlit
- Pillow
- NumPy
- Kaggle GPU

---

# 📂 Project Structure

```
plant-disease-detection/
│
├── app/
│   ├── app.py
│   └── utils.py
│
├── model/
│   └── mobilenetv2_best.pth
│
├── dataset/
│
├── notebooks/
│
├── README.md
└── requirements.txt
```

---

# ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/sowmya-1205/plant-disease-detection.git
```

Move into the project directory

```bash
cd plant-disease-detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

Or install manually

```bash
pip install streamlit torch torchvision grad-cam pillow
```

---

# ▶️ Run the Application

```bash
streamlit run app/app.py
```

Then open

```
http://localhost:8501
```

---

# 🧠 Model

Download the trained MobileNetV2 model from:

https://drive.google.com/file/d/1lhTDgsQuUQ-BzYjJ5g90od60Rb2J_Pq_/view?usp=drive_link

Place the downloaded file inside the model directory before running the application.

---

# 📸 Grad-CAM Visualization

The application generates a Grad-CAM heatmap showing which regions of the leaf contributed most to the prediction.

This improves model transparency and user trust.

---

# 🌟 Features

- Upload plant leaf images
- Disease prediction
- Prediction confidence score
- Grad-CAM visualization
- Treatment recommendations
- Lightweight MobileNetV2 model
- Easy-to-use Streamlit interface

---

# 🔮 Future Enhancements

- Mobile application deployment
- Real-time camera disease detection
- Multi-leaf disease classification
- Offline prediction support
- Cloud deployment
- Multilingual support

---

# 👩‍💻 Contributors

- Sowmya
- Harika
- Rajesh

---

# 📄 License

This project is developed for academic and research purposes.