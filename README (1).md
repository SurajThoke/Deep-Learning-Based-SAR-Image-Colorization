# Deep Learning–Based SAR Image Colorization

This project focuses on **colorizing grayscale SAR (Synthetic Aperture Radar) images** using **Deep Learning and OpenCV’s DNN module**.  
It enhances the interpretability of SAR imagery by converting single-channel images into visually meaningful color representations.

---

## 🚀 Features

- Colorization of grayscale SAR images using a **pre-trained deep learning model**
- Implemented using **OpenCV DNN (Caffe model)**
- Supports both **script-based processing** and **GUI-based interaction**
- Uses **LAB color space transformation** for better color accuracy
- Lightweight and easy to run locally

---

## 🧠 Technology Stack

- Python  
- OpenCV (DNN module)  
- NumPy  
- Caffe Pre-trained Model  
- Tkinter (GUI)  
- Jupyter Notebook  

---

## 📂 Project Structure

├── image_colarization.py  
├── GUI.py  
├── Colorize_Black_and_White_Image.ipynb  
├── requirements.txt  
├── README.md  

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository
```bash
git clone https://github.com/SurajThoke/Deep-Learning-Based-SAR-Image-Colorization.git
cd Deep-Learning-Based-SAR-Image-Colorization
```

### 2️⃣ Create virtual environment (optional)
```bash
python -m venv venv
source venv/bin/activate
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

---

## 📥 Pre-trained Model (Required)

Due to GitHub file size limits, the pre-trained model is **not included**.

Download from:
https://github.com/richzhang/colorization

Required files:
- colorization_release_v2.caffemodel  
- colorization_deploy_v2.prototxt  
- pts_in_hull.npy  

Place them inside:
```
models/
```

---

## ▶️ How to Run

### Run script
```bash
python image_colarization.py
```

### Run GUI
```bash
python GUI.py
```

---

## 📌 Applications

- SAR image visualization  
- Remote sensing analysis  
- Academic & research projects  
- Image processing demonstrations  

---

## 👨‍💻 Author

**Suraj Thoke**  
B.Tech Computer Engineering  
GitHub: https://github.com/SurajThoke  

---

## 📜 License

This project is for educational and research purposes.
