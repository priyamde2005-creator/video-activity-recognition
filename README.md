Live demo: https://huggingface.co/spaces/PriyamDe/video-activity-recognition
---
title: Video Activity Recognition
emoji: 🎬
sdk: gradio
app_file: app.py
---

# Video Activity Recognition System (CNN + LSTM)

Multi-class video classifier: a ResNet18 CNN extracts frame-level features, an LSTM models
them over time. Implemented in Python, PyTorch and OpenCV.

## 1. Train (free Colab GPU)
1. Upload this folder to Colab, download UCF101 (https://www.crcv.ucf.edu/data/UCF101.php) and unzip to `UCF-101/`.
2. `pip install -r requirements.txt`
3. `python train.py --data UCF-101 --num_classes 10 --epochs 10`
4. Download the generated `checkpoint.pt` into this folder.

## 2. Run locally
`python app.py`

## 3. Deploy free on Hugging Face Spaces
1. Create a Space at huggingface.co/new-space, SDK = Gradio.
2. Upload `app.py, model.py, data.py, requirements.txt, README.md, checkpoint.pt`
   (checkpoint is small for 10 classes; if >10MB use `git lfs` or the web uploader).
3. The Space builds automatically and gives you a public URL to put on your resume/GitHub.
