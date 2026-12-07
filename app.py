import torch
import gradio as gr
from data import read_frames
from model import CNNLSTM

ck = torch.load("checkpoint.pt", map_location="cpu")
classes, frames = ck["classes"], ck["frames"]
model = CNNLSTM(len(classes), pretrained=False)
model.load_state_dict(ck["state"])
model.eval()


def predict(video):
    if video is None:
        return {}
    x = read_frames(video, frames).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x)[0], dim=0)
    top = torch.topk(probs, min(5, len(classes)))
    return {classes[i]: float(p) for p, i in zip(top.values, top.indices)}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Video(label="Upload a short video"),
    outputs=gr.Label(num_top_classes=5),
    title="Video Activity Recognition (CNN + LSTM)",
    description="ResNet18 frame features + LSTM temporal modelling. Built with PyTorch and OpenCV.",
)

if __name__ == "__main__":
    demo.launch()
