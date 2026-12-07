import torch
import gradio as gr
from data import read_frames
from model import CNNLSTM

# On Hugging Face ZeroGPU Spaces, a function must be wrapped with spaces.GPU.
# Locally (no `spaces` package) this falls back to a no-op.
try:
    import spaces
    gpu = spaces.GPU
except ImportError:
    def gpu(fn):
        return fn

ck = torch.load("checkpoint.pt", map_location="cpu")
classes, frames = ck["classes"], ck["frames"]
model = CNNLSTM(len(classes), pretrained=False)
model.load_state_dict(ck["state"])
model.eval()


@gpu
def predict(video):
    if video is None:
        return {}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = model.to(dev)
    x = read_frames(video, frames).unsqueeze(0).to(dev)
    with torch.no_grad():
        probs = torch.softmax(m(x)[0], dim=0).cpu()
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
