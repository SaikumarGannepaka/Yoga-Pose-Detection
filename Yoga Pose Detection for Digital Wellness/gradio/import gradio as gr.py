import gradio as gr
import numpy as np
from PIL import Image
import pandas as pd

# ---------------- IMAGE PREDICTION ----------------
def predict_image(img):
    img = np.array(img)
    avg_pixel = img.mean()

    if avg_pixel > 127:
        return "Bright Image ☀️"
    else:
        return "Dark Image 🌙"


# ---------------- AUDIO PREDICTION ----------------
def predict_audio(audio):
    sample_rate, data = audio
    volume = np.abs(data).mean()

    if volume > 0.1:
        return "Loud Audio 🔊"
    else:
        return "Soft Audio 🔉"


# ---------------- CSV PREDICTION ----------------
def predict_csv(file):
    df = pd.read_csv(file.name)

    avg = df.mean().mean()

    if avg > 50:
        return "High Values Dataset 📈"
    else:
        return "Low Values Dataset 📉"


# ---------------- GRADIO UI ----------------
with gr.Blocks() as app:

    gr.Markdown("# 🚀 Prediction App")

    with gr.Tab("Image"):
        img_input = gr.Image(type="pil")
        img_output = gr.Textbox()
        gr.Button("Predict").click(predict_image, inputs=img_input, outputs=img_output)

    with gr.Tab("Audio"):
        audio_input = gr.Audio()
        audio_output = gr.Textbox()
        gr.Button("Predict").click(predict_audio, inputs=audio_input, outputs=audio_output)

    with gr.Tab("CSV"):
        csv_input = gr.File()
        csv_output = gr.Textbox()
        gr.Button("Predict").click(predict_csv, inputs=csv_input, outputs=csv_output)


app.launch()