
import gradio as gr
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import json

model = load_model('fashion_cnn_model.h5')

with open('class_labels.json', 'r') as f:
    class_labels = json.load(f)

IMG_SIZE = (80, 60)

def predict_category(img):
    img = img.resize((IMG_SIZE[1], IMG_SIZE[0]))
    img_array = np.array(img) / 255.0
    if img_array.shape[-1] == 4:
        img_array = img_array[..., :3]
    img_array = np.expand_dims(img_array, axis=0)
    preds = model.predict(img_array)[0]
    return {class_labels[i]: float(preds[i]) for i in range(len(class_labels))}

demo = gr.Interface(
    fn=predict_category,
    inputs=gr.Image(type="pil", label="Upload gambar produk fashion"),
    outputs=gr.Label(num_top_classes=6, label="Hasil Klasifikasi"),
    title="Fashion Product Category Classifier",
    description="""Upload gambar produk fashion untuk memprediksi kategorinya (Accessories, Apparel, Footwear, Free Items, Personal Care, Sporting Goods).

⚠️ **Catatan**: Model ini dilatih pada foto produk bergaya studio e-commerce (background putih polos, sudut pengambilan standar, produk terpusat di frame). Akurasi terbaik dicapai dengan jenis gambar serupa. Foto dengan background ramai, sudut tidak standar, atau pencahayaan tidak rata berpotensi menghasilkan prediksi kurang akurat."""
)

demo.launch()
