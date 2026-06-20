# Fashion Product Category Classifier

CNN sederhana yang mengklasifikasikan gambar produk fashion ke dalam kategori utama (`masterCategory`): Accessories, Apparel, Footwear, Free Items, Personal Care, dan Sporting Goods.

**🚀 Coba demo live:** [Hugging Face Space](https://huggingface.co/spaces/Fikri0514/Klasifikasi-Citra-Produk-Fashion)

## Tentang Project

Project ini melatih CNN dari nol (tanpa transfer learning) menggunakan dataset Fashion Product Images (Small), kemudian model di-deploy sebagai web app interaktif menggunakan Gradio dan di-hosting di Hugging Face Spaces.

## Struktur File

```
├── Untitled15.ipynb     # Notebook lengkap: download data, training, evaluasi
├── app.py                # Aplikasi Gradio untuk inference
├── requirements.txt       # Dependencies untuk menjalankan app.py
├── class_labels.json      # Urutan label kategori (harus sesuai urutan training)
└── README.md
```

> **Catatan:** file model (`fashion_cnn_model.h5`) tidak disertakan di repo ini karena ukurannya besar. Model bisa dihasilkan ulang dengan menjalankan notebook secara penuh, atau diunduh dari [Hugging Face Space](https://huggingface.co/spaces/Fikri0514/Klasifikasi-Citra-Produk-Fashion/tree/main).

## Model

- Arsitektur: CNN custom (3 blok Conv2D-BatchNorm-MaxPooling + Dense layer)
- Framework: TensorFlow/Keras
- Ukuran input: 80x60 piksel, RGB
- Dilatih dari nol pada dataset Fashion Product Images (Small)
- Kelas yang didukung: Accessories, Apparel, Footwear, Free Items, Personal Care, Sporting Goods (kelas **"Home"** tidak termasuk karena jumlah sampel terlalu sedikit di data training)

## Batasan Model

Model dilatih secara eksklusif pada foto produk bergaya studio e-commerce (background putih, pencahayaan merata, sudut pengambilan standar). Performa terbaik (akurasi ~98% pada test set) berlaku untuk gambar dengan gaya serupa.

Foto dari kondisi natural (background ramai, sudut acak, pencahayaan tidak rata) berpotensi menghasilkan prediksi kurang akurat, karena model belum pernah melihat variasi kondisi tersebut selama training.

## Cara Menjalankan Notebook

1. Buka `Klasifikasi Citra Produk Fashion Menggunakan (CNN).ipynb` di Google Colab
2. Siapkan `kaggle.json` (API token dari akun Kaggle)
3. Jalankan cell secara berurutan dari atas ke bawah

## Cara Menjalankan App Secara Lokal

```bash
pip install -r requirements.txt
python app.py
```

App akan berjalan di `http://localhost:7860`. Pastikan file `fashion_cnn_model.h5` ada di folder yang sama dengan `app.py`.

## Dataset

Dataset: [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) oleh Param Aggarwal, dirilis dengan lisensi MIT.

## Lisensi

MIT License — lihat file [LICENSE](LICENSE) untuk detail lengkap.
