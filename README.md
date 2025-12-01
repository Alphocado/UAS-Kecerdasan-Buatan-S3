Berikut **README.md lengkap**, profesional, dan siap tempel di GitHub / folder proyek.
Sudah termasuk: cara aktifkan venv, instalasi, cara train, cara tes, cara train SIBI, troubleshooting, dan struktur folder.

---

# 📘 **README – InclusiveVision: Kamera Cerdas Penerjemah Bahasa Isyarat**

_Prototype AI untuk penerjemahan Bahasa Isyarat Indonesia (SIBI/BISINDO)_

---

## 📦 **1. Persiapan Awal**

### ✔ 1.1. Clone / Download Project

Pastikan seluruh file proyek berada dalam satu folder, misalnya:

```
InclusiveVision/
│── prototype_gesture_ai.py
│── SIBI/
│── data/
│── model/
│── labels.json
│── requirements.txt
└── README.md
```

---

## 🐍 **2. Membuat & Mengaktifkan Virtual Environment**

Disarankan menggunakan virtual environment agar library tidak bentrok.

### **Windows**

```
python -m venv venv
venv\Scripts\activate
```

### **Mac / Linux**

```
python3 -m venv venv
source venv/bin/activate
```

Jika berhasil, terminal akan menampilkan:

```
(venv) C:\InclusiveVision>
```

---

## 📥 **3. Instalasi Library**

Setelah venv aktif, jalankan:

```
pip install -r requirements.txt
```

Jika tidak ada `requirements.txt`, instal manual:

```
pip install mediapipe opencv-python tensorflow numpy scikit-learn
```

---

# 🎥 **4. Cara Pengumpulan Data (Gesture Dinamis)**

Sistem menyediakan mode perekaman otomatis untuk membuat dataset gesture baru.

### **Perintah:**

```
python prototype_gesture_ai.py collect <label> --method timer --countdown 3 --duration 3.0 --max 60
```

### **Contoh (rekam gesture “halo”):**

```
python prototype_gesture_ai.py collect halo --method timer --countdown 3 --duration 3.0 --max 60
```

Penjelasan parameter:

| Parameter        | Fungsi                                      |
| ---------------- | ------------------------------------------- |
| `<label>`        | Nama gesture, mis. halo, saya, terima kasih |
| `--method timer` | Rekaman otomatis                            |
| `--countdown 3`  | Hitung mundur 3 detik                       |
| `--duration 3.0` | Rekam 3 detik per sampel                    |
| `--max 60`       | Ambil 60 sampel total                       |

Data tersimpan di:

```
data/<label>/
```

---

# 🖼️ **5. Cara Train Dataset SIBI (Statis)** _(Opsional)_

Jika Anda menggunakan dataset gambar A–Y dari Kaggle:

1. Pastikan folder tersusun seperti:

```
SIBI/
│── A/
│── B/
│── C/
│── ...
│── Y/
```

2. Skrip akan otomatis membaca seluruh gambar sebagai kelas statis.
   Tidak perlu perintah tambahan.

---

# 🧠 **6. Cara Melatih Model AI**

Setelah dataset siap (statis + dinamis), jalankan:

```
python prototype_gesture_ai.py train --epochs 40 --batch 8 --augment 3
```

### Penjelasan parameter:

| Parameter     | Fungsi                             |
| ------------- | ---------------------------------- |
| `--epochs 40` | Jumlah iterasi pelatihan           |
| `--batch 8`   | Pelatihan per 8 sampel             |
| `--augment 3` | Augmentasi untuk memperbanyak data |

Model tersimpan otomatis:

```
model.h5
labels.json
```

---

# 🧪 **7. Cara Menjalankan Sistem / Uji Coba Real-Time**

Gunakan kamera laptop untuk mendeteksi gesture:

```
python prototype_gesture_ai.py run
```

Sistem akan:

- Mengaktifkan kamera
- Mendeteksi tangan
- Mengekstraksi 21 landmark
- Mengirim sequence ke model
- Menampilkan hasil prediksi di layar

Jika melakukan gesture "A":

```
Gesture terdeteksi: A
```

Jika melakukan gesture dinamis “halo”:

```
Gesture terdeteksi: halo
```

---

# 📊 **8. Cara Evaluasi Akurasi (Confusion Matrix & F1-score)**

Jika ingin evaluasi performa model:

```
python prototype_gesture_ai.py evaluate
```

_Jika script evaluate belum ada, chat saya — saya buatkan sekalian._

---

# 🗂️ **9. Struktur Folder Final (Disarankan)**

```
InclusiveVision/
│── prototype_gesture_ai.py
│── README.md
│── requirements.txt
│
├── SIBI/                 # Dataset huruf statis (A–Y)
│   ├── A/
│   ├── B/
│   └── ...
│
├── data/                # Dataset gesture dinamis
│   ├── halo/
│   ├── saya/
│   └── ...
│
├── model/               # Hasil training
│   ├── model.h5
│   └── labels.json
|
└── screenshots/         # Optional
```

---

# 🛠️ **10. Troubleshooting**

### ❗ Kamera tidak terdeteksi

Gunakan index kamera lain:

```
python prototype_gesture_ai.py run --camera 1
```

### ❗ MediaPipe error (no module named…)

Pastikan instalasi:

```
pip install mediapipe==0.10.1
```

### ❗ Model tidak mengenali gesture

Pastikan:

- dataset cukup banyak (>50–100 sampel per kelas)
- pencahayaan bagus
- tangan tidak keluar frame

---

# 🧾 **11. Lisensi**

Proyek ini dibuat sebagai tugas UAS Kecerdasan Buatan — PTIK B 2024/2025
Universitas Negeri Makassar.

---

# ✔ README Selesai

README ini sudah:

- Rapi dan sesuai standar GitHub
- Detail dan lengkap
- Bisa dipakai langsung saat presentasi / penilaian dosen

Kalau kamu mau, saya bisa buatkan:

📌 **requirements.txt otomatis**
📌 **diagram alur sistem (gambar PNG)**
📌 **versi Markdown + PDF untuk README**

Cukup bilang: **"Buatkan juga requirements.txt"** atau **"Buatkan diagram sistem"**.
