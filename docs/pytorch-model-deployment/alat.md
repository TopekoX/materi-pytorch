# Alat Deployment

## Learning objectives

- Mengenal nama-nama alat deployment yang umum.
- Mengetahui kapan alat tersebut dipakai.

## Daftar alat

| Tujuan | Alat | Keterangan singkat |
|---|---|---|
| On device / mobile | **ML Kit** (Google) | Menjalankan model di perangkat |
| Perangkat Apple | **Core ML** dan paket **coremltools** | Mengubah model PyTorch atau TensorFlow ke format yang bisa dipakai di perangkat Apple |
| Cloud | **Vertex AI** (Google Cloud), **SageMaker** (AWS), **Azure Machine Learning** | Layanan machine learning di cloud |
| Demo | **Hugging Face Spaces** dan **Gradio** | Yang akan kita pakai |
| API umum | **FastAPI** | Membuat API; tidak khusus untuk machine learning |
| API khusus model | **TorchServe** | Dibuat khusus untuk menyajikan model PyTorch |
| Berjalan di mana saja | **ONNX** | Standar terbuka agar model bisa dipakai lintas sistem, termasuk di browser |

!!! info "Istilah: TorchScript dan eager mode"
    **Eager mode** adalah model PyTorch yang biasa kita buat: data dimasukkan, langsung dihitung.
    **TorchScript** adalah bentuk model yang bisa disimpan lalu dijalankan di lingkungan tanpa Python.

Tidak perlu menghafal semuanya. Setiap alat bisa dipelajari berminggu-minggu. Cukup tahu bahwa alat itu ada, karena pilihan kita bergantung pada kasusnya,
dan di pekerjaan yang berbeda alat yang diminta juga bisa berbeda.

!!! note "Alat terus berubah"
    Dunia MLOps berkembang cepat. Periksa dokumentasi resmi tiap alat untuk keadaan terbarunya.

## Ringkasan

- Ada banyak alat: on device, cloud, API, dan demo.
- Daripada hanya membahas semuanya, di bab ini kita mencoba satu jalur sampai selesai: **Gradio** di **Hugging Face Spaces**.
