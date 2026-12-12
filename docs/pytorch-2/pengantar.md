# Apa itu PyTorch 2.0

## Learning objectives

- Mengenal peningkatan utama PyTorch 2.0.
- Memahami arti *backward compatible*.

## Fokusnya: kecepatan

**PyTorch 2.0** adalah rilis besar PyTorch, dan peningkatan utamanya adalah **kecepatan**. Caranya lewat satu baris kode: `torch.compile()`.

Setelah model dibuat, model itu diserahkan ke `torch.compile()`. Hasilnya adalah **compiled model**, yaitu model PyTorch biasa yang di balik layar sudah diberi
berbagai optimasi supaya berjalan lebih cepat, baik saat *training* maupun *inference* (memakai model untuk memprediksi), terutama di GPU yang lebih baru.

## Seberapa cepat?

Tim PyTorch mengujinya pada **163 model open source** dari tiga kumpulan:

- **Hugging Face Transformers**,
- **TIMM** (*PyTorch Image Models*),
- **TorchBench**, kumpulan kode populer pilihan dari GitHub.

Pengujiannya memakai campuran **AMP** (*automatic mixed precision*, sebagian hitungan memakai `float16`) dan presisi `float32`.
Hasilnya, rata-rata *training* menjadi **43% lebih cepat** di GPU NVIDIA A100. Per kumpulan model:

![Speedup torch.compile pada TIMM, TorchBench, dan Hugging Face](../assets/images/pt2-speedup.svg)

!!! note "Jangan berharap angka yang sama"
    Pada percobaan sederhana dengan ResNet50, peningkatan waktu *training* per epoch yang didapat hanya sekitar **10%**, tidak sebesar angka resminya.
    Speedup sangat bergantung pada GPU, ukuran data, ukuran model, dan lama *training*.

Beberapa pengamatan dari percobaan:

- `torch.compile()` terasa jauh lebih berguna kalau GPU dipakai sebanyak mungkin, misalnya *batch size* dan ukuran data yang besar.
- **Epoch pertama lebih lambat**, tetapi epoch berikutnya lebih cepat.
- *Mixed precision*, arsitektur mirip transformer, dan *training* yang lebih lama kemungkinan memberi hasil lebih besar.

## Apakah kode lama masih jalan?

Ya. PyTorch 2.0 **backward compatible** (kompatibel ke belakang): perubahannya bersifat **tambahan**, bukan mengganti cara lama.
Kalau kamu sudah bisa memakai PyTorch 1.x, semua yang sudah dipelajari tetap berlaku, dan fitur barunya bisa langsung dipakai.

## Teknologi di balik layar

`torch.compile()` dirancang supaya "langsung jalan", tetapi ada beberapa teknologi yang menopangnya: **TorchDynamo**, **AOTAutograd**, **PrimTorch**, dan **TorchInductor**.
Kita tidak perlu menguasai semuanya. Secara garis besar, ada dua peningkatan utama yang perlu dipahami:

1. [**Operator fusion**](fusion.md)
2. [**Graph capture**](graph-capture.md)

## Ringkasan

- Fokus PyTorch 2.0 adalah kecepatan, lewat `torch.compile()`.
- Rata-rata resmi 43% lebih cepat saat *training* di A100, tetapi hasilmu bisa jauh berbeda.
- Kode PyTorch lama tetap berjalan.
