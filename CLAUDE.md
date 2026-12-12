# Belajar PyTorch (blog MkDocs Material, bahasa Indonesia)

Situs: https://TopekoX.github.io/materi-pytorch/ (repo `TopekoX/materi-pytorch`).

## Perintah

- Build dan validasi: `mkdocs build --strict -d <folder-sementara>` (jalankan setiap selesai mengubah)
- Pratinjau lokal: `mkdocs serve`
- Deploy: `mkdocs gh-deploy --force` (mendorong ke branch `gh-pages`)
- Perubahan lewat branch dan pull request ke `main`. Jangan merge atau commit tanpa diminta.

## Struktur

- `mkdocs.yml`: navigasi dan konfigurasi. Menambah halaman = tambah file di `docs/` **dan** satu baris di `nav`.
- Bab "PyTorch Fundamental" di `docs/pytorch-fundamental/`: satu file per sub-bab, `index.md` berisi daftar isi.
- Ilustrasi SVG di `docs/assets/images/`. CSS di `docs/stylesheets/extra.css` (judul bab di sidebar tebal, kartu `.slide` putih).
- Sidebar memakai panah buka-tutup (fitur `navigation.sections` sengaja tidak dipakai).

## Aturan penulisan

- Seluruh isi dalam **bahasa Indonesia**, ditulis dengan kata sendiri, setia pada materi sumber. Jangan mengarang isi.
- **Jangan menyebut** sumber materi (platform kursus, "lecture", "kursus", atau "di video") di halaman, nav, maupun judul.
  Periksa dengan `grep -rniE "udemy|lecture|kursus" docs mkdocs.yml`.
- Judul sub-bab **pendek**. Label nav sama dengan H1 halaman.
- Struktur halaman: Learning objectives, isi, latihan (jika ada), ringkasan.
- Blok output kode memakai fence ```` ```text title="Output" ````.
- Output kode hanya ditulis jika **deterministik** (bentuk, dtype, hasil hitungan pasti). Jangan mengarang angka acak,
  versi torch, atau hasil `nvidia-smi`; cukup beri keterangan bahwa nilainya acak atau bergantung lingkungan.
- Jangan meng-install atau mengunduh apa pun (torch tidak terpasang), sehingga kode tidak bisa dijalankan lokal.

## Ilustrasi

- Hanya dibuat jika materi sumber memang memiliki ilustrasi. **Latar belakang putih**, bukan hitam.
- Pastikan tidak ada teks yang tumpang tindih. Cek dengan merender:
  `inkscape file.svg -o hasil.png -w 1300` lalu lihat PNG-nya.
- Escape `&` sebagai `&amp;` di SVG.

## Status

- Bab PyTorch Fundamental selesai (32 sub-bab, dari pengantar ML sampai tensor di GPU dan latihan).
- Bab "PyTorch Workflow" ada di `docs/pytorch-workflow/` (24 sub-bab: dari alur kerja, model, training, sampai simpan/muat model dan latihan).
  Sudah di-merge ke `main`, belum deploy.
- Bab "PyTorch Neural Network Classification" ada di `docs/pytorch-classification/` (32 sub-bab: klasifikasi biner,
  memperbaiki model, non-linearitas, multiclass, metrik, dan latihan). Sudah di-merge ke `main`, belum deploy.
- Bab "PyTorch Computer Vision" ada di `docs/pytorch-computer-vision/` (36 sub-bab: FashionMNIST, DataLoader, baseline,
  model non-linear di GPU, CNN TinyVGG, confusion matrix, simpan/muat model, dan rangkuman). Sudah di-merge ke `main`, belum deploy.
- Bab "PyTorch Custom Datasets" ada di `docs/pytorch-custom-datasets/` (37 sub-bab: data pizza/steak/sushi, ImageFolder dan Dataset buatan,
  TinyVGG, train/test step, kurva loss, augmentasi, prediksi gambar kustom, dan rangkuman). Sudah di-merge ke `main`, belum deploy.
- Bab "PyTorch Going Modular" ada di `docs/pytorch-going-modular/` (10 sub-bab: cell mode vs script mode, `%%writefile`, skrip
  `data_setup`, `model_builder`, `engine`, `utils`, `train`, dan latihan). Sudah di-merge ke `main`, belum deploy.
- Bab "PyTorch Transfer Learning" ada di `docs/pytorch-transfer-learning/` (19 sub-bab: model pre-trained EfficientNet_B0, transformasi manual/otomatis,
  feature extraction, melatih, kurva loss, dan prediksi gambar). Sudah di-merge ke `main`, belum deploy.
- Bab "PyTorch Experiment Tracking" ada di `docs/pytorch-experiment-tracking/` (22 sub-bab: TensorBoard dan `SummaryWriter`, `create_writer`,
  delapan eksperimen EfficientNet_B0/B2, model terbaik, dan prediksi). Sudah di-commit di branch
  `materi-pytorch-experiment-tracking`, belum ada pull request atau deploy.
- Bab "PyTorch Paper Replicating" ada di `docs/pytorch-paper-replicating/` (48 sub-bab: membedah paper ViT, empat persamaan, kelas `ViT`,
  training, dan ViT pre-trained). Sudah di-commit di branch
  `materi-pytorch-experiment-tracking`, belum ada pull request atau deploy.
- Bab "PyTorch Model Deployment" ada di `docs/pytorch-model-deployment/` (51 sub-bab: konsep deployment, EffNetB2 vs ViT, Gradio, Hugging Face Spaces,
  FoodVision Mini dan FoodVision Big). Sudah di-commit di branch
  `materi-pytorch-experiment-tracking`, belum ada pull request atau deploy.
- Bab setelahnya (PyTorch 2.0 dan `torch.compile`) belum dimulai.
- Output kode yang masih kosong: nilai acak (`torch.rand`), versi torch, dan `nvidia-smi`.
