# Struktur Aplikasi

## Learning objectives

- Memahami bahwa Space adalah repository git.
- Mengetahui file yang harus disiapkan.

## Space adalah repository git

Di balik layar, setiap Space menyimpan kodenya dalam **repository git**, sama seperti repository model dan dataset di Hugging Face.

!!! info "Istilah: git dan Git LFS"
    **git** melacak perubahan file. **Git LFS** (*Large File Storage*) adalah tambahan untuk file besar (di Hugging Face, di atas 10 MB):
    file besar disimpan terpisah, dan di dalam git hanya ada penunjuknya.

File model kita sekitar 30 MB, jadi perlu Git LFS.

## Susunan folder

```text
demos/
└── foodvision_mini/
    ├── 09_pretrained_effnetb2_feature_extractor_pizza_steak_sushi_20_percent.pth
    ├── app.py
    ├── examples/
    │   ├── example_1.jpg
    │   ├── example_2.jpg
    │   └── example_3.jpg
    ├── model.py
    └── requirements.txt
```

(Nama file contoh di atas hanya ilustrasi.)

| File | Isi |
|---|---|
| file `.pth` | Bobot model terlatih |
| `app.py` | Aplikasi Gradio; **nama ini yang dicari dan dijalankan Spaces secara bawaan** |
| `examples/` | Gambar contoh |
| `model.py` | Kode pembuat arsitektur model |
| `requirements.txt` | Daftar library yang harus dipasang |

Nama file aplikasi bisa diubah lewat `README.md`, tetapi kita pakai bawaannya.

Ini susunan paling sederhana yang bisa dipakai. Seiring aplikasi bertambah rumit, strukturnya boleh dikembangkan.

Idenya sama seperti bab Going Modular: kode penting dipindahkan dari notebook menjadi skrip Python.

## Ringkasan

- Alurnya: Colab → folder berisi file aplikasi → Hugging Face Spaces.
- File utama: model `.pth`, `app.py`, `model.py`, `examples/`, `requirements.txt`.
