# Mengunggah ke Spaces

## Learning objectives

- Membuat Space baru.
- Mengunggah file lewat git dan Git LFS.

## Pilihan cara mengunggah

1. Lewat **antarmuka web** (seret dan lepas).
2. Lewat **terminal** dengan git.
3. Lewat library Python **Hugging Face Hub**.

Di sini kita memakai terminal.

## Membuat Space

1. Daftar akun Hugging Face.
2. Pilih **New Space**.
3. Isi nama, misalnya `foodvision_mini`.
4. Pilih lisensi (misalnya MIT), SDK **Gradio**, dan visibilitas **Public**.
5. Tekan **Create Space**. Isinya baru `README.md`.

!!! warning "Publik berarti siapa pun bisa melihat"
    Space publik memperlihatkan seluruh file, termasuk kode dan model. Jangan pernah mengunggah kata sandi, token, atau data pribadi.

## Perintah di terminal

Ganti `NAMA_PENGGUNA` dengan namamu. Perintah salin di bawah berlaku untuk macOS atau Linux; di Windows sesuaikan.

```bash
# 1. Salin repository Space ke komputer
git clone https://huggingface.co/spaces/NAMA_PENGGUNA/foodvision_mini
cd foodvision_mini

# 2. Salin isi folder aplikasi yang sudah diekstrak
cp -R ~/Downloads/foodvision_mini/* .

# 3. Siapkan Git LFS untuk file besar
git lfs install
git lfs track "09_pretrained_effnetb2_feature_extractor_pizza_steak_sushi_20_percent.pth"
git add .gitattributes

# 4. Catat perubahan lalu kirim
git add *
git commit -m "initial commit"
git push
```

| Perintah | Arti |
|---|---|
| `git clone` | Mengunduh salinan repository |
| `cp -R` | Menyalin file beserta isi subfolder |
| `git lfs install` | Mengaktifkan Git LFS |
| `git lfs track` | Menandai file yang disimpan lewat LFS |
| `.gitattributes` | File pencatat aturan LFS |
| `git add` | Memilih file untuk dicatat |
| `git commit -m` | Menyimpan catatan perubahan dengan pesan |
| `git push` | Mengirim ke Hugging Face |

Jika `git lfs` belum ada, pasang dulu (di macOS dengan Homebrew: `brew install git-lfs`). Saat `git push`, Git akan meminta autentikasi akun Hugging Face;
ikuti petunjuk di layar dan jangan menaruh token di dalam file.

Unggahan model butuh beberapa menit. Setelah selesai, Space mulai **building**: memasang semua dependensi.

## Ringkasan

- `clone` → salin file → `lfs track` → `add` → `commit` → `push`.
