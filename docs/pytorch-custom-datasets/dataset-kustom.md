# Apa itu Dataset Kustom

## Learning objectives

- Memahami mengapa kita perlu memuat data milik sendiri ke PyTorch.
- Mengenal pustaka domain PyTorch dan modul dataset di masing-masing.
- Mengetahui proyek yang akan dibangun di bab ini dan garis besar isinya.

## Bantuan

Seperti bab sebelumnya, ikuti kodenya dan ketik sendiri. Pegangan yang sama berlaku:

- Jika ragu, jalankan kodenya (*if in doubt, run the code*).
- Baca docstring: tekan `Shift` + `Cmd` + `Space` di Google Colab (di Windows biasanya `Ctrl`).
- Cari di internet, misalnya Stack Overflow dan dokumentasi PyTorch.
- Coba lagi. Telusuri kembali kodemu.
- Jika masih buntu, tanyakan di halaman diskusi GitHub repositori materi. Sertakan nomor materi, kode, dan pertanyaanmu.

Materi lengkap tersedia dalam bentuk buku daring dan notebook referensi (*ground truth*) di repositori.

## Apa itu dataset kustom?

Sejauh ini kita sudah membangun beberapa jaringan saraf PyTorch pada dataset bawaan seperti FashionMNIST. Tetapi bagaimana jika kamu punya
**dataset sendiri** atau sedang mengerjakan masalahmu sendiri? Bisakah PyTorch membangun model untuknya? Bisa, tetapi data itu harus melalui beberapa
langkah prapemrosesan agar kompatibel dengan PyTorch. Itulah yang dibahas di bab ini.

## Pustaka domain PyTorch

Setiap jenis data punya pustaka domain sendiri:

| Jenis data | Pustaka | Contoh masalah |
| --- | --- | --- |
| Gambar | `torchvision` | Mengklasifikasikan foto sebagai pizza, steak, atau sushi |
| Teks | `torchtext` | Mengklasifikasikan ulasan sebagai positif atau negatif |
| Audio | `torchaudio` | Mengenali lagu dari suaranya (seperti aplikasi pengenal musik) |
| Rekomendasi | `torchrec` | Memperbarui beranda toko daring atau layanan streaming dengan rekomendasi |

Masing-masing punya modul **dataset** dengan fungsi pemuat data untuk sumber data yang berbeda. Untuk visi komputer, `torchvision.datasets`
berisi dataset yang sudah jadi (seperti FashionMNIST) sekaligus fungsi untuk memuat data visi milikmu sendiri. Dokumentasinya juga mencantumkan
`torchaudio`, `torchtext`, `torchvision`, `torchrec`, dan `torchdata`. `torchdata` berisi banyak fungsi bantu pemuatan data dan masih berstatus beta saat
materi ini dibuat, jadi bisa berubah. Bacaan tambahan yang baik setelah bab ini.

## Proyek: Food Vision Mini

Kita akan memuat gambar **pizza, steak, dan sushi** (subset dari dataset Food 101), lalu membangun model klasifikasi gambar yang bisa mengenali
gambar pizza sebagai pizza, sushi sebagai sushi, dan steak sebagai steak. Model seperti ini bisa menjadi dasar aplikasi pengenal gambar makanan.

Kita sudah pernah membangun model visi komputer. Pertanyaan sekarang: bagaimana memasukkan **data sendiri** ke model itu? Kita tetap mengikuti alur kerja
PyTorch: memuat data, membangun model, memilih loss function dan optimizer, membuat training loop, mengevaluasi, memperbaiki lewat eksperimen, lalu
menyimpan dan memuat model. Kita juga akan berlatih memprediksi **data kustom milik kita sendiri**, langkah yang sangat penting saat melatih model
sendiri.

## Cakupan bab

1. Mendapatkan dataset kustom, menyatu dengan datanya (menyiapkan dan memvisualisasikannya).
2. Mengubah data agar bisa dipakai model.
3. Memuat data kustom dengan fungsi bawaan dan fungsi buatan sendiri.
4. Membangun model visi komputer (Food Vision Mini) untuk klasifikasi multiclass pizza, steak, dan sushi.
5. Membandingkan model dengan dan tanpa **data augmentation**.
6. Membuat prediksi pada data kustom, yaitu data di luar set latih dan set uji.

## Ringkasan

- Dataset kustom dibutuhkan saat datamu bukan dataset bawaan PyTorch.
- Setiap domain (visi, teks, audio, rekomendasi) punya pustaka dan modul dataset sendiri.
- Proyek bab ini: Food Vision Mini, klasifikasi gambar pizza, steak, dan sushi.
