# Rangkuman dan Latihan

## Learning objectives

- Merangkum poin utama transfer learning.
- Mengenal latihan dan bahan tambahan.

Model transfer learning pertama kita berjalan sangat baik. Berikut pelajaran utamanya.

## Poin utama

- Transfer learning sering memberi hasil bagus dengan **data kustom yang relatif sedikit**.
- Karena kekuatan ini, ada pertanyaan yang baik diajukan di awal setiap masalah: **apakah sudah ada model berkinerja baik untuk masalahku?** Ingat tempat mencari model pre-trained:
  pustaka domain PyTorch, `timm`, Hugging Face Hub, dan Papers with Code.
- Saat memakai model pre-trained, data kustom harus **diformat dan diproses dengan cara yang sama** seperti data latih model aslinya (kita memakai transformasi). Jika tidak, performa bisa menurun.
- Hal yang sama berlaku saat memprediksi data kustom: kita menulis fungsi yang cukup besar untuk memformat gambar sebelum diberikan ke model.
- Feature extraction: bekukan layer dasar (`requires_grad = False`) dan ganti classifier head agar sesuai jumlah kelas.
- Kita membangun model yang jauh lebih baik daripada TinyVGG pada data pizza, steak, dan sushi.

## Latihan dan bahan tambahan

Latihan ada di repositori materi (folder `extras`): template notebook latihan dengan bagian `TODO` yang harus kamu isi (hanya kode boilerplate yang sudah diberikan), lalu contoh
notebook solusi, dan rekaman penyelesaian latihan di YouTube. Bahan tambahan berisi hal-hal yang disebut di bab ini tetapi belum dibahas, termasuk fine-tuning.

Saran: kerjakan sendiri dulu, lalu bandingkan dengan solusi.

## Ringkasan

- Transfer learning = mengambil pola yang sudah dipelajari dan menyesuaikannya dengan masalahmu; hasil bagus dengan data sedikit.
- Format data kustom harus sama dengan data latih model pre-trained (transformasi, bentuk, tipe data, device).
- Bab berikutnya membahas pelacakan eksperimen untuk membandingkan banyak model.
