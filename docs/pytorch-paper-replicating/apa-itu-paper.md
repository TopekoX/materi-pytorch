# Apa itu Paper Riset ML

## Learning objectives

- Memahami apa itu paper riset machine learning.
- Mengenal bagian-bagian umum sebuah paper dan cara membacanya.

## Paper riset itu apa?

Ketika seorang peneliti menemukan cara baru, misalnya arsitektur jaringan yang lebih baik, mereka menuliskannya dalam bentuk **paper**: laporan ilmiah yang menjelaskan masalah apa yang ingin dipecahkan,
bagaimana caranya, dan sebaik apa hasilnya. Orang lain bisa membaca, menguji, dan membangun di atasnya.

Sepanjang bab ini kita memakai satu paper sebagai bahan, yaitu paper **ViT** (*Vision Transformer*) berjudul *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*.
Judulnya bisa diartikan "sebuah gambar senilai 16x16 kata": gambar diperlakukan seperti kalimat, dan potongan-potongan gambar diperlakukan seperti kata.

!!! info "Istilah: Transformer"
    **Transformer** adalah jenis arsitektur deep learning yang cara belajar utamanya memakai mekanisme **self-attention**, yaitu memberi bobot kepentingan berbeda pada tiap bagian input.
    Sebagai pembanding, CNN (yang kita pakai di bab Computer Vision) belajar terutama lewat **layer konvolusi**.
    Transformer awalnya dipakai untuk teks (*Natural Language Processing* atau NLP), lalu diterapkan juga pada gambar.

Kita tidak perlu menguasai seluruh teori Transformer lebih dulu. Fokus bab ini adalah **menulis kode PyTorch** dari paper tersebut.

## Anatomi sebuah paper

Sebagian besar paper machine learning, dan banyak paper ilmiah lain, punya susunan yang mirip:

| Bagian | Isi | Pertanyaan yang dijawab |
|---|---|---|
| Abstract | Ringkasan satu paragraf | Temuan dan kontribusi utamanya apa? |
| Introduction | Latar belakang dan riset sebelumnya | Masalahnya apa, dan apa yang diusulkan? |
| Method | Langkah yang dilakukan peneliti | Bagaimana cara membuatnya ulang? |
| Results | Hasil percobaan | Lebih baik dari yang lain? Ada temuan baru? |
| Conclusion | Kesimpulan | Riset berikutnya ke arah mana? |
| References | Daftar riset yang dirujuk | Ide ini dibangun di atas apa? |
| Appendix | Lampiran | Detail apa yang tidak muat di bagian utama? |

Bagian **Method** mirip resep masakan: daftar bahan dan urutan langkah supaya orang lain bisa menghasilkan "masakan" yang sama. Bagian inilah yang paling penting saat kita mereplikasi.

Susunan di atas hanya panduan umum. Nama bagian bisa berbeda, dan sebuah paper bisa punya bagian tambahan.

## Paper saling bertumpu

Daftar *References* paper ViT berisi puluhan paper lain. Contohnya, rancangan modelnya mengikuti Transformer asli dari paper *Attention is All You Need* (2017), tempat arsitektur Transformer pertama kali diperkenalkan.
Jika menemukan konsep yang asing, menelusuri referensinya adalah cara yang baik untuk memahaminya.

!!! tip "Jangan minder"
    Paper ViT ditulis oleh 12 peneliti yang sangat ahli. Sangat wajar jika setelah membacanya beberapa kali masih ada yang belum dipahami.
    Kemampuan membaca paper tumbuh dengan latihan, sama seperti keterampilan lain.

## Latihan

Baca paper ViT sekali dari awal sampai akhir. Untuk pertama kali, ini bisa memakan beberapa jam. Tandai bagian yang membingungkan; sebagian besar akan kita bahas satu per satu.

## Ringkasan

- Paper adalah laporan ilmiah berisi masalah, metode, dan hasil.
- Bagian umum: abstract, introduction, method, results, conclusion, references, appendix.
- Bab ini memakai paper ViT, tetapi cara membedahnya bisa dipakai pada paper lain.
