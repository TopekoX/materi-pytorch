# Memilih Model Pre-trained

## Learning objectives

- Mengetahui tiga kriteria memilih model: kecepatan, ukuran, dan performa.
- Membaca tabel bobot klasifikasi `torchvision`.
- Memahami konteks "bitter lesson".

Model pre-trained bisa dicari di pustaka domain PyTorch, `timm`, Hugging Face Hub, atau Papers with Code. Tetapi bagaimana memilih? Tidak ada jawaban pasti. Seperti banyak hal di
machine learning, motto praktisi berlaku: **eksperimen, eksperimen, eksperimen**. Ide transfer learning adalah mengambil model yang sudah bekerja baik pada masalah yang mirip, lalu
menyesuaikannya dengan masalah kita.

## Tiga hal yang dipertimbangkan

1. **Kecepatan**: seberapa cepat model berjalan?
2. **Ukuran**: seberapa besar modelnya? Model dengan banyak parameter butuh perangkat keras tertentu untuk menyimpannya.
3. **Performa**: seberapa baik model pada masalahmu (misalnya akurasi klasifikasi makanan)?

Ketiganya saling terkait. Contoh kecepatan: model mobil swakemudi harus sangat cepat dan berada di dalam mobil, karena tidak mungkin menunggu video diunggah ke server lalu hasilnya dikirim kembali.
Jadi pertanyaannya: model akan berjalan di perangkat (*on-device*) atau di server? Idealnya kita ingin model tercepat, terkecil, dengan performa terbaik, walau tidak ada solusi sempurna.

Untuk Food Vision Mini, misalkan targetnya adalah perangkat seluler: modelnya harus cepat, relatif kecil agar muat, dan performanya cukup baik agar orang mau memakainya
(untuk klasifikasi makanan, targetnya sekitar 90% akurasi atau lebih; untuk mobil swakemudi tentu lebih tinggi lagi).

## Membaca tabel bobot

Dokumentasi `torchvision` punya tabel semua bobot klasifikasi yang tersedia. Sebagian besar dilatih pada ImageNet-1K. Kolom penting:

- **Akurasi** pada ImageNet: gambaran performa.
- **Jumlah parameter**: gambaran ukuran. Umumnya parameter lebih sedikit berarti inferensi lebih cepat (tidak selalu), karena tiap parameter adalah komputasi yang harus dilalui.

Kita mencari kompromi terbaik: akurasi tertinggi dengan parameter paling sedikit.

- **EfficientNet_B0**: akurasi sekitar 78% dengan sekitar 5 juta parameter.
- **Inception V3**: akurasinya sedikit di bawah EfficientNet_B0, tetapi parameternya sekitar enam kali lipat.
- **RegNet_X**: akurasinya mirip EfficientNet_B0, tetapi lebih besar.
- **MobileNet V3 Large**: akurasi sekitar 75%, dengan jumlah parameter sebanding; cocok untuk perangkat seluler tetapi performanya di bawah EfficientNet_B0.

Pada contoh ini EfficientNet_B0 adalah salah satu pilihan terbaik dari sisi performa dibanding ukuran. Aturan umum: pada keluarga model dengan angka (misalnya B0, B1, B2), makin besar angkanya
makin besar modelnya. Model terbesar (misalnya B7) mungkin berperforma terbaik tetapi bisa terlalu besar untuk dijalankan di aplikasimu. Karena itu mulailah dari yang kecil dan naikkan bila perlu.

Latihan tambahan: telusuri tabel tersebut dan cari model dengan rasio akurasi terhadap parameter yang lebih baik daripada EfficientNet_B0.

## The bitter lesson

Esai *The Bitter Lesson* menyimpulkan dari 70 tahun riset AI bahwa metode umum yang memanfaatkan komputasi pada akhirnya paling efektif dengan selisih besar. Intinya: makin banyak data
dan komputasi, dan makin umum metodenya (misalnya jaringan saraf), makin baik hasilnya. Jadi jika komputasi tak terbatas, pilih model terbesar yang bisa. Tetapi kita tidak punya itu: kita
mulai kecil dan memperbesar bila perlu.

## Ringkasan

- Pertimbangkan kecepatan, ukuran, dan performa; tempat model berjalan (perangkat atau server) ikut menentukan.
- Pada tabel bobot `torchvision`, cari akurasi tinggi dengan parameter sedikit.
- Kita memakai EfficientNet_B0 untuk Food Vision Mini, dan mulai dari yang kecil.
