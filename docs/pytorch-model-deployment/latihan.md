# Latihan

## Learning objectives

- Memperdalam pemahaman lewat percobaan mandiri.

## Daftar latihan

1. Ukur waktu prediksi kedua model di **GPU**, lalu bandingkan dengan CPU.
2. Latih EffNetB2 FoodVision Mini lebih lama dan tambahkan data augmentation. Apakah akurasinya naik?
3. Evaluasi FoodVision Big pada **seluruh** data test Food101, bukan hanya 20%.
4. Latih FoodVision Big pada **seluruh** data training (lima kali lebih banyak, jadi lebih lama). Seberapa banyak hasilnya membaik?
5. Tambahkan satu kelas makanan yang belum ada di Food101, misalnya dengan mengumpulkan sekitar 50 gambar.
6. Pikirkan cara agar aplikasi bisa menangani gambar **bukan makanan**.
7. Pakai tombol **Flag** untuk mengumpulkan prediksi yang salah.
8. Coba percepat inference di CPU, misalnya dengan panduan *performance tuning* PyTorch, ONNX Runtime, atau OpenVINO.
9. Deploy demo buatanmu sendiri dan masukkan ke portofolio.

!!! tip "Cara berlatih"
    Coba tulis sendiri dulu sebelum melihat solusi. Kalau ragu, jalankan kodenya.

## Ringkasan

- Latihan berfokus pada kecepatan, skala data, dan kasus gagal di dunia nyata.
