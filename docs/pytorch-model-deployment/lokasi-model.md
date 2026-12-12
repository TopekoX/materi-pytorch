# Lokasi Model

## Learning objectives

- Membedakan deployment on device dan di cloud.
- Memahami kelebihan dan kekurangan masing-masing.

## On device dan cloud

![Perbandingan model di perangkat dan model di cloud](../assets/images/deploy-location.svg)

Contoh model **on device**: deteksi teks pada foto di ponsel, atau pengenalan objek pada mobil yang menyetir sendiri.
Contoh layanan **cloud** untuk menjalankan model: Google Cloud, Amazon Web Services (AWS), Azure Machine Learning, dan Hugging Face.

## Contoh: mobil yang menyetir sendiri

Bayangkan mobil Tesla yang memakai model untuk melihat jalan.

- Kalau modelnya **di dalam mobil**, ukurannya harus kecil karena daya komputasinya terbatas. Ketelitiannya mungkin sedikit lebih rendah, tetapi prediksinya keluar cepat.
- Kalau modelnya **di cloud**, ukurannya bisa jauh lebih besar dan lebih teliti. Tetapi mobil harus mengirim data, menunggu dihitung, lalu menerima jawaban. Saat jawaban tiba, mungkin sudah terlambat.

Waktu terbesar biasanya bukan untuk menghitung, melainkan untuk mengirim data lewat jaringan. Dan kalau tidak ada sinyal, data tidak bisa dikirim sama sekali.
Untuk kasus ini, model on device adalah **keharusan** demi keselamatan.

!!! info "Istilah: latency"
    **Latency** adalah waktu tunggu dari data dikirim sampai prediksi diterima. Makin kecil makin baik.

Model yang sama bisa memakai keduanya untuk keperluan berbeda: prediksi saat mengemudi dilakukan di mobil, sedangkan **pelatihan** model yang lebih baik dilakukan di cloud karena sumber dayanya jauh lebih besar.

## Kelebihan dan kekurangan

| | On device | Cloud |
|---|---|---|
| **Kelebihan** | Bisa sangat cepat karena data tidak keluar dari perangkat | Daya komputasi hampir tak terbatas dan bisa dinaikkan sesuai kebutuhan |
| | Menjaga privasi karena data tetap di perangkat | Cukup deploy satu kali, lalu dipakai dari mana saja lewat API |
| | Tidak butuh internet | Bisa disambungkan ke layanan cloud yang sudah dimiliki perusahaan |
| **Kekurangan** | Daya komputasi terbatas, model besar jadi lambat | Biaya bisa membengkak kalau batas skala tidak diatur |
| | Ruang penyimpanan terbatas | Prediksi bisa lebih lambat karena data harus bolak-balik |
| | Sering harus disesuaikan untuk tiap jenis perangkat | Data keluar dari perangkat, bisa menimbulkan masalah privasi |

!!! info "Istilah: API"
    **API** (*application programming interface*) adalah cara dua program saling berkomunikasi. Model yang di-deploy sebagai API bisa menerima permintaan
    "ini datanya, tolong kembalikan prediksinya" dari program mana pun.

Contoh soal biaya: aplikasi yang tiba-tiba viral bisa menyalakan sangat banyak komputer di cloud. Kalau tidak dibatasi, tagihannya bisa sangat besar saat kita bangun tidur.

## Bacaan tambahan

Dua contoh yang menarik: menjalankan model PyTorch di **Raspberry Pi** (komputer kecil) dengan kamera, dari blog PyTorch;
dan tulisan *Moving ML Inference from the Cloud to the Edge* oleh Jo Kristian Bergum.

Ada juga pilihan menjalankan model langsung di **browser**, misalnya dengan ONNX Runtime Web.

## Ringkasan

- On device: cepat dan privat, tetapi terbatas.
- Cloud: kuat dan fleksibel, tetapi ada biaya, latency jaringan, dan soal privasi.
- Pilihan bergantung pada kebutuhan.
