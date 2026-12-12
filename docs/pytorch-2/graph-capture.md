# Graph Capture

## Learning objectives

- Memahami *graph capture* dan kelemahannya.

## Apa itu graph capture?

Model neural network adalah serangkaian operasi. **Graph capture** (atau *graph tracing*) berarti menelusuri semua operasi yang perlu dilakukan,
lalu **mencatatnya di awal**, sebelum benar-benar dibutuhkan.

![Graph capture mencatat semua operasi lebih dulu](../assets/images/pt2-graph-capture.svg)

Pada gambar, tiap lingkaran adalah satu operasi. Garis menunjukkan urutannya. Graph capture "memotret" seluruh peta itu sekaligus.

## Analogi: menyetir

**Tanpa graph capture** seperti pergi ke daerah baru sambil mengikuti petunjuk GPS belokan demi belokan.
Kamu bisa mengikutinya, tetapi tetap harus berpikir di setiap belokan. Begitu juga PyTorch: untuk melakukan penjumlahan, ia harus mencari dulu apa itu penjumlahan, baru mengerjakannya.
Ini cepat, tetapi tetap ada **overhead** (biaya tambahan).

**Dengan graph capture** seperti menyetir di lingkungan rumah sendiri. Kamu hampir tidak perlu berpikir mau belok ke mana, seperti berjalan otomatis.

## Ada harganya

Untuk hafal jalan pulang, dulu kamu butuh waktu belajar. Graph capture juga begitu: perlu waktu di **awal** untuk menghafal operasi,
baru proses selanjutnya menjadi lebih cepat. Inilah sebabnya epoch pertama pada compiled model lebih lambat.

!!! tip "Bacaan lanjutan"
    Untuk memahami fusion, memory bandwidth, dan overhead lebih dalam, baca *Making Deep Learning Go Brrrr From First Principles* karya Horace He.

## Ringkasan

- Graph capture mencatat operasi model di awal, sehingga tidak perlu dicari satu per satu.
- Ada biaya waktu di awal, lalu proses berikutnya lebih cepat.
