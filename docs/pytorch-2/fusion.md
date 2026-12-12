# Operator Fusion

## Learning objectives

- Memahami apa itu *bandwidth cost*.
- Memahami cara *operator fusion* menguranginya.

## Masalahnya: memindahkan data

GPU modern sangat cepat menghitung. Saking cepatnya, yang sering menghambat *training* bukan hitungannya, melainkan **seberapa cepat data bisa dipindahkan** ke GPU.
Kemampuan memindahkan data ini disebut **bandwidth** atau **memory bandwidth**.

![Biaya bandwidth antara memory dan GPU](../assets/images/pt2-fusion.svg)

Setiap kali data bolak-balik antara **memory** (tempat menyimpan) dan **compute** (GPU yang menghitung), ada biaya waktu yang disebut **bandwidth cost**.
Tujuan kita: menekan biaya ini sekecil mungkin, dan menyuapi GPU yang "lapar data" sebanyak mungkin.

## Solusinya: gabungkan operasi

**Operator fusion** (atau *fusion* saja) meringkas banyak operasi menjadi satu, atau menjadi lebih sedikit.

Tanpa fusion, polanya seperti ini:

```text
hitung -> simpan ke memory -> hitung -> simpan ke memory -> hitung -> simpan ke memory
```

Dengan fusion, operasi dirangkai sebanyak mungkin dulu, baru hasilnya disimpan:

```text
hitung -> hitung -> hitung -> simpan ke memory
```

## Analogi: blender

Bayangkan membuat smoothie. Blender pandai memblender, seperti GPU pandai melakukan perkalian matriks.

- **Tanpa fusion:** bahan dimasukkan satu per satu, dan blender dinyalakan setiap kali ada bahan baru. Memblendernya cepat, tetapi banyak waktu habis untuk memasukkan bahan satu per satu.
- **Dengan fusion:** semua bahan dimasukkan di awal, lalu diblender **sekali**. Perlu sedikit waktu di awal, tetapi waktu yang tadinya terbuang didapat kembali.

## Ringkasan

- Hambatan utama sering kali perpindahan data, bukan hitungan.
- *Operator fusion* merangkai beberapa operasi sehingga data lebih jarang bolak-balik ke memory.
