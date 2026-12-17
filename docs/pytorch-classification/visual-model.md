# Visual Model

## Learning objectives

- Menggambar model yang sudah dibuat sebagai diagram neural network.
- Memahami bahwa ukuran layer harus saling cocok.
- Memahami arti loss sekitar 0.5 pada klasifikasi biner.

Model `CircleModelV0` masih berupa kode. Supaya lebih mudah dibayangkan, kita gambarkan.

## TensorFlow Playground

TensorFlow adalah framework deep learning lain, mirip PyTorch. Situs *TensorFlow Playground* memungkinkan kita melatih
neural network langsung di browser. Datanya mirip data lingkaran kita.

Pengaturan yang sama dengan model kita:

- **Dua fitur input**, yaitu `x1` dan `x2`. Ini sama dengan dua kolom `X` pada data kita.
- **Satu hidden layer dengan lima neuron**.
- **Satu output**.

Pada kode, ini berarti layer pertama dengan `in_features=2, out_features=5`, lalu layer kedua dengan
`in_features=5, out_features=1`. Modelnya persis sama.

Jika aktivasi dibiarkan **linear** (sesuai yang kita pakai sekarang) dan learning rate 0.01, lalu dilatih, *test loss*-nya
bertahan sekitar 0.5 walaupun sudah ribuan epoch. Artinya apa? Pada klasifikasi biner dengan jumlah sampel yang sama
di kedua kelas, menebak secara acak (seperti melempar koin) akan memberi loss sekitar 0.5. Jadi model itu tidak lebih
baik dari tebakan acak. Apakah hal yang sama akan terjadi pada model kita? Itu akan dijawab beberapa sub-bab ke depan.

## Menggambar model

Cara lain memvisualisasikannya adalah menggambar diagram sederhana (bisa dengan alat papan tulis seperti Figma):

- Dua titik **input**: `x1` dan `x2`.
- Satu lapis **hidden** berisi lima unit. Setiap input terhubung ke semua unit hidden.
- Satu **output**, yaitu nilai `y`.

![Diagram CircleModelV0: dua input x1 dan x2, lima hidden unit, dan satu output y, dengan layer_1 Linear(2 ke 5) dan layer_2 Linear(5 ke 1)](../assets/images/visual-model-diagram.svg)

Itulah yang terjadi pada komputasi maju. Pada kode terlihat seolah hanya ada satu input layer, satu hidden layer, dan satu
output layer, tetapi bentuknya sama persis dengan gambar.

Apa pun datasetnya, kita perlu membuat input layer yang sesuai. Jika ada sepuluh fitur, ada sepuluh input. Jika empat fitur,
ada empat. Kita bisa mengubah jumlah hidden unit (`out_features`) sesuka hati. Satu-satunya aturan: layer yang menerima
harus punya bentuk yang cocok dengan keluaran layer sebelumnya.

## Tantangan

Buka TensorFlow Playground dan tiru jaringan ini, lalu coba beberapa variasi (misalnya lima hidden layer dengan lima
neuron per layer). Apakah jaringan itu bisa memisahkan data lingkaran? Hanya mencoba yang bisa menjawab. Bagian
selanjutnya akan menguji model kita sendiri.

Sub-bab berikutnya menunjukkan cara lain membuat jaringan yang sama dengan kode yang lebih singkat.

## Ringkasan

- Model dua layer kita ekuivalen dengan jaringan 2 input, 5 hidden unit, dan 1 output.
- `in_features` sebuah layer harus cocok dengan `out_features` layer sebelumnya.
- Loss sekitar 0.5 pada klasifikasi biner seimbang sama dengan tebakan acak.
