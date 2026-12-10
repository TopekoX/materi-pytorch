# Menjalankan Cell Mode

## Learning objectives

- Menjalankan notebook cell mode dan melihat hasil tiap sel.
- Memahami bahwa bagian ini mengulang kode yang sudah pernah ditulis.
- Melihat pratinjau perbedaan cell mode dan script mode.

Kita menjalankan notebook cell mode dari awal untuk menekankan apa yang dilakukan sel-selnya. Setelah me-restart runtime, hapus folder `data` dan `models` yang dibuat sebelumnya, agar jelas
bahwa semuanya dihasilkan oleh notebook:

```python
!rm -rf data
!rm -rf models
```

Tanda seru (`!`) di sel kode berarti baris itu dijalankan di command line.

## Bagian 1: mengambil data

Sel ini sama dengan kode di bab Custom Datasets:

- impor `os` dan `zipfile`, lalu siapkan path folder `data`,
- jika folder gambar belum ada, unduh dan ekstrak data pizza, steak, dan sushi, lalu hapus file zip.

Hasilnya berupa folder `data` dalam format klasifikasi gambar standar: folder `train` dan `test`, dan di dalam masing-masing ada folder `pizza`, `steak`, `sushi`. Label tiap gambar adalah nama
foldernya. Kamu bisa mencoba mengubah sel ini menjadi skrip sendiri dengan ilmu bab ini (itu latihan pertama).

Berikutnya path folder latih dan uji disiapkan, yang juga mengulang kode sebelumnya. Prinsip bab ini adalah **memakai ulang kode yang berguna**.

## Bagian 2: dataset dan DataLoader

Dataset dalam format standar bisa dimuat dengan `torchvision.datasets` dan `transforms`, lalu dijadikan data loader. Menjalankan sel-selnya memberi kita nama kelas, kamus kelas, panjang
dataset, data loader latih dan uji, serta ukuran dan bentuk satu gambar.

Karena kode seperti ini sudah sering kita tulis, akan lebih baik jika **dijadikan fungsi** dalam skrip Python yang bisa dipakai ulang. Itu yang dibuat di notebook script mode: mulai dari
bagian "membuat dataset dan DataLoader dalam script mode" (bagian 2.1), dan kita kerjakan di sub-bab berikutnya.

## Ringkasan

- Notebook cell mode hanya mengulang kode yang sudah ada, dalam sel-sel ringkas.
- `!` menjalankan perintah di command line dari dalam sel.
- Langkah selanjutnya: mengubah sel dataset dan DataLoader menjadi skrip.
