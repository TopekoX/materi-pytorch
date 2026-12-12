# Daftar Contoh

## Learning objectives

- Menyiapkan contoh gambar untuk demo.

## Mengapa perlu contoh?

Tidak semua pengunjung punya foto yang siap diunggah. Gambar contoh membuat mereka bisa langsung mencoba, sekaligus menunjukkan cara memakai aplikasinya.

## Format list of lists

Parameter `examples` pada `gr.Interface` bisa diisi **daftar yang berisi daftar**: setiap daftar dalam berisi nilai untuk satu contoh.
Karena masukan kita hanya satu (gambar), tiap daftar dalam berisi satu path.

```python
example_list = [[str(filepath)] for filepath in random.sample(test_data_paths, k=3)]
example_list
```

- `random.sample(..., k=3)` memilih tiga gambar acak, sehingga hasilmu akan berbeda.
- `str(filepath)` mengubah objek `Path` menjadi string, bentuk yang disukai Gradio.
- Kurung siku ganda membentuk list of lists.

## Ringkasan

- Siapkan tiga contoh dalam bentuk `[[path1], [path2], [path3]]`.
