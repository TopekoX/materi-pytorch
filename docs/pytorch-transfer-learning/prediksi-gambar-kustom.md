# Prediksi pada Gambar Kustom

## Learning objectives

- Mengunduh gambar kustom dan memprediksinya dengan model transfer learning.
- Membandingkan keyakinan model dengan TinyVGG.
- Mengetahui arah pengembangan Food Vision Mini.

Ujian sebenarnya bagi model machine learning adalah memprediksi data kustommu sendiri. Kita pakai kembali gambar "pizza dad" dari bab sebelumnya. Idealnya model memprediksi **pizza**.

## Mengunduh gambar

```python
import requests

custom_image_path = data_path / "04-pizza-dad.jpeg"

# Unduh gambar jika belum ada
if not custom_image_path.is_file():
    with open(custom_image_path, "wb") as f:
        # Gunakan tautan raw saat mengunduh dari GitHub
        request = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/images/04-pizza-dad.jpeg")
        print(f"Downloading {custom_image_path}...")
        f.write(request.content)
else:
    print(f"{custom_image_path} already exists, skipping download.")
```

Gambarnya cukup besar, tetapi tidak masalah: `pred_and_plot_image` akan memformatnya untuk model.

## Memprediksi

```python
pred_and_plot_image(model=model,
                    image_path=custom_image_path,
                    class_names=class_names)
```

Hasilnya prediksi **pizza** dengan probabilitas sekitar 0,5 pada percobaan sumber (nilaimu bisa sedikit berbeda, tetapi seharusnya mendekati). Sebagai pembanding, TinyVGG juga menebak pizza
pada gambar ini, tetapi dengan probabilitas prediksi yang lebih rendah. Jadi model transfer learning lebih yakin.

Yang sudah kita lakukan: membuat *backbone* EfficientNet_B0, menyesuaikannya dengan data pizza, steak, dan sushi, dan kini model memakai pola dari ImageNet plus data kustom kita untuk memprediksi
data dari dunia nyata. Fungsi yang sama bisa dipakai untuk gambarmu sendiri.

## Mengembangkan Food Vision Mini

Jenis model yang sama (EfficientNet_B0) dipakai dalam aplikasi nyata untuk mengenali makanan dari foto. Food Vision Mini baru mengenali tiga makanan. Untuk memperluasnya, tambah data latih
dan lihat seberapa bagus hasil transfer learning. Padahal kita hanya memakai sekitar 70-an gambar latih per kelas, yang tidak banyak dalam konteks deep learning. Itulah kekuatan transfer learning.

## Ringkasan

- Unduh gambar kustom dengan `requests` dari tautan `raw`, lalu panggil `pred_and_plot_image`.
- Model transfer learning memprediksi pizza dan lebih yakin dibanding TinyVGG.
- Dengan data lebih banyak, Food Vision Mini bisa diperluas ke lebih banyak makanan.
