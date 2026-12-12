# File class_names.txt

## Learning objectives

- Menyimpan daftar kelas ke file teks dan membacanya kembali.

## Mengapa file terpisah?

Menulis 101 nama langsung di `app.py` membuatnya berantakan. Lebih rapi disimpan di file teks, **satu nama per baris**.

## Menulis

```python
foodvision_big_class_names_path = foodvision_big_demo_path / "class_names.txt"

with open(foodvision_big_class_names_path, "w") as f:
    print(f"[INFO] Saving Food101 class names to {foodvision_big_class_names_path}")
    f.write("\n".join(food101_class_names))
```

- Mode `"w"` berarti *write*.
- `"\n".join(...)` menggabungkan semua nama dengan **baris baru** (`\n`) sebagai pemisah.
- `with` menutup file otomatis.

## Membaca kembali

```python
with open(foodvision_big_class_names_path, "r") as f:
    food101_class_names_loaded = [food.strip() for food in f.readlines()]

food101_class_names_loaded[:5]
```

```text title="Output"
['apple_pie', 'baby_back_ribs', 'baklava', 'beef_carpaccio', 'beef_tartare']
```

- Mode `"r"` berarti *read*.
- `readlines()` menghasilkan daftar baris, masing-masing masih berakhiran `\n`.
- `strip()` membuang spasi dan baris baru di awal dan akhir.

## Ringkasan

- Tulis dengan `join`, baca dengan `readlines` dan `strip`.
