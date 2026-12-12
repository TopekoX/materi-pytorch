# Memindahkan Model

## Learning objectives

- Memindahkan file model ke folder demo dengan aman.

## Path sumber dan tujuan

```python
import shutil

effnetb2_foodvision_mini_model_path = "models/09_pretrained_effnetb2_feature_extractor_pizza_steak_sushi_20_percent.pth"

effnetb2_foodvision_mini_model_destination = foodvision_mini_demo_path / effnetb2_foodvision_mini_model_path.split("/")[1]
```

`split("/")` memecah string di tiap garis miring; indeks `[1]` adalah nama filenya, tanpa awalan `models/`.

## Memindahkan

```python
try:
    print(f"[INFO] Attempting to move {effnetb2_foodvision_mini_model_path} to {effnetb2_foodvision_mini_model_destination}")

    shutil.move(src=effnetb2_foodvision_mini_model_path,
                dst=effnetb2_foodvision_mini_model_destination)

    print("[INFO] Model move complete.")

except:
    print(f"[INFO] No model found at {effnetb2_foodvision_mini_model_path}, perhaps its already been moved?")
    print(f"[INFO] Model exists at {effnetb2_foodvision_mini_model_destination}: {effnetb2_foodvision_mini_model_destination.exists()}")
```

- `shutil.move` memindahkan file: hilang dari `models/`, muncul di folder demo.
- Kalau sel dijalankan **dua kali**, file sumber sudah tidak ada. Blok `except` menangkapnya lalu memeriksa apakah file sudah ada di tujuan (`True` atau `False`).

## Ringkasan

- Pakai `try` / `except` agar sel aman dijalankan ulang.
