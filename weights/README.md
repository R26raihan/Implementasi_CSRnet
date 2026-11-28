# Model Weights

Direktori ini menyimpan seluruh bobot (pretrained/trained weights) yang digunakan dalam proyek, dikelompokkan berdasarkan arsitektur model.

## Struktur

```text
weights/
├── csrnet/
│   └── csrnet_weights.pth     # CSRNet crowd density estimation (PyTorch state_dict, VGG16 frontend + dilated backend)
└── yolo/
    └── yolo26m.pt             # Ultralytics YOLO26m person detector (COCO pretrained)
```

## Konfigurasi Path

Seluruh path bobot diatur secara terpusat di [`config/paths.py`](../config/paths.py):
- `CSRNET_WEIGHTS_PATH` -> `weights/csrnet/csrnet_weights.pth`
- `DEFAULT_YOLO_WEIGHTS_PATH` -> `weights/yolo/yolo26m.pt`

## Mengganti atau Menambah Model

- **YOLO**: simpan file `.pt` baru di `weights/yolo/` (misalnya `yolo26l.pt` atau `yolo11m.pt`), lalu jalankan:
  ```powershell
  .\.venv\Scripts\python.exe main.py --model weights/yolo/nama_model.pt
  ```
- **CSRNet**: ganti `weights/csrnet/csrnet_weights.pth` atau ubah `CSRNET_WEIGHTS_PATH` di `config/paths.py`.
