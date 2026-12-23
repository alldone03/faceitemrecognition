# Carried Item & Face Recognition Desktop App (PyQt + MVP)

Aplikasi desktop Python real-time untuk mendeteksi barang yang dibawa seseorang dan mengenali wajah pembawanya (dari **Webcam**, **RTSP Stream**, atau **File Video**), dibangun dengan pemisahan ketat antara UI (`PyQt`) dan business logic (`core/` + `models/`) menggunakan pola **MVP (Model–View–Presenter)**.

---

## Struktur Direktori

```text
ObjectRecognition/
├── main.py                         # Composition root / entry point aplikasi
├── requirements.txt                # Daftar dependensi + catatan CPU/GPU
├── README.md                       # Panduan instalasi, penggunaan, dan kustomisasi
├── config/
│   ├── __init__.py
│   └── settings.py                 # AppConfig, path data, threshold, kelas barang bawaan
├── models/
│   ├── __init__.py
│   └── entities.py                 # DTO murni: BoundingBox, DetectedObject, DetectedFace,
│                                   # TrackedPerson, DetectionEvent, KnownPerson, FrameResult
├── core/
│   ├── __init__.py
│   ├── interfaces.py               # Abstract base classes (BaseObjectDetector, BaseFaceRecognizer, dll.)
│   ├── yolo_detector.py            # Implementasi Ultralytics YOLO + MockObjectDetector
│   ├── face_recognizer.py          # InsightFaceRecognizer, OpenCVHaarFaceRecognizer (fallback), Mock
│   ├── face_matcher.py             # Pencocokan embedding cosine similarity (+ status "Unknown")
│   ├── tracker.py                  # PersonTracker berbasis IoU + centroid distance
│   ├── associator.py               # Asosiasi wajah & barang bawaan ke orang terdekat/overlap
│   ├── deduplicator.py             # Cooldown & deduplikasi log per orang + set barang
│   ├── storage.py                  # SQLiteEventRepository, SQLiteFaceRepository, DiskSnapshotStore, EventExporter
│   ├── enrollment_service.py       # Layanan registrasi/hapus wajah & sinkronisasi gallery
│   ├── annotator.py                # Overlay bounding box, label, relasi barang-orang, FPS
│   └── pipeline.py                 # RecognitionPipeline orkestrasi per-frame
├── workers/
│   ├── __init__.py
│   └── video_worker.py             # QThread VideoInferenceWorker (capture + inferensi di background)
├── ui/
│   ├── __init__.py
│   ├── qt_compat.py                # Kompatibilitas PyQt6 / PyQt5
│   ├── main_window.py              # QMainWindow (pure View, tanpa logika CV/DB)
│   ├── video_widget.py             # Preview video live + FPS counter
│   ├── control_panel.py            # Pilih sumber, Start/Stop, threshold, Enroll, Filter & Export
│   ├── event_history_widget.py     # Tabel riwayat kejadian real-time + preview snapshot
│   ├── enroll_dialog.py            # Dialog tambah wajah baru (live frame / file foto)
│   └── presenter.py                # MainPresenter (MVP) penghubung Signals/Slots <-> Core & Worker
└── tests/
    ├── __init__.py
    ├── test_tracker_and_associator.py
    ├── test_deduplicator.py
    ├── test_face_matcher.py
    ├── test_storage_and_export.py
    └── test_pipeline.py
```

---

## Instalasi

Disarankan menggunakan virtual environment (`venv`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Catatan CPU vs GPU (NVIDIA CUDA)

- **Mode CPU (default):** `pip install -r requirements.txt` sudah cukup. Untuk akurasi pengenalan wajah lebih tinggi di CPU, tambahkan:
  ```powershell
  pip install insightface onnxruntime
  ```
- **Mode GPU (NVIDIA CUDA):**
  1. Pasang PyTorch versi CUDA agar YOLOv8 berjalan di GPU:
     ```powershell
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
     ```
  2. Pasang InsightFace + ONNX Runtime GPU:
     ```powershell
     pip install insightface onnxruntime-gpu
     ```
  3. Ubah `object_device="cuda:0"` di `config/settings.py` (atau biarkan `"auto"`).

---

## Cara Menjalankan Aplikasi

```powershell
python main.py
```

1. Pilih sumber video di panel kanan: **Kamera (Webcam)** (index `0`), **RTSP Stream** (`rtsp://...`), atau **File Video** (`.mp4`/`.avi`).
2. Tekan **Start** untuk memulai deteksi real-time.
3. Atur slider **Confidence Barang/Orang** dan **Threshold Kemiripan Wajah** secara langsung saat stream berjalan.
4. Klik baris pada tabel **Riwayat Kejadian** untuk melihat preview snapshot kejadian tersebut.
5. Gunakan kotak pencarian / centang **"Tampilkan hanya 'Unknown'"** untuk memfilter log, lalu klik **Export CSV** atau **Export JSON** untuk menyimpan laporan.

---

## Cara Mendaftarkan Wajah Baru (Enrollment)

1. Klik tombol **+ Enroll / Tambah Wajah Baru** di panel kontrol.
2. Masukkan **Nama Orang**.
3. Pilih salah satu metode:
   - **Gunakan frame kamera live saat ini** (aktif saat stream sedang berjalan — pastikan wajah terlihat jelas di kamera).
   - **Pilih file foto dari komputer** (`.jpg` / `.png`).
4. Klik **Simpan Wajah**. Embedding wajah akan disimpan ke SQLite (`data/events.db`), foto referensi ke `data/faces/`, dan gallery pengenalan langsung diperbarui tanpa perlu restart aplikasi.

---

## Cara Mengganti Model (Swappable Architecture)

Semua model diisolasi di balik abstract interface di `core/interfaces.py`:

### 1. Mengganti Model Deteksi Barang (`BaseObjectDetector`)
- Untuk mengganti bobot YOLO (misal ke model custom atau `yolov8s.pt`): cukup ubah `object_model_name` pada `AppConfig` di `config/settings.py`.
- Untuk mengganti framework (misalnya ONNX Runtime, RT-DETR, atau OpenVINO): buat kelas baru yang mewarisi `BaseObjectDetector` dan implementasikan `detect(self, frame, conf_threshold) -> List[DetectedObject]`, lalu injeksikan di `build_application()` pada `main.py`.

### 2. Mengganti Model Pengenalan Wajah (`BaseFaceRecognizer`)
- Secara default (`face_backend="auto"`), sistem otomatis memakai `InsightFaceRecognizer` jika paket `insightface` terpasang, atau fallback ke `OpenCVHaarFaceRecognizer`.
- Untuk mengganti backend (misal `face_recognition`/dlib atau FaceNet): buat kelas turunan `BaseFaceRecognizer` dengan implementasi `detect_and_extract()` dan `extract_embedding_from_image()`, lalu pasang di `main.py`.

---

## Menjalankan Unit Test (Tanpa Dependensi GUI)

Unit test menguji seluruh logika inti (tracking, asosiasi barang-orang, cooldown/deduplikasi, pencocokan wajah, SQLite, export CSV/JSON, dan pipeline) tanpa memerlukan PyQt maupun kamera:

```powershell
python -m unittest discover -s tests -v
```

atau dengan `pytest`:

```powershell
pytest -v
```
