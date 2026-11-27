# Aplikasi Streamlit: Deteksi Barang Terlarang X-Ray

Folder ini berisi aplikasi demo yang **siap di-deploy**: satu model (model A), aturan *preprocessing* yang dibekukan,
dan contoh gambar. Panduan lengkap (lokal, Streamlit Community Cloud, Docker, dan pemecahan masalah) ada di
[`../README.md`](../README.md).

| File / folder | Isi |
| --- | --- |
| `app.py` | Antarmuka Streamlit: unggah gambar, slider ambang, status, tabel deteksi, gambar berkotak (D3–D5) |
| `inference.py` | Logika inti: *preprocessing* beku → prediksi → koordinat dikembalikan ke gambar asli |
| `preprocessing_beku.json` | Aturan *preprocessing* yang dibekukan saat Data Preparation (B5). **Jangan diedit** |
| `xray_common/` | Salinan modul `preprocess.py` (dan `material_prior.py`) dari `workflow/xray_common/` |
| `weights/model_A_sixray.pt` | Bobot model A: YOLO26n, resep E2, dilatih di SIXray, seed 0 (5,4 MB) |
| `weights/info_model.json` | Resep, kelas, imgsz, dan ringkasan hasil uji model |
| `contoh_gambar/` | 6 gambar berisi barang (`POS_`) dan 4 tas bersih (`NEG_`) dari test set SIXray |
| `uji_10_gambar.py` | Uji D6 tanpa browser: deteksi pada semua contoh gambar, hasil di `hasil_uji/` |
| `requirements.txt` | Versi dipin; PyTorch CPU + Ultralytics versi *headless* (cocok untuk Streamlit Cloud) |
| `.streamlit/config.toml` | Batas unggahan 10 MB |
| `Dockerfile` | Cadangan bila hosting cloud bermasalah |

Menjalankan di laptop (dari folder ini):

```bash
pip install -r requirements.txt    # lewati bila Python Anda sudah berisi streamlit + ultralytics
streamlit run app.py               # buka http://localhost:8501
python uji_10_gambar.py            # uji 10 contoh gambar tanpa browser
```
