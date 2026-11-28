# Deployment E3: Pemindai Bagasi E3 (Streamlit)

> **Tujuan (Flow FGD Tahap 5):** menyajikan model uji **E3** (YOLO26n + oklusi sintetis + atensi prior material,
> dilatih di SIXray) sebagai aplikasi yang bisa dipakai orang lain, dengan tampilan yang **berbeda** dari aplikasi
> model A.

## Model yang terpasang

Bobot **E3 seed 0** (epoch 97, dipilih dari VAL). Test SIXray dibuka sekali di akhir.

| Test SIXray (1.654 citra: 827 tas berbahaya + 827 tas bersih) | E2 (model A) seed 0 | **E3 seed 0** |
| --- | --- | --- |
| mAP@50 | 0,884 | **0,886** |
| mAP@50:95 | **0,629** | 0,624 |
| Barang ditandai (recall, conf 0,25) | 83,4% | **84,5%** |
| Barang lolos (dari 1.555) | 258 | **241** |
| Tas berbahaya tanpa alarm (dari 827) | 33 | **27** |
| Tas bersih beralarm (dari 827) | **0** | 2 |
| FPS model saja (GPU laptop RTX 5060) | **135** | 113 |

Selisih E3 vs E2 belum signifikan (uji McNemar per barang p = 0,16). Seed 1–2 masih dilatih; bila salah satunya lebih
baik di VAL, bobot di folder ini diganti (bagian 5, "Memperbarui aplikasi"). Uji D6 (`uji_aplikasi.py`): putusan 12/12
benar, jenis barang 11/12 tepat, median 102 ms per citra di CPU laptop.

![Tab Pemeriksaan: putusan TAHAN, kartu temuan per barang, pilihan tampilan Deteksi / Peta material / Atensi E3](tangkapan_layar/e3_pemeriksaan.jpg)

Tangkapan layar lain: [Cara kerja E3](tangkapan_layar/e3_cara_kerja.jpg) (termasuk temuan atensi setelah training) ·
[Kinerja model](tangkapan_layar/e3_kinerja.jpg).

## 1. Apa yang berbeda dari aplikasi model A

| Aplikasi model A (`presentasi/deployment`) | Aplikasi E3 (folder ini) |
| --- | --- |
| Satu halaman, pengaturan di sidebar | Konsol pemindai dengan **4 tab**, tanpa sidebar |
| Status "ADA BARANG TERLARANG" / "Tidak terdeteksi" | **Putusan TAHAN / LOLOS** bergaya pos pemeriksaan, lampu alarm berdenyut |
| Tabel deteksi | **Kartu temuan** per barang (ikon, warna per kelas, batang confidence, letak kotak) |
| Satu gambar sekali periksa | Tab **Antrean bagasi**: banyak citra sekaligus, ringkasan ditahan/lolos, laporan CSV |
| — | Tampilan khas E3: **🧪 Peta material** (apa yang dilihat "kacamata berwarna") dan **🔥 Atensi E3** (peta atensi P3/P4 pada skala mutlak 0–1, nilai γ, faktor skala channel) |
| Info model di sidebar | Tab **Cara kerja E3** (alur, rumus, peta langsung) dan **Kinerja model** (hasil test, per kelas, E3 vs E2) |

## 2. Alur di dalam aplikasi

```text
citra unggahan ──► baca & cek rusak ──► aturan BEKU (stretch 640×640 → potong margin putih)   [sama dengan DP B5]
                                                │
                     koordinat dikembalikan ◄── E3, imgsz 960, deteksi sekali pada conf 0,05
                     ke citra asli                 lalu disaring sesuai slider (default 0,25)
                                │
     ┌──────────────┬───────────┴──────────┬────────────────────┬──────────────────────┐
  putusan        citra berkotak       kartu temuan         peta material        peta atensi P3/P4
 TAHAN/LOLOS    (bisa diunduh)     + CSV (bisa diunduh)   (4 prior dari warna)   (forward tambahan)
```

## 3. Isi folder

| File | Isi |
| --- | --- |
| `app.py` | Aplikasi Streamlit (UI konsol pemindai, CSS sendiri) |
| `e3_inferensi.py` | Preprocessing beku, deteksi, gambar hasil, peta material, peta atensi |
| `e3lib/` | Salinan minimal `material_prior.py` + `preprocess.py`. **Wajib ada dengan nama ini**: bobot E3 menyimpan nama kelas `e3lib.material_prior.MaterialPriorDetectionModel` |
| `weights/model_E3_sixray.pt` | Bobot E3 terbaik (dipilih dari VAL), tanpa path laptop di metadata |
| `weights/info_model.json` | Resep + hasil test (dipakai tab Kinerja) |
| `preprocessing_beku.json` | Aturan preprocessing beku (sidik jari `2835b76ae37c0e2e`, sama dengan model A) |
| `contoh_gambar/` | 12 citra mentah dari **test** SIXray: 8 tas berbahaya (semua kelas, termasuk tas multi-barang) + 4 tas bersih |
| `requirements.txt` | Versi dipin (PyTorch CPU, `ultralytics-opencv-headless`), sama dengan aplikasi model A yang sudah berjalan di Cloud |
| `uji_aplikasi.py` | Uji D6: 12 citra lewat jalur aplikasi + uji aplikasi tanpa browser (AppTest) |
| `tangkapan_layar/` | Tangkapan layar ringkas (JPG) untuk README; PNG penuh tema gelap/terang hanya disimpan di laptop (`.gitignore`) |

## 4. Menjalankan di laptop (cadangan saat presentasi)

**Python proyek yang sudah ada** (sudah berisi Ultralytics dan PyTorch, otomatis memakai GPU bila ada):

```bash
cd E3modeling/deployment
streamlit run app.py                 # buka http://localhost:8501
python uji_aplikasi.py               # uji D6 sebelum presentasi
```

**Laptop lain tanpa GPU** (Python 3.12):

```bash
cd E3modeling/deployment
python -m venv .venv
.venv\Scripts\activate               # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt      # PyTorch versi CPU, ±700 MB
streamlit run app.py
```

## 5. Deploy ke Streamlit Community Cloud

Streamlit Community Cloud membaca aplikasi langsung dari repo GitHub dan memperbaruinya otomatis setiap kali repo
berubah. Aplikasi model A sudah berjalan dari repo `BiooDev-bot/FGD` (branch `main`), jadi E3 cukup ditambahkan ke repo
yang sama sebagai **aplikasi kedua**.

1. Unggah folder `E3modeling/deployment/` ke repo `BiooDev-bot/FGD` branch `main` (jalurnya tetap
   `E3modeling/deployment/...`). Folder `data/` dan `bobot_pralatih/` **tidak** perlu ikut (sudah diabaikan `.gitignore`).
2. Buka [share.streamlit.io](https://share.streamlit.io) → **Create app** → **Deploy a public app from GitHub**:

   | Isian | Nilai |
   | --- | --- |
   | Repository | `BiooDev-bot/FGD` |
   | Branch | `main` |
   | Main file path | `E3modeling/deployment/app.py` |
   | App URL | misalnya `deteksi-xray-e3` |
   | Advanced settings → Python version | **3.12** (sama dengan lingkungan training) |

3. Klik **Deploy**. Pemasangan pertama ±3–5 menit (mengunduh PyTorch CPU dan Ultralytics). Pemindaian pertama ±10–20
   detik karena model dimuat; berikutnya ±0,3–1 detik per citra di CPU server.

**Mengapa file pendukungnya seperti ini:**

- `requirements.txt` dibaca dari folder yang sama dengan `app.py`, jadi tidak bentrok dengan aplikasi model A.
- Di Community Cloud hanya `.streamlit/config.toml` di **root repo** yang dibaca (dipakai bersama aplikasi model A; isinya
  batas unggahan 10 MB). Karena itu seluruh tampilan khas E3 dibuat dengan CSS di `app.py` dan tetap terbaca baik pada
  tema terang maupun gelap. `.streamlit/config.toml` di folder ini hanya untuk menjalankan lokal.
- `ultralytics-opencv-headless` memakai OpenCV tanpa `libGL`, penyebab error paling umum di Streamlit Cloud, sehingga
  `packages.txt` tidak diperlukan.

**Memperbarui aplikasi:** ubah file di folder ini lalu *push* ke `main`. Bila bobot E3 diganti (misalnya seed lain),
salin `best.pt` baru ke `weights/model_E3_sixray.pt` dan perbarui `weights/info_model.json` (notebook bagian 4 menulis
`hasil/4_evaluation/rekap_E3.json` yang isinya dipakai file ini).

## 6. Keterbatasan

- Baru seed 0 yang dievaluasi; seed 1–2 menyusul. Selisih E3 vs E2 di test belum signifikan secara statistik.
- Peta atensi spasial hampir rata (≈ 1): pada model ini atensi bekerja per channel dan belum menyorot lokasi logam.
  Tab **Cara kerja E3** menampilkan angka ukurnya.
- Gambar latih adalah ekspor Roboflow yang di-*stretch* ke 640×640; aplikasi menerapkan stretch yang sama.
- Audit 100 kotak: 83% kotak tepat (syarat 90%); sebagian kotak pistol kebesaran. Metrik utama SIXray = mAP@50.
- Tas bersih untuk latihan dan uji berasal dari sesi pemindaian yang sama, sehingga angka alarm palsu bisa terlalu optimistis.
- Citra dari mesin X-Ray lain (warna dan resolusi berbeda) bisa memberi hasil berbeda. Aplikasi ini **alat bantu
  keputusan, bukan pengganti petugas**.
