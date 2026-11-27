# Ringkasan Satu Halaman: Deteksi Barang Terlarang pada Citra X-Ray Bagasi

**Masalah.** Petugas X-Ray menilai ratusan tas setiap hari. Isi tas bertumpuk dalam satu gambar 2D, sehingga barang
berbahaya bisa **tertutup** barang lain (oklusi) dan terlewat.

**Tujuan.** Membuat model deteksi otomatis berbasis **YOLO26** sebagai **alat bantu** petugas: model menandai barang
terlarang dengan kotak dan menyebut jenisnya, lalu menyajikannya lewat aplikasi Streamlit.

**Metode.** CRISP-DM dengan dua jalur data:

| Jalur | Dataset | Tugas |
| --- | --- | --- |
| A (eksperimen) | **OPIXray**: 8.885 gambar, 5 jenis pisau/gunting, test dibagi tingkat oklusi OL1/OL2/OL3 | Menguji 4 resep secara bertahap, lalu memilih **model A** dengan kriteria yang dikunci sebelum test dibuka |
| B (model akhir) | **SIXray**: 8.290 gambar berkotak (anotasi Roboflow) + 8.292 tas bersih hasil penyaringan | Melatih ulang resep model A dari bobot COCO untuk aplikasi |

Percobaan di OPIXray (setiap langkah hanya menambah satu perubahan): **E0** YOLO26n 640 → **E1** resolusi 960 →
**E2** + oklusi sintetis → **E3** + atensi *prior material* (model usulan). RT-DETR dan seed 1–2 dijadwalkan di Kaggle.

**Hasil utama (seed 0)**

| | E0 | E1 | **E2 = model A** | E3 |
| --- | --- | --- | --- | --- |
| mAP@50 test OPIXray | 0,873 | 0,902 | **0,905** | 0,897 |
| Barang lolos dari 1.780 | 249 | 195 | **173** | 210 |
| Recall OL3 (tertutup berat) | 0,814 | 0,831 | **0,844** | 0,821 |
| FPS (model saja, RTX 5060) | 136 | 125 | 134 | 114 |

**Model akhir di SIXray:** mAP@50 **0,884**, mAP@50:95 0,629, 83,5% barang ditandai, 33 dari 827 tas berbahaya tanpa
kotak (4,0%), dan **0 dari 827 tas bersih** membunyikan alarm (sebelum tas bersih dipakai latihan: 12,6%).

**Jawaban pertanyaan penelitian (sementara)**

| RQ | Jawaban |
| --- | --- |
| RQ1: YOLO26 mampu mendeteksi? | **Ya.** Model A melewatkan 173 dari 1.780 barang, lebih sedikit dari YOLO11n di jurnal (201) |
| RQ2: Atensi membantu per tingkat oklusi? | **Belum terlihat.** E3 lebih rendah dari E2 di semua tingkat oklusi pada recall tetap; menunggu 3 seed |
| RQ3: Sepadan dengan komputasinya? | **Tidak, pada seed 0.** Akurasi sedikit turun, FPS turun 9% |
| RQ4: Dibanding RT-DETR? | **Belum bisa dijawab**: RT-DETR dilatih di Kaggle |

**Temuan yang paling berguna**

1. **Resolusi 960** paling banyak mengurangi barang yang lolos (−54), karena benda di OPIXray kecil.
2. **Oklusi sintetis berbasis perkalian** mengurangi barang lolos (−22) sekaligus alarm palsu (−53) tanpa biaya komputasi.
3. **Tas bersih yang sudah disaring** menghapus hampir semua alarm palsu pada tas bersih.

**Keterbatasan utama:** satu seed; selisih model A dengan E1 hanya 4 kotak di OL3; audit SIXray 83% (syarat 90%); angka
0% alarm palsu kemungkinan optimistis; OPIXray bersifat sintetis.

**Deployment:** aplikasi Streamlit dengan satu model, *preprocessing* yang dibekukan, dan slider ambang. Aplikasi online:
https://deteksi-xray-fgd.streamlit.app
