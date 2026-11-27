# Deteksi Barang Terlarang pada Citra X-Ray Bagasi

Proyek Forum Group Discussion (FGD) 2026: deteksi barang terlarang (pistol, pisau, tang, gunting, kunci pas) pada citra
X-Ray bagasi dengan **YOLO26n**, mengikuti alur **CRISP-DM** dari Data Understanding sampai Deployment.

**Aplikasi online:** https://deteksi-xray-fgd.streamlit.app

| Isi | Lokasi |
| --- | --- |
| Notebook presentasi (Data Understanding → Evaluation) | [`presentasi/FGD_Deteksi_Barang_Terlarang_XRay.ipynb`](presentasi/FGD_Deteksi_Barang_Terlarang_XRay.ipynb) |
| Cara deployment dan aplikasi Streamlit | [`presentasi/deployment/`](presentasi/deployment/README.md) |
| Grafik, tabel, ringkasan, naskah, dan glosarium | [`presentasi/`](presentasi/README.md) |

**Hasil utama (seed 0):** model akhir mencapai **mAP@50 0,884** di test SIXray dan menandai 83,5% barang terlarang pada
ambang 0,25. Di OPIXray, resep terpilih (resolusi 960 + oklusi sintetis) hanya melewatkan 173 dari 1.780 barang.

**Catatan:** aplikasi ini adalah alat bantu keputusan, bukan pengganti petugas. Repo ini hanya berisi bahan presentasi
dan aplikasi; dataset tidak diunggah.

**Data:** SIXray (Miao dkk., CVPR 2019; hanya untuk keperluan akademik) dengan anotasi kotak Roboflow Universe
`laurettaio/sixraytraining` (CC BY 4.0), dan OPIXray (Wei dkk., ACM MM 2020).
