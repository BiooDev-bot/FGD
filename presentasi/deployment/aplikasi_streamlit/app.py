"""Aplikasi demo Streamlit: deteksi barang terlarang pada citra X-Ray bagasi.

Flow FGD halaman 6 (Tahap 5):
- D3 Inferensi: kotak, kelas, confidence; slider confidence (default 0,25).
- D4 Tampilan: upload gambar, hasil bergambar, tabel deteksi, waktu inferensi;
     status 'ada barang terlarang' bila minimal satu deteksi di atas ambang.
- D5 Stabilitas: cache model, batas ukuran upload, tangani gambar rusak.

Jalankan di laptop:  streamlit run app.py
Versi online      :  Streamlit Community Cloud (lihat ../README.md)
"""
from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from inference import (ATURAN_DEFAULT, BOBOT_DEFAULT, NAMA_INDONESIA, apakah_grayscale, baca_gambar, deteksi,
                       gambar_hasil, muat_aturan, muat_info_model, muat_model)

BATAS_MB = 10
FOLDER_CONTOH = Path(__file__).resolve().parent / "contoh_gambar"

st.set_page_config(page_title="Deteksi Barang Terlarang X-Ray", page_icon="🧳", layout="wide")


@st.cache_resource(show_spinner="Memuat model (sekali saja)...")
def model_cache(path: str):
    return muat_model(Path(path))


@st.cache_data
def aturan_cache(path: str):
    return muat_aturan(Path(path))


def label_contoh(nama: str) -> str:
    if nama.startswith("POS_"):
        return f"{nama}  (berisi barang terlarang)"
    if nama.startswith("NEG_"):
        return f"{nama}  (tas bersih)"
    return nama


info = muat_info_model(BOBOT_DEFAULT)
uji = info.get("uji_test_sixray", {})

st.title("Deteksi Barang Terlarang pada Citra X-Ray Bagasi")
st.caption("Alat bantu keputusan petugas, **bukan pengganti petugas**. Model: YOLO26n (model A) yang dilatih di "
           "dataset SIXray. Unggah citra X-Ray tas, lalu model menandai pistol, pisau, tang, gunting, dan kunci pas.")

with st.sidebar:
    st.header("Pengaturan")
    conf = st.slider("Ambang confidence", min_value=0.05, max_value=0.95, value=0.25, step=0.05,
                     help="Deteksi dengan confidence di bawah ambang ini disembunyikan. Default 0,25 sama dengan "
                          "ambang evaluasi. Menaikkan ambang mengurangi alarm palsu, tetapi menambah barang yang lolos.")
    st.divider()
    st.subheader("Tentang model")
    if info:
        resep = info.get("resep", {})
        st.markdown(f"- Resep: **{resep.get('exp', '-')}** (YOLO26n + oklusi sintetis), imgsz {info.get('imgsz', 640)}\n"
                    f"- Kelas: " + ", ".join(f"{NAMA_INDONESIA.get(k, k)} ({k})" for k in info.get("kelas", [])))
    if uji:
        koma = lambda x, d: f"{x:.{d}f}".replace(".", ",")  # noqa: E731  (desimal gaya Indonesia)
        st.markdown("**Hasil di test SIXray** (seed 0):")
        st.markdown(f"- mAP@50: **{koma(uji['mAP50'], 3)}** · mAP@50:95: **{koma(uji['mAP50_95'], 3)}**\n"
                    f"- Barang ditemukan (conf 0,25): **{koma(uji['recall_tetap'] * 100, 1)}%**\n"
                    f"- Tas berbahaya tanpa kotak: {uji['tas_berbahaya_tanpa_kotak']}\n"
                    f"- Tas bersih beralarm: {uji['tas_bersih_beralarm']}")
    st.caption(f"Batas ukuran unggahan: {BATAS_MB} MB. Server gratis hanya memakai CPU, jadi satu gambar "
               "butuh sekitar 0,2–1 detik.")

if not BOBOT_DEFAULT.exists():
    st.error("Bobot model A tidak ditemukan di folder weights/.")
    st.stop()

model = model_cache(str(BOBOT_DEFAULT))
aturan = aturan_cache(str(ATURAN_DEFAULT))
imgsz = int(info.get("imgsz", 640))

kolom_kiri, kolom_kanan = st.columns([1, 1.25])
with kolom_kiri:
    unggah = st.file_uploader("Unggah citra X-Ray (JPG/PNG)", type=["jpg", "jpeg", "png", "bmp"])
    contoh = sorted(p.name for p in FOLDER_CONTOH.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) \
        if FOLDER_CONTOH.exists() else []
    pilih = st.selectbox("...atau pilih contoh gambar dari test set SIXray", ["(tidak ada)"] + contoh,
                         format_func=lambda n: n if n == "(tidak ada)" else label_contoh(n))

data, nama = None, None
if unggah is not None:
    if unggah.size > BATAS_MB * 1024 * 1024:
        st.error(f"Ukuran file {unggah.size / 1e6:.1f} MB melebihi batas {BATAS_MB} MB.")
        st.stop()
    data, nama = unggah.getvalue(), unggah.name
elif pilih != "(tidak ada)":
    data, nama = (FOLDER_CONTOH / pilih).read_bytes(), pilih

if data is None:
    with kolom_kiri:
        st.info("Unggah gambar atau pilih contoh untuk memulai.")
    with kolom_kanan:
        with st.expander("Cara membaca hasil", expanded=True):
            st.markdown(
                "- **Kotak berwarna** menandai letak barang, dengan nama barang dan *confidence* (0–1).\n"
                "- Status **ADA BARANG TERLARANG** muncul bila minimal satu kotak berada di atas ambang.\n"
                "- Status **Tidak terdeteksi** berarti tidak ada kotak di atas ambang. Ini **bukan jaminan** tas aman: "
                "di test SIXray, sekitar 4% tas berbahaya tidak mendapat satu kotak pun.")
    st.stop()

try:
    img = baca_gambar(data)
except ValueError as e:
    st.error(f"Gambar rusak: {e}")
    st.stop()

hasil = deteksi(model, img, aturan, conf=conf, imgsz=imgsz)
gambar_rgb = cv2.cvtColor(gambar_hasil(img, hasil), cv2.COLOR_BGR2RGB)

with kolom_kiri:
    if apakah_grayscale(img):
        st.warning("Gambar ini tampak hitam-putih. Model dilatih pada citra X-Ray **berwarna** (pseudo-color), "
                   "sehingga hasil pada gambar hitam-putih kurang bisa dipercaya.")
    if hasil["ada_barang_terlarang"]:
        st.error(f"⚠️ **ADA BARANG TERLARANG**: {len(hasil['deteksi'])} deteksi di atas ambang {conf:.2f}")
    else:
        st.success(f"Tidak terdeteksi barang terlarang di atas ambang {conf:.2f}")
    st.metric("Waktu inferensi", f"{hasil['waktu_inferensi_ms']:.0f} ms")
    if hasil["deteksi"]:
        tabel = pd.DataFrame(hasil["deteksi"])
        tabel.insert(0, "barang", tabel["kelas"].map(lambda k: f"{NAMA_INDONESIA.get(k, k)} ({k})"))
        st.dataframe(tabel.drop(columns="kelas"), width="stretch", hide_index=True)
    ok, png = cv2.imencode(".png", cv2.cvtColor(gambar_rgb, cv2.COLOR_RGB2BGR))
    if ok:
        st.download_button("Unduh gambar hasil", data=png.tobytes(), file_name=f"hasil_{Path(nama).stem}.png",
                           mime="image/png")
with kolom_kanan:
    st.image(gambar_rgb, caption=nama, width="stretch")

with st.expander("Keterbatasan yang perlu diketahui"):
    st.markdown(
        "- Model dilatih pada citra SIXray (pemindai stasiun kereta). Citra dari mesin X-Ray lain bisa memberi hasil "
        "berbeda.\n"
        "- Gambar latih adalah ekspor Roboflow yang di-*stretch* ke 640×640, sehingga aplikasi menerapkan stretch yang "
        "sama sebelum deteksi.\n"
        "- Angka 0 alarm palsu pada tas bersih kemungkinan terlalu optimistis: tas bersih untuk latihan dan untuk uji "
        "berasal dari sesi pemindaian yang sama.\n"
        "- Hasil berasal dari satu kali training (seed 0). Hasil seed lain bisa sedikit berbeda.")
st.caption("Data: SIXray (Miao dkk., CVPR 2019; hanya untuk keperluan akademik) dengan anotasi kotak dari Roboflow "
           "Universe `laurettaio/sixraytraining` (CC BY 4.0). Proyek Forum Group Discussion (FGD), 2026.")
