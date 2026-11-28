"""Aplikasi demo Streamlit: deteksi barang terlarang pada citra X-Ray bagasi.

Tampilan gelap dengan dinding poster miring (revisi UI), diterapkan dengan cara yang lebih aman:
- Dinding poster dan bayangan gelapnya digambar sebagai LATAR BELAKANG container aplikasi (satu gambar SVG di CSS),
  bukan puluhan <div> "position: fixed" di atas konten. Latar tidak bisa menutupi konten atau menghalangi klik.
- Selektor CSS memakai atribut data-testid; versi Streamlit dipin di requirements.txt sehingga struktur halaman tetap.
- Warna dasar (tema gelap, merah) diatur di .streamlit/config.toml di folder ini. Streamlit membacanya sebagai config
  tingkat skrip, sehingga aplikasi lain di repo yang sama tidak ikut berubah.

Flow FGD halaman 6 (Tahap 5): D3 inferensi + slider confidence (default 0,25); D4 tampilan, tabel, waktu inferensi,
status "ada barang terlarang"; D5 cache model, batas ukuran unggahan, gambar rusak.
Jalankan di laptop: streamlit run app.py
"""
from __future__ import annotations

import base64
import colorsys
import math
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from inference import (ATURAN_DEFAULT, BOBOT_DEFAULT, NAMA_INDONESIA, apakah_grayscale, baca_gambar, deteksi,
                       gambar_hasil, muat_aturan, muat_info_model, muat_model)

BATAS_MB = 10
FOLDER_CONTOH = Path(__file__).resolve().parent / "contoh_gambar"

st.set_page_config(page_title="Deteksi Barang Terlarang – X-Ray Bagasi", page_icon="🧳", layout="wide")


def _hex_hsl(hue: float, sat: float, light: float) -> str:
    r, g, b = colorsys.hls_to_rgb((hue % 360) / 360, light, sat)
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


@st.cache_data
def latar_poster() -> str:
    """Dinding 60 poster miring sebagai data-URI SVG (dihitung sekali).

    Geometri sama dengan grid CSS revisi UI pada layar acuan 1536x864: kotak grid melebar 15% ke kiri-kanan dan 25% ke
    atas-bawah, 10 kolom dengan jarak 16 px, rasio poster 2:3, diputar -13 derajat di titik tengah layar, opasitas 0,45.
    Kanvas dibuat persegi agar layar yang lebih tinggi tetap tertutup.
    """
    lebar, tinggi, jarak = 1536, 864, 16
    kiri, atas = -0.15 * lebar, -0.25 * tinggi
    tw = (1.3 * lebar - 9 * jarak) / 10
    th = 1.5 * tw
    nama = ["PISTOL", "PISAU", "TANG", "GUNTING", "KUNCI PAS"]
    hue_dasar = [200, 15, 170, 260, 40]
    # gradien CSS "160deg": garis gradien lewat titik tengah poster, panjangnya mengikuti aturan CSS
    dx, dy = math.sin(math.radians(160)), -math.cos(math.radians(160))
    panjang = abs(tw * dx) + abs(th * dy)
    x1, y1 = tw / 2 - dx * panjang / 2, th / 2 - dy * panjang / 2
    x2, y2 = tw / 2 + dx * panjang / 2, th / 2 + dy * panjang / 2
    gradien, poster = [], []
    for i in range(60):
        baris, kolom = divmod(i, 10)
        hue = hue_dasar[i % 5] + (i * 7) % 30
        gradien.append(
            f'<linearGradient id="g{i}" gradientUnits="userSpaceOnUse" x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" '
            f'y2="{y2:.2f}"><stop offset="0" stop-color="{_hex_hsl(hue, .55, .26)}"/>'
            f'<stop offset="1" stop-color="{_hex_hsl(hue + 30, .40, .10)}"/></linearGradient>')
        x, y = kiri + kolom * (tw + jarak), atas + baris * (th + jarak)
        poster.append(f'<g transform="translate({x:.2f} {y:.2f})"><rect width="{tw:.2f}" height="{th:.2f}" rx="10" '
                      f'fill="url(#g{i})"/><text x="10" y="{th - 12.26:.2f}">{nama[i % 5]}</text></g>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{lebar}" height="{lebar}" '
           f'viewBox="0 {tinggi / 2 - lebar / 2:.0f} {lebar} {lebar}">'
           '<style>text{font:italic 900 15px Georgia,serif;letter-spacing:1px;fill:#fff;fill-opacity:.3}</style>'
           f'<defs>{"".join(gradien)}</defs>'
           f'<g opacity="0.45" transform="rotate(-13 {lebar / 2} {tinggi / 2})">{"".join(poster)}</g></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {
  --red: #e50914;
  --red2: #c11119;
  --line: rgba(128,128,128,.5);
  --mute: #b3b3b3;
  --sb: #161616;
}

/* Dasar halaman: hitam, teks putih, font Inter */
html, body, [data-testid="stAppViewContainer"], .stApp {
  background-color: #000000 !important;
  color: #ffffff !important;
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
}

/* Dinding poster + bayangan gelap sebagai LATAR container aplikasi: selalu di belakang konten */
[data-testid="stAppViewContainer"] {
  background-image:
    linear-gradient(rgba(0,0,0,.88), rgba(0,0,0,.65) 45%, rgba(0,0,0,.95)),
    radial-gradient(ellipse at center, rgba(0,0,0,.3), rgba(0,0,0,.8)),
    url("__LATAR__") !important;
  background-size: 100% 100%, 100% 100%, 100% auto !important;
  background-position: center center !important;
  background-repeat: no-repeat !important;
  background-attachment: fixed !important;
}

/* Header bawaan transparan, menu utama disembunyikan */
[data-testid="stHeader"] {
  background: transparent !important;
  height: 0px !important;
}
#MainMenu, [data-testid="stMainMenu"] {
  display: none !important;
  visibility: hidden !important;
}

/* Header aplikasi */
.xr-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 5px 0 20px;
  width: 100%;
}
.xr-logo {
  color: var(--red) !important;
  font-weight: 900;
  font-size: 32px;
  letter-spacing: 1px;
  text-decoration: none !important;
  line-height: 1;
}
.xr-btn {
  font: inherit;
  font-weight: 600;
  font-size: 15px;
  color: #fff !important;
  border-radius: 4px;
  padding: 7px 16px;
  background: var(--red);
  border: 0;
  text-decoration: none !important;
  display: inline-block;
  cursor: pointer;
}
.xr-btn:hover {
  background: var(--red2);
}

/* Status */
.pill {
  display: block;
  font-weight: 700;
  border-radius: 6px;
  padding: 12px 16px;
  margin: 14px 0;
  font-size: 15px;
  line-height: 1.4;
}
.pill.bad {
  background: #3b1115;
  color: #ff999f;
  border: 1px solid #7a0c12;
}
.pill.ok {
  background: #112b18;
  color: #a3e6b5;
  border: 1px solid #165b27;
}

/* Gambar hasil */
[data-testid="stImage"] {
  display: flex !important;
  flex-direction: column !important;
  align-items: center !important;
}
[data-testid="stImage"] img {
  border-radius: 8px !important;
  border: 1px solid rgba(255, 255, 255, 0.12) !important;
  background: #0a0a0a !important;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.6) !important;
  max-height: 510px !important;
  width: auto !important;
  max-width: 100% !important;
  object-fit: contain !important;
}

/* Kotak unggah dan kotak pilihan */
[data-testid="stFileUploader"] section {
  background: rgba(22,22,22,.75) !important;
  border: 1px solid var(--line) !important;
  border-radius: 6px !important;
}
[data-testid="stSelectbox"] div:has(> input[role="combobox"]) {
  background: rgba(22,22,22,.75) !important;
  border: 1px solid var(--line) !important;
  border-radius: 6px !important;
  color: #fff !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: var(--sb) !important;
  border-right: 1px solid #262626 !important;
}
[data-testid="stSidebar"] h2 {
  font-size: 22px !important;
  margin: 10px 0 16px !important;
  font-weight: 700 !important;
}
[data-testid="stSidebar"] hr {
  border: 0 !important;
  border-top: 1px solid #333 !important;
  margin: 22px 0 !important;
}
[data-testid="stSidebar"] ul {
  padding-left: 20px !important;
  margin: 8px 0 !important;
}
[data-testid="stSidebar"] li {
  font-size: 14.5px !important;
  line-height: 1.55 !important;
  margin-bottom: 6px !important;
}

/* Tombol unduh */
[data-testid="stDownloadButton"] > button {
  background: var(--red) !important;
  color: #fff !important;
  border: 0 !important;
  border-radius: 4px !important;
  font-weight: 700 !important;
  padding: 8px 18px !important;
}
[data-testid="stDownloadButton"] > button:hover {
  background: var(--red2) !important;
}

/* Sama dengan tampilan revisi: bingkai expander dan scrollbar area utama hampir tidak terlihat */
[data-testid="stExpander"] details {
  border-color: transparent !important;
}
[data-testid="stExpanderDetails"] {
  border-top-color: transparent !important;
}
[data-testid="stMain"], [data-testid="stMain"]:hover {
  scrollbar-color: rgba(255,255,255,.03) transparent !important;
}

/* Kartu panduan */
.cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 16px;
  margin-top: 14px;
}
.card {
  background: linear-gradient(160deg, #2a0a0d, #141414);
  border-radius: 8px;
  padding: 18px;
  border: 1px solid rgba(255, 255, 255, 0.08);
}
.card p {
  margin: 0;
  color: #ddd;
  font-size: 14.5px;
  line-height: 1.5;
}
</style>
"""
st.markdown(CSS.replace("__LATAR__", latar_poster()), unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat model (sekali saja)...")
def model_cache(path: str):
    return muat_model(Path(path))


@st.cache_data
def aturan_cache(path: str):
    return muat_aturan(Path(path))


def label_contoh(nama: str) -> str:
    if nama.startswith("POS_"):
        return f"{nama} (berisi barang terlarang)"
    if nama.startswith("NEG_"):
        return f"{nama} (tas bersih)"
    return nama


info = muat_info_model(BOBOT_DEFAULT)
uji = info.get("uji_test_sixray", {})

# Header aplikasi
st.markdown("""
<header class="xr-header">
  <a class="xr-logo" href="#">X-RAY</a>
  <div class="xr-nav">
    <a class="xr-btn" href="#panduan">Panduan</a>
  </div>
</header>
""", unsafe_allow_html=True)

# Sidebar: pengaturan dan informasi model
with st.sidebar:
    st.markdown("<h2>Pengaturan</h2>", unsafe_allow_html=True)
    st.markdown("""
    <div style="display:flex;justify-content:space-between;font-size:15px;margin-bottom:2px;">
      <span>Ambang confidence</span><span title="Deteksi dengan confidence di bawah ambang ini disembunyikan. Default 0,25 sama dengan ambang evaluasi. Menaikkan ambang mengurangi alarm palsu, tetapi menambah barang yang lolos.">ⓘ</span>
    </div>
    """, unsafe_allow_html=True)

    conf = st.slider("Ambang confidence", min_value=0.05, max_value=0.95, value=0.25, step=0.05,
                     label_visibility="collapsed")
    st.markdown(f'<div style="color:#ff4b4b;font-size:14px;margin:-10px 0 2px;font-weight:700;">{conf:.2f}</div>',
                unsafe_allow_html=True)
    st.markdown("""
    <div style="display:flex;justify-content:space-between;color:#b3b3b3;font-size:13px;margin-bottom:15px;">
      <span>0.05</span><span>0.95</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<h2>Tentang model</h2>", unsafe_allow_html=True)
    if info:
        resep = info.get("resep", {})
        st.markdown(
            f"<ul>"
            f"<li>Resep: {resep.get('exp', '-')} (YOLO26n + oklusi sintetis), imgsz {info.get('imgsz', 640)}</li>"
            f"<li>Kelas: " + ", ".join(f"{NAMA_INDONESIA.get(k, k)} ({k})" for k in info.get("kelas", [])) + "</li>"
            f"</ul>",
            unsafe_allow_html=True
        )
    if uji:
        koma = lambda x, d: f"{x:.{d}f}".replace(".", ",")  # noqa: E731  (desimal gaya Indonesia)
        st.markdown(
            f"<p><b>Hasil di test SIXray</b> (seed 0):</p>"
            f"<ul>"
            f"<li>mAP@50: <b>{koma(uji['mAP50'], 3)}</b> · mAP@50:95: <b>{koma(uji['mAP50_95'], 3)}</b></li>"
            f"<li>Barang ditemukan (conf 0,25): <b>{koma(uji['recall_tetap'] * 100, 1)}%</b></li>"
            f"<li>Tas berbahaya tanpa kotak: {uji['tas_berbahaya_tanpa_kotak']}</li>"
            f"<li>Tas bersih beralarm: {uji['tas_bersih_beralarm']}</li>"
            f"</ul>",
            unsafe_allow_html=True
        )
    st.markdown(
        f'<p style="color:var(--mute);font-size:14px;margin-top:16px;">'
        f'Batas ukuran unggahan: {BATAS_MB} MB. Server gratis hanya memakai CPU, jadi satu gambar butuh sekitar 0,2–1 detik.'
        f'</p>',
        unsafe_allow_html=True
    )

if not BOBOT_DEFAULT.exists():
    st.error("Bobot model A tidak ditemukan di folder weights/.")
    st.stop()

# Judul dan keterangan
st.markdown("""
<div style="margin-bottom: 22px;">
  <h1 style="font-size: clamp(28px, 3.4vw, 44px); font-weight: 800; line-height: 1.2; margin: 0 0 10px; color: #fff;">
    Deteksi Barang Terlarang pada Citra X-Ray Bagasi
  </h1>
  <p style="font-size: 15px; color: #b3b3b3; line-height: 1.5; margin: 0; max-width: 950px;">
    Alat bantu keputusan petugas, <b>bukan pengganti petugas</b>. Model: YOLO26n (model A) yang dilatih di dataset SIXray.
    Unggah citra X-Ray tas, lalu model menandai pistol, pisau, tang, gunting, dan kunci pas.
  </p>
</div>
""", unsafe_allow_html=True)

# Dua kolom utama
kolom_kiri, kolom_kanan = st.columns([1, 1.25], gap="large")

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
        st.info("💡 Unggah gambar atau pilih contoh di atas untuk memulai.")
    with kolom_kanan:
        st.markdown("""
        <div id="panduan">
          <h3 style="font-size:20px; font-weight:700; margin-bottom:12px; color:#fff;">Cara Membaca Hasil</h3>
          <div class="cards">
            <div class="card">
              <p><b>Kotak berwarna</b> menandai letak barang terlarang, lengkap dengan nama dan <i>confidence</i> (0–1).</p>
            </div>
            <div class="card">
              <p>Status <b>ADA BARANG TERLARANG</b> muncul bila minimal satu kotak terdeteksi di atas ambang.</p>
            </div>
            <div class="card">
              <p>Status <b>Tidak terdeteksi</b> bukan jaminan aman: sekitar 4% tas berbahaya tidak mendapat kotak (False Negative).</p>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
else:
    model = model_cache(str(BOBOT_DEFAULT))
    aturan = aturan_cache(str(ATURAN_DEFAULT))
    imgsz = int(info.get("imgsz", 640))

    try:
        img = baca_gambar(data)
    except ValueError as e:
        st.error(f"Gambar rusak: {e}")
        st.stop()

    hasil = deteksi(model, img, aturan, conf=conf, imgsz=imgsz)
    gambar_rgb = cv2.cvtColor(gambar_hasil(img, hasil), cv2.COLOR_BGR2RGB)

    with kolom_kiri:
        if apakah_grayscale(img):
            st.warning("⚠️ Gambar ini tampak hitam-putih. Model dilatih pada citra X-Ray berwarna (pseudo-color), "
                       "sehingga hasil pada gambar hitam-putih kurang bisa dipercaya.")

        # Status
        if hasil["ada_barang_terlarang"]:
            st.markdown(
                f'<div class="pill bad">⚠️ <b>ADA BARANG TERLARANG</b>: '
                f'{len(hasil["deteksi"])} deteksi di atas ambang {conf:.2f}</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="pill ok">✅ Tidak terdeteksi barang terlarang di atas ambang {conf:.2f}</div>',
                unsafe_allow_html=True
            )

        st.metric("Waktu inferensi", f"{hasil['waktu_inferensi_ms']:.0f} ms")

        if hasil["deteksi"]:
            tabel = pd.DataFrame(hasil["deteksi"])
            tabel.insert(0, "barang", tabel["kelas"].map(lambda k: f"{NAMA_INDONESIA.get(k, k)} ({k})"))
            st.dataframe(tabel.drop(columns="kelas"), width="stretch", hide_index=True)

        ok, png = cv2.imencode(".png", cv2.cvtColor(gambar_rgb, cv2.COLOR_RGB2BGR))
        if ok:
            st.download_button("⬇ Unduh gambar hasil", data=png.tobytes(), file_name=f"hasil_{Path(nama).stem}.png",
                               mime="image/png")

    with kolom_kanan:
        st.image(gambar_rgb, caption=nama, width="stretch")

st.write("")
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
