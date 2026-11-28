"""Pemindai Bagasi E3 - aplikasi Streamlit untuk model E3 (YOLO26n + atensi prior material) yang dilatih di SIXray.

Flow FGD Tahap 5 (Deployment):
- D1 satu model (E3)            - D2 preprocessing beku yang sama dengan training (stretch 640x640 + potong margin)
- D3 kotak, kelas, confidence; slider ambang (default 0,25)
- D4 unggah gambar, hasil bergambar, daftar deteksi, waktu inferensi, status "ada barang terlarang"
- D5 cache model, batas ukuran unggahan, gambar rusak ditangani
Tampilan sengaja berbeda dari aplikasi model A: konsol pemindai dengan putusan TAHAN/LOLOS, antrean bagasi,
serta tampilan khas E3 (peta prior material dan peta atensi).

Jalankan lokal:  streamlit run app.py          Online: Streamlit Community Cloud (lihat README.md)
"""
from __future__ import annotations

import html
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import e3_inferensi as ei

BATAS_MB = 10
BATAS_ANTREAN = 30
FOLDER_CONTOH = ei.FOLDER / "contoh_gambar"

st.set_page_config(page_title="Pemindai Bagasi E3", page_icon="🛂", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
.block-container {padding-top: 3.6rem; max-width: 1420px;}
header[data-testid="stHeader"] {background: transparent;}
.e3-hero {position: relative; overflow: hidden; border-radius: 20px; padding: 24px 30px 20px; margin: 0 0 16px;
  background: radial-gradient(900px 260px at 88% -30%, rgba(56,189,248,.35), transparent 60%),
              linear-gradient(135deg, #0b1220 0%, #111c35 55%, #13284f 100%);
  color: #f1f5f9; border: 1px solid rgba(148,163,184,.2); box-shadow: 0 10px 30px rgba(2,6,23,.25);}
.e3-hero:after {content: ""; position: absolute; top: 0; bottom: 0; width: 110px; left: -140px;
  background: linear-gradient(90deg, transparent, rgba(56,189,248,.30), transparent); animation: e3scan 4.8s linear infinite;}
@keyframes e3scan {0% {left: -140px} 100% {left: 110%}}
.e3-eyebrow {font: 600 .72rem/1 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; letter-spacing: .22em;
  color: #7dd3fc; text-transform: uppercase;}
.e3-hero h1 {margin: .35rem 0 .25rem; padding: 0; font-size: 2.15rem; font-weight: 800; color: #fff; letter-spacing: .01em;}
.e3-hero h1 span {background: linear-gradient(90deg, #38bdf8, #a78bfa); -webkit-background-clip: text; background-clip: text; color: transparent;}
.e3-hero .sub {color: #cbd5e1; max-width: 900px; font-size: .98rem;}
.e3-chip {display: inline-block; margin: 12px 8px 0 0; padding: 5px 12px; border-radius: 999px; font-size: .8rem;
  color: #e2e8f0; background: rgba(148,163,184,.14); border: 1px solid rgba(148,163,184,.28);}
.e3-chip b {color: #7dd3fc;}
.e3-step {font: 700 .76rem/1.2 ui-monospace, Consolas, monospace; letter-spacing: .14em; text-transform: uppercase;
  color: #0ea5e9; margin: .5rem 0 .25rem;}
.e3-verdict {display: flex; gap: 18px; align-items: center; border-radius: 18px; padding: 16px 22px; color: #fff; margin: 0 0 12px;}
.e3-verdict.tahan {background: linear-gradient(135deg, #450a0a, #b91c1c 70%, #ef4444);
  box-shadow: 0 0 0 3px rgba(239,68,68,.25), 0 8px 24px rgba(185,28,28,.30);}
.e3-verdict.lolos {background: linear-gradient(135deg, #022c22, #047857 70%, #10b981); box-shadow: 0 0 0 3px rgba(16,185,129,.22);}
.e3-verdict .lampu {width: 18px; height: 18px; border-radius: 50%; background: #fff; flex: none;}
.e3-verdict.tahan .lampu {animation: e3pulse 1.1s ease-in-out infinite;}
@keyframes e3pulse {0%, 100% {box-shadow: 0 0 0 4px rgba(255,255,255,.18)} 50% {box-shadow: 0 0 0 13px rgba(255,255,255,.04)}}
.e3-verdict .judul {font-size: 1.4rem; font-weight: 800; letter-spacing: .07em;}
.e3-verdict .ket {opacity: .93; font-size: .93rem;}
.e3-item {background: #0f172a; color: #e2e8f0; border: 1px solid #1e293b; border-left: 6px solid var(--w);
  border-radius: 12px; padding: 9px 14px; margin: 0 0 8px;}
.e3-item .baris {display: flex; justify-content: space-between; align-items: center; font-weight: 700;}
.e3-item .conf {font-family: ui-monospace, Consolas, monospace; color: #f8fafc;}
.e3-item .bar {height: 7px; border-radius: 4px; background: #1e293b; margin-top: 7px; overflow: hidden;}
.e3-item .bar > div {height: 100%; background: var(--w);}
.e3-item .lok {color: #94a3b8; font-size: .76rem; margin-top: 4px; font-family: ui-monospace, Consolas, monospace;}
.e3-kpi {background: #0f172a; border: 1px solid #1e293b; border-radius: 14px; padding: 11px 14px; color: #e2e8f0; margin-bottom: 8px;}
.e3-kpi .l {color: #94a3b8; font-size: .72rem; text-transform: uppercase; letter-spacing: .09em;}
.e3-kpi .v {font-size: 1.3rem; font-weight: 800; color: #f8fafc;}
.e3-kpi .v small {font-size: .8rem; color: #94a3b8; font-weight: 600;}
.e3-kosong {border: 2px dashed rgba(148,163,184,.5); border-radius: 18px; padding: 54px 24px; text-align: center; color: #64748b;}
.e3-kosong .ikon {font-size: 2.6rem;}
.e3-tabel {width: 100%; border-collapse: collapse; font-size: .86rem; background: #0f172a; color: #e2e8f0;
  border-radius: 12px; overflow: hidden; margin-bottom: 10px;}
.e3-tabel th {background: #111c35; color: #7dd3fc; text-align: left; padding: 8px 10px; font-weight: 700;}
.e3-tabel td {padding: 7px 10px; border-top: 1px solid #1e293b;}
.e3-tabel td.n {text-align: right; font-family: ui-monospace, Consolas, monospace;}
.e3-badge {display: inline-block; padding: 2px 10px; border-radius: 999px; font-weight: 800; font-size: .72rem; letter-spacing: .08em;}
.e3-badge.tahan {background: #7f1d1d; color: #fecaca;}
.e3-badge.lolos {background: #064e3b; color: #a7f3d0;}
.e3-kartu {background: #0f172a; color: #e2e8f0; border: 1px solid #1e293b; border-radius: 16px; padding: 16px 18px; height: 100%;}
.e3-kartu h4 {margin: .1rem 0 .45rem; padding: 0; color: #f8fafc; font-size: 1.02rem;}
.e3-kartu p, .e3-kartu li {color: #cbd5e1; font-size: .88rem; margin: 0;}
.e3-alur {display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 6px 0 14px;}
.e3-alur .n {background: #111c35; color: #e2e8f0; border: 1px solid #1e3a8a; border-radius: 10px; padding: 8px 12px; font-size: .84rem;}
.e3-alur .n.att {border-color: #a78bfa; box-shadow: 0 0 0 2px rgba(167,139,250,.30); color: #ede9fe;}
.e3-alur .n.pr {border-color: #38bdf8; box-shadow: 0 0 0 2px rgba(56,189,248,.25);}
.e3-alur .p {color: #64748b; font-weight: 800;}
.e3-rumus {font-family: ui-monospace, Consolas, monospace; background: #0b1220; color: #e0e7ff; border: 1px solid #312e81;
  border-radius: 12px; padding: 12px 14px; font-size: .86rem; white-space: pre-wrap;}
.e3-foot {color: #64748b; font-size: .78rem; margin-top: 22px; border-top: 1px solid rgba(148,163,184,.25); padding-top: 10px;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- cache & data
@st.cache_resource(show_spinner="Menyalakan pemindai E3 (memuat model, sekali saja)...")
def model_e3():
    return ei.muat_model()


@st.cache_data(show_spinner=False)
def aturan():
    return ei.muat_aturan()


@st.cache_data(show_spinner=False)
def info_model():
    return ei.muat_info()


@st.cache_data(show_spinner=False, max_entries=64)
def analisis(data: bytes, imgsz: int) -> dict:
    """Deteksi sekali pada ambang terendah (0,05); slider cukup menyaring tanpa menghitung ulang."""
    return ei.deteksi(model_e3(), ei.baca_gambar(data), aturan(), imgsz=imgsz)


@st.cache_data(show_spinner=False, max_entries=24)
def visual(data: bytes, imgsz: int, jenis: str):
    masuk, _ = ei.terapkan(ei.baca_gambar(data), aturan())
    return ei.peta_material(masuk) if jenis == "material" else ei.peta_atensi(model_e3(), masuk, imgsz)


@st.cache_data(show_spinner=False)
def thumbnail(path: str, sisi: int = 220) -> np.ndarray:
    img = cv2.imread(path)
    s = sisi / max(img.shape[:2])
    kecil = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    kanvas = np.full((sisi, sisi, 3), 245, np.uint8)
    y, x = (sisi - kecil.shape[0]) // 2, (sisi - kecil.shape[1]) // 2
    kanvas[y:y + kecil.shape[0], x:x + kecil.shape[1]] = kecil
    return cv2.cvtColor(kanvas, cv2.COLOR_BGR2RGB)


def rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def koma(x: float, d: int = 2) -> str:
    x = 0.0 if round(x, d) == 0 else x  # hindari "-0,00"
    return f"{x:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")


def keterangan_atensi(nm: str, a: dict) -> str:
    """Keterangan satu peta atensi: γ, rentang peta spasial (bagian dalam), faktor channel efektif."""
    return (f"Atensi {nm} · γ = {koma(a['gamma'])} · peta {koma(a['spasial_p5'], 3)}–{koma(a['spasial_p95'], 3)}"
            f" · faktor channel {koma(a['faktor_min'])}–{koma(a['faktor_maks'])}")


def catatan_atensi(info_at: dict) -> str:
    """Penjelasan peta atensi untuk citra ini, dibentuk dari angka yang diukur (bukan teks tetap)."""
    bagian = []
    for nm, a in info_at.items():
        arah = ("diredam" if a["faktor_maks"] < 1 else "diperkuat" if a["faktor_min"] > 1
                else "sebagian diredam, sebagian diperkuat")
        bagian.append(f"fitur {nm.split()[0]} {arah} (faktor {koma(a['faktor_min'])}–{koma(a['faktor_maks'])})")
    rata = all(a["spasial_p95"] - a["spasial_p5"] < 0.05 for a in info_at.values())
    return ("Skala mutlak 0–1: merah = 1, biru = 0; pinggiran gambar bisa berbeda karena efek padding konvolusi. "
            + ("Peta spasial hampir rata di seluruh tas, jadi pada citra ini atensi bekerja **per channel**, bukan per lokasi: "
               if rata else "Atensi bekerja per lokasi dan per channel: ")
            + "; ".join(bagian) + ". Faktor 1 = fitur tidak berubah.")


def teks_temuan_atensi(at: dict) -> str:
    """Temuan atensi dari notebook 3.7 (INFO['atensi']). Kalimat dibentuk dari angka agar tetap benar bila model diganti."""
    urut = sorted(at.values(), key=lambda a: a["lokasi"])
    lok = [a["lokasi"].split()[0] for a in urut]
    dipakai = all(abs(a["gamma"]) > 0.05 for a in urut)
    rata = all(a["spasial_p95"] - a["spasial_p5"] < 0.05 for a in urut)
    ikut_logam = any(a["korelasi_logam"] > 0.3 for a in urut)
    tetap = all(a["channel_variasi"] < 0.05 for a in urut)
    kal = [f"Diukur pada {int(urut[0].get('jumlah_gambar', 0))} citra VAL (notebook bagian 3.7). γ akhir "
           + " dan ".join(f"{lk} = {koma(a['gamma'])}" for lk, a in zip(lok, urut))
           + (": modul **dipakai** model." if dipakai else ": modul hampir tidak dipakai model."),
           "Peta spasial " + ("**hampir rata**" if rata else "bervariasi") + " ("
           + "; ".join(f"{lk} {koma(a['spasial_p5'], 3)}–{koma(a['spasial_p95'], 3)}" for lk, a in zip(lok, urut)) + ") dan "
           + ("mengikuti area logam" if ikut_logam else "**tidak mengikuti area logam**") + " (korelasi "
           + "; ".join(f"{lk} {koma(a['korelasi_logam'])}" for lk, a in zip(lok, urut)) + ").",
           "Atensi channel " + ("hampir sama untuk semua tas" if tetap else "berubah antar-tas")
           + f" (variasi antar-citra ±{koma(max(a['channel_variasi'] for a in urut))}). Faktor skala efektif: "
           + "; ".join(f"{lk} {koma(a['faktor_min'])}–{koma(a['faktor_maks'])}" for lk, a in zip(lok, urut)) + "."]
    if dipakai and rata and not ikut_logam and tetap:
        kal.append("Artinya, modul bekerja sebagai **pengatur bobot channel yang hampir tetap**, bukan kacamata yang menyorot "
                   "lokasi logam pada tiap tas. Prior material belum dimanfaatkan seperti rancangan awal.")
    return " ".join(kal)


def daftar_contoh() -> list[Path]:
    if not FOLDER_CONTOH.exists():
        return []
    semua = sorted(p for p in FOLDER_CONTOH.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    return [p for p in semua if p.name.startswith("POS_")] + [p for p in semua if not p.name.startswith("POS_")]


def label_contoh(p: Path) -> str:
    return p.stem.split("_", 1)[-1]  # P… = tas berisi barang, N… = tas bersih (keduanya dari test SIXray)


def html_putusan(daftar: list[dict], conf: float) -> str:
    if daftar:
        n = Counter(d["nama"] for d in daftar)
        isi = ", ".join(f"{nama} ×{k}" if k > 1 else nama for nama, k in n.most_common())
        return (f'<div class="e3-verdict tahan"><div class="lampu"></div><div><div class="judul">TAHAN · ADA BARANG TERLARANG</div>'
                f'<div class="ket">{len(daftar)} temuan di atas ambang {koma(conf)}: <b>{html.escape(isi)}</b>. '
                f'Buka tas dan periksa manual.</div></div></div>')
    return (f'<div class="e3-verdict lolos"><div class="lampu"></div><div><div class="judul">LOLOS · TIDAK TERDETEKSI</div>'
            f'<div class="ket">Tidak ada temuan di atas ambang {koma(conf)}. Ini <b>bukan jaminan</b> tas aman; '
            f'keputusan akhir tetap pada petugas.</div></div></div>')


def html_item(d: dict) -> str:
    w = ei.WARNA_HEX.get(d["kelas"], "#ef4444")
    return (f'<div class="e3-item" style="--w:{w}"><div class="baris"><span>{ei.IKON.get(d["kelas"], "⚠️")} {d["nama"]} '
            f'<span style="color:#94a3b8;font-weight:500">({d["kelas"]})</span></span><span class="conf">{d["confidence"]:.2f}</span></div>'
            f'<div class="bar"><div style="width:{d["confidence"] * 100:.0f}%"></div></div>'
            f'<div class="lok">kotak x{d["x1"]}–{d["x2"]} · y{d["y1"]}–{d["y2"]} · {d["x2"] - d["x1"]}×{d["y2"] - d["y1"]} px</div></div>')


def html_kpi(label: str, nilai: str) -> str:
    return f'<div class="e3-kpi"><div class="l">{label}</div><div class="v">{nilai}</div></div>'


def html_tabel(df: pd.DataFrame, angka: tuple = ()) -> str:
    kepala = "".join(f"<th>{html.escape(str(c))}</th>" for c in [df.index.name or ""] + list(df.columns))
    baris = []
    for idx, r in df.iterrows():
        sel = [f"<td>{idx}</td>"] + [f'<td class="{"n" if c in angka else ""}">{v}</td>' for c, v in r.items()]
        baris.append("<tr>" + "".join(sel) + "</tr>")
    return f'<table class="e3-tabel"><thead><tr>{kepala}</tr></thead><tbody>{"".join(baris)}</tbody></table>'


# ----------------------------------------------------------------------------- kepala halaman
INFO = info_model()
UJI = INFO.get("test", {})
IMGSZ = int(INFO.get("imgsz", 960))
if not ei.BOBOT.exists():
    st.error("Bobot E3 tidak ditemukan di folder weights/. Salin model_E3_sixray.pt ke sana (lihat README).")
    st.stop()

chip = [f"<span class='e3-chip'>Model <b>YOLO26n + atensi prior material</b></span>",
        f"<span class='e3-chip'>Dilatih di <b>SIXray</b> · imgsz {IMGSZ}</span>"]
if UJI:
    chip += [f"<span class='e3-chip'>Test mAP@50 <b>{koma(UJI['mAP50'], 3)}</b></span>",
             f"<span class='e3-chip'>Barang ditandai <b>{koma(UJI['recall_tetap'] * 100, 1)}%</b> (conf 0,25)</span>"]
chip.append(f"<span class='e3-chip'>Perangkat <b>{'GPU' if ei.perangkat() != 'cpu' else 'CPU'}</b></span>")
st.markdown(f"""
<div class="e3-hero">
  <div class="e3-eyebrow">FGD 2026 · CRISP-DM tahap 5 · Deployment model uji E3</div>
  <h1>Pemindai Bagasi <span>E3</span></h1>
  <div class="sub">Alat bantu petugas untuk menandai <b>pistol, pisau, tang, gunting,</b> dan <b>kunci pas</b> pada citra
  X-Ray bagasi. E3 memakai "kacamata berwarna": warna X-Ray dibaca sebagai jenis material untuk memandu atensi model.</div>
  <div>{''.join(chip)}</div>
</div>
""", unsafe_allow_html=True)

tab_periksa, tab_antrean, tab_cara, tab_kinerja = st.tabs(["🛂  Pemeriksaan", "🧳  Antrean bagasi", "🧠  Cara kerja E3", "📊  Kinerja model"])

# ----------------------------------------------------------------------------- tab 1: pemeriksaan tunggal
with tab_periksa:
    kiri, kanan = st.columns([0.92, 1.48], gap="large")
    contoh = daftar_contoh()
    data, nama = None, None
    with kiri:
        st.markdown('<div class="e3-step">01 · Sumber citra</div>', unsafe_allow_html=True)
        sumber = st.segmented_control("Sumber citra", ["Tas contoh (test SIXray)", "Unggah citra sendiri"],
                                      default="Tas contoh (test SIXray)", label_visibility="collapsed", key="sumber")
        if sumber == "Unggah citra sendiri":
            unggah = st.file_uploader(f"Citra X-Ray (JPG/PNG/BMP, maks {BATAS_MB} MB)", type=["jpg", "jpeg", "png", "bmp"], key="unggah1")
            if unggah is not None:
                if unggah.size > BATAS_MB * 1024 * 1024:
                    st.error(f"Ukuran file {unggah.size / 1e6:.1f} MB melebihi batas {BATAS_MB} MB.")
                else:
                    data, nama = unggah.getvalue(), unggah.name
        elif contoh:
            if "contoh_dipilih" not in st.session_state:
                st.session_state["contoh_dipilih"] = contoh[0].name
            st.caption("**P…** = tas berisi barang terlarang · **N…** = tas bersih. Semua dari *test* SIXray "
                       "(tidak pernah dilihat model saat training), dalam bentuk mentah seperti file yang diunggah.")
            kol = st.columns(3)
            for i, p in enumerate(contoh):
                with kol[i % 3]:
                    st.image(thumbnail(str(p)), width="stretch")
                    aktif = st.session_state["contoh_dipilih"] == p.name
                    st.button(("● " if aktif else "") + label_contoh(p), key=f"pilih_{p.name}", width="stretch",
                              type="primary" if aktif else "secondary", on_click=st.session_state.__setitem__,
                              args=("contoh_dipilih", p.name))
            pilih = FOLDER_CONTOH / st.session_state["contoh_dipilih"]
            if pilih.exists():
                data, nama = pilih.read_bytes(), pilih.name
        st.markdown('<div class="e3-step">02 · Kepekaan alarm</div>', unsafe_allow_html=True)
        conf = st.slider("Ambang confidence", 0.05, 0.95, 0.25, 0.05, key="conf",
                         help="Temuan dengan confidence di bawah ambang disembunyikan. Default 0,25 = ambang evaluasi.")
        st.caption("Ambang lebih **rendah** → lebih sedikit barang lolos, tetapi alarm palsu bertambah. Ambang lebih **tinggi** → "
                   "sebaliknya. Di keamanan, barang yang lolos lebih mahal daripada alarm palsu, jadi 0,25 dipertahankan.")

    with kanan:
        st.markdown('<div class="e3-step">03 · Hasil pemindaian</div>', unsafe_allow_html=True)
        if data is None:
            st.markdown('<div class="e3-kosong"><div class="ikon">🧳</div><b>Belum ada citra.</b><br>'
                        'Pilih tas contoh atau unggah citra X-Ray untuk mulai memindai.</div>', unsafe_allow_html=True)
        else:
            try:
                with st.spinner("Memindai..."):
                    hasil = analisis(data, IMGSZ)
            except ValueError as e:
                st.error(f"Citra tidak bisa diproses: {e}")
                hasil = None
            if hasil is not None:
                temuan = ei.saring(hasil, conf)
                st.markdown(html_putusan(temuan, conf), unsafe_allow_html=True)
                if hasil["grayscale"]:
                    st.warning("Citra ini tampak **hitam-putih**. E3 membaca warna sebagai material, jadi hasil pada citra "
                               "hitam-putih kurang bisa dipercaya.")
                tampilan = st.segmented_control("Tampilan", ["🎯 Deteksi", "🧪 Peta material", "🔥 Atensi E3", "🖼️ Asli"],
                                                default="🎯 Deteksi", key="tampilan", label_visibility="collapsed") or "🎯 Deteksi"
                img = ei.baca_gambar(data)
                if tampilan == "🧪 Peta material":
                    with st.spinner("Menghitung peta material..."):
                        grid, porsi = visual(data, IMGSZ, "material")
                    st.image(rgb(grid), caption="Prior material dari warna (setelah preprocessing beku). Terang = nilai tinggi.",
                             width="stretch")
                    st.caption("Porsi area tas: " + " · ".join(f"{k} {koma(v * 100, 0)}%" for k, v in porsi.items()))
                elif tampilan == "🔥 Atensi E3":
                    with st.spinner("Menghitung peta atensi (satu forward tambahan)..."):
                        peta, info_at = visual(data, IMGSZ, "atensi")
                    k1, k2 = st.columns(2)
                    for kk, (nm, ov) in zip((k1, k2), peta):
                        kk.image(rgb(ov), caption=keterangan_atensi(nm, info_at[nm]), width="stretch")
                    st.caption(catatan_atensi(info_at))
                elif tampilan == "🖼️ Asli":
                    st.image(rgb(img), caption=nama, width="stretch")
                else:
                    hasil_img = ei.gambar_hasil(img, temuan)
                    st.image(rgb(hasil_img), caption=nama, width="stretch")
                k1, k2, k3, k4 = st.columns(4)
                k1.markdown(html_kpi("Temuan", f"{len(temuan)}"), unsafe_allow_html=True)
                k2.markdown(html_kpi("Confidence maks", f"{temuan[0]['confidence']:.2f}" if temuan else "–"), unsafe_allow_html=True)
                k3.markdown(html_kpi("Waktu inferensi", f"{hasil['waktu_ms']:.0f} <small>ms</small>"), unsafe_allow_html=True)
                k4.markdown(html_kpi("Ukuran citra", f"{hasil['ukuran'][0]}×{hasil['ukuran'][1]}"), unsafe_allow_html=True)
                if temuan:
                    st.markdown("".join(html_item(d) for d in temuan), unsafe_allow_html=True)
                    tabel = pd.DataFrame(temuan)[["nama", "kelas", "confidence", "x1", "y1", "x2", "y2"]]
                    u1, u2 = st.columns(2)
                    ok, png = cv2.imencode(".png", ei.gambar_hasil(img, temuan))
                    if ok:
                        u1.download_button("⬇️ Unduh citra hasil", png.tobytes(), file_name=f"E3_{Path(nama).stem}.png",
                                           mime="image/png", width="stretch")
                    u2.download_button("⬇️ Unduh daftar temuan (CSV)", tabel.to_csv(index=False).encode("utf-8"),
                                       file_name=f"E3_{Path(nama).stem}.csv", mime="text/csv", width="stretch")

# ----------------------------------------------------------------------------- tab 2: antrean bagasi
with tab_antrean:
    st.markdown('<div class="e3-step">Antrean bagasi · pemeriksaan banyak citra sekaligus</div>', unsafe_allow_html=True)
    st.caption(f"Seperti ban berjalan di pos pemeriksaan: setiap tas mendapat putusan TAHAN atau LOLOS. Maksimum {BATAS_ANTREAN} citra "
               f"per antrean. Ambang yang dipakai sama dengan tab Pemeriksaan (saat ini {koma(st.session_state.get('conf', 0.25))}).")
    a1, a2 = st.columns([1.4, 1])
    with a1:
        banyak = st.file_uploader("Unggah beberapa citra", type=["jpg", "jpeg", "png", "bmp"], accept_multiple_files=True, key="unggah_banyak")
    with a2:
        st.write("")
        pakai_contoh = st.toggle("Pakai semua tas contoh", value=not banyak, help="Abaikan bila sudah mengunggah citra sendiri.")
        jalan = st.button("▶  Jalankan antrean", type="primary", width="stretch")
    if jalan:
        if banyak:
            antre = [(f.name, f.getvalue()) for f in banyak if f.size <= BATAS_MB * 1024 * 1024][:BATAS_ANTREAN]
        elif pakai_contoh:
            antre = [(p.name, p.read_bytes()) for p in daftar_contoh()]
        else:
            antre = []
        hasil_antre, bar = [], st.progress(0.0, text="Memindai antrean...")
        for i, (nm, b) in enumerate(antre):
            try:
                h = analisis(b, IMGSZ)
                hasil_antre.append({"nama": nm, "data": b, "deteksi": h["deteksi"], "waktu_ms": h["waktu_ms"], "galat": None})
            except ValueError as e:
                hasil_antre.append({"nama": nm, "data": b, "deteksi": [], "waktu_ms": 0.0, "galat": str(e)})
            bar.progress((i + 1) / max(len(antre), 1), text=f"Memindai {i + 1}/{len(antre)}: {nm}")
        bar.empty()
        st.session_state["antrean"] = hasil_antre
    hasil_antre = st.session_state.get("antrean", [])
    if hasil_antre:
        c = st.session_state.get("conf", 0.25)
        rows = []
        for h in hasil_antre:
            t = [d for d in h["deteksi"] if d["confidence"] >= c]
            rows.append({"citra": h["nama"], "putusan": "galat" if h["galat"] else ("TAHAN" if t else "LOLOS"),
                         "temuan": ", ".join(f"{d['nama']} {d['confidence']:.2f}" for d in t) or "–",
                         "waktu (ms)": f"{h['waktu_ms']:.0f}", "t": t, "data": h["data"]})
        n_tahan = sum(r["putusan"] == "TAHAN" for r in rows)
        k = st.columns(4)
        k[0].markdown(html_kpi("Diperiksa", f"{len(rows)}"), unsafe_allow_html=True)
        k[1].markdown(html_kpi("Ditahan", f"{n_tahan}"), unsafe_allow_html=True)
        k[2].markdown(html_kpi("Lolos", f"{len(rows) - n_tahan}"), unsafe_allow_html=True)
        k[3].markdown(html_kpi("Rata-rata waktu", f"{np.mean([h['waktu_ms'] for h in hasil_antre]):.0f} <small>ms</small>"), unsafe_allow_html=True)
        kol = st.columns(6)
        for i, r in enumerate(rows):
            with kol[i % 6]:
                try:
                    im = ei.gambar_hasil(ei.baca_gambar(r["data"]), r["t"])
                    s = 260 / max(im.shape[:2])
                    im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
                    im = cv2.copyMakeBorder(im, 8, 8, 8, 8, cv2.BORDER_CONSTANT,
                                            value=(68, 68, 239) if r["putusan"] == "TAHAN" else (129, 185, 16))
                    st.image(rgb(im), width="stretch")
                except ValueError:
                    pass
                cls = "tahan" if r["putusan"] == "TAHAN" else "lolos"
                st.markdown(f'<span class="e3-badge {cls}">{r["putusan"]}</span> <small>{html.escape(r["citra"])}</small>',
                            unsafe_allow_html=True)
        tab = pd.DataFrame([{k_: v for k_, v in r.items() if k_ not in ("t", "data")} for r in rows]).set_index("citra")
        tab["putusan"] = tab["putusan"].map(lambda v: f'<span class="e3-badge {"tahan" if v == "TAHAN" else "lolos"}">{v}</span>')
        st.markdown(html_tabel(tab, angka=("waktu (ms)",)), unsafe_allow_html=True)
        st.download_button("⬇️ Unduh laporan antrean (CSV)",
                           pd.DataFrame([{k_: v for k_, v in r.items() if k_ not in ("t", "data")} for r in rows]).to_csv(index=False).encode("utf-8"),
                           file_name="E3_laporan_antrean.csv", mime="text/csv")

# ----------------------------------------------------------------------------- tab 3: cara kerja
with tab_cara:
    st.markdown('<div class="e3-step">Dari citra ke putusan</div>', unsafe_allow_html=True)
    st.markdown("""
<div class="e3-alur">
 <span class="n">Citra X-Ray</span><span class="p">→</span>
 <span class="n">Preprocessing beku<br><small>stretch 640×640 + potong margin</small></span><span class="p">→</span>
 <span class="n pr">Prior material<br><small>organik · campuran · logam · padat</small></span><span class="p">→</span>
 <span class="n">Backbone YOLO26n</span><span class="p">→</span>
 <span class="n att">Atensi P3</span><span class="p">→</span><span class="n att">Atensi P4</span><span class="p">→</span>
 <span class="n">Head deteksi</span><span class="p">→</span><span class="n">Putusan TAHAN / LOLOS</span>
</div>""", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="e3-kartu"><h4>🕶️ Kacamata berwarna</h4><p>Citra X-Ray bandara bersifat <i>pseudo-color</i>: '
                'oranye = organik, hijau = campuran, biru/gelap = logam. E3 mengubah warna menjadi empat peta material '
                'tanpa alat tambahan. Barang terlarang SIXray didominasi area logam/padat.</p></div>', unsafe_allow_html=True)
    c2.markdown('<div class="e3-kartu"><h4>🎛️ Atensi channel + spasial</h4><p>Di neck P3 dan P4, atensi <b>channel</b> memilih '
                '<i>jenis ciri</i> yang penting (dibandingkan antara area logam dan organik), lalu atensi <b>spasial</b> memilih '
                '<i>lokasi</i> yang penting dengan bantuan peta material.</p></div>', unsafe_allow_html=True)
    c3.markdown('<div class="e3-kartu"><h4>🔒 Pintu γ (gamma)</h4><p>γ dimulai dari 0, sehingga di awal training E3 sama persis '
                'dengan YOLO26n. Model sendiri yang belajar seberapa besar atensi dipakai. Tambahan parameternya hanya ±0,2%.</p></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="e3-step">Rumus modul</div>', unsafe_allow_html=True)
    st.markdown('<div class="e3-rumus">y\' = y + γ · ( y ⊙ A_channel ⊙ A_spasial )\n'
                'A_channel = σ( MLP[ rata2(y) , rata2 di area logam(y) , rata2 di area organik(y) ] )      reduction 16\n'
                'A_spasial = σ( Conv7×7[ rata2 channel(y) , maks channel(y) , 4 peta prior material ] )</div>',
                unsafe_allow_html=True)
    if INFO.get("gamma"):
        st.caption("γ hasil training: " + " · ".join(f"{'P3' if n.endswith('16') else 'P4'} = {'+' if g > 0 else ''}{koma(g, 3)}"
                                                     for n, g in INFO["gamma"].items()))
    if INFO.get("atensi"):
        st.markdown('<div class="e3-step">Temuan setelah training</div>', unsafe_allow_html=True)
        st.info(teks_temuan_atensi(INFO["atensi"]), icon="🔎")
    st.markdown('<div class="e3-step">Lihat langsung</div>', unsafe_allow_html=True)
    if st.toggle("Tampilkan prior material dan atensi untuk citra di tab Pemeriksaan", value=False):
        if data is None:
            st.info("Pilih atau unggah citra di tab Pemeriksaan terlebih dahulu.")
        else:
            with st.spinner("Menghitung..."):
                grid, porsi = visual(data, IMGSZ, "material")
                peta, info_at = visual(data, IMGSZ, "atensi")
            v1, v2 = st.columns([1.05, 1])
            v1.image(rgb(grid), caption="Empat peta prior material", width="stretch")
            for nm, ov in peta:
                v2.image(rgb(ov), caption=keterangan_atensi(nm, info_at[nm]), width="stretch")
            st.caption(catatan_atensi(info_at))

# ----------------------------------------------------------------------------- tab 4: kinerja
with tab_kinerja:
    if not UJI:
        st.info("Ringkasan kinerja belum tersedia (weights/info_model.json).")
    else:
        st.markdown('<div class="e3-step">Hasil di test SIXray (dibuka sekali, di akhir)</div>', unsafe_allow_html=True)
        k = st.columns(5)
        k[0].markdown(html_kpi("mAP@50", koma(UJI["mAP50"], 3)), unsafe_allow_html=True)
        k[1].markdown(html_kpi("mAP@50:95", koma(UJI["mAP50-95"], 3)), unsafe_allow_html=True)
        k[2].markdown(html_kpi("Precision", koma(UJI["precision"], 3)), unsafe_allow_html=True)
        k[3].markdown(html_kpi("Barang ditandai (0,25)", f"{koma(UJI['recall_tetap'] * 100, 1)}%"), unsafe_allow_html=True)
        k[4].markdown(html_kpi("Barang lolos", f"{UJI['FN']} <small>dari {UJI['GT']}</small>"), unsafe_allow_html=True)
        kiri4, kanan4 = st.columns([1.15, 1], gap="large")
        with kiri4:
            st.markdown('<div class="e3-step">Per jenis barang</div>', unsafe_allow_html=True)
            pk = INFO.get("per_kelas", {})
            nilai = lambda v, k: koma(v[k], 3) if isinstance(v.get(k), (int, float)) else "–"  # noqa: E731
            df = pd.DataFrame([{"barang": f"{ei.IKON.get(kk, '')} {ei.NAMA_ID.get(kk, kk)}", "mAP@50": nilai(v, "mAP50"),
                                "mAP@50:95": nilai(v, "mAP50-95"), "recall (0,25)": nilai(v, "recall_tetap")}
                               for kk, v in pk.items()]).set_index("barang")
            st.markdown(html_tabel(df, angka=("mAP@50", "mAP@50:95", "recall (0,25)")), unsafe_allow_html=True)
            alarm = INFO.get("alarm", {})
            if alarm:
                st.markdown('<div class="e3-step">Sudut pandang petugas</div>', unsafe_allow_html=True)
                da = pd.DataFrame([{"ukuran": kk, "jumlah": f"{v['jumlah']} dari {v['dari']}", "persen": f"{koma(v['persen'], 1)}%"}
                                   for kk, v in alarm.items()]).set_index("ukuran")
                st.markdown(html_tabel(da, angka=("persen",)), unsafe_allow_html=True)
        with kanan4:
            if INFO.get("pembanding_E2"):
                st.markdown('<div class="e3-step">E3 vs E2 (model A) · seed 0 vs seed 0, data & resep sama</div>', unsafe_allow_html=True)
                e2, e3s0 = INFO["pembanding_E2"], INFO.get("E3_seed0", {})
                stb = INFO.get("stabilitas", {})
                rerata, sb = stb.get("E3 rata-rata"), stb.get("E3 simpangan baku")
                metrik = [("mAP@50", 3), ("mAP@50:95", 3), ("Recall tetap (0,25)", 3), ("FN (barang lolos)", 0)]
                db = pd.DataFrame([{"metrik": m_, "E2 (model A)": koma(e2.get(m_, 0), d_), "E3 seed 0": koma(e3s0.get(m_, 0), d_),
                                    **({"E3 rata-rata ± sb (3 seed)": f"{koma(rerata[m_], d_)} ± {koma(sb[m_], d_ if d_ else 1)}"}
                                       if rerata and sb else {})} for m_, d_ in metrik]).set_index("metrik")
                st.markdown(html_tabel(db, angka=tuple(db.columns)), unsafe_allow_html=True)
                if INFO.get("mcnemar"):
                    m = INFO["mcnemar"]
                    st.caption(f"Per barang (seed 0): ditemukan E3 saja {m['hanya_E3']}, E2 saja {m['hanya_E2']} "
                               f"(uji McNemar p = {koma(m['p_value'], 3)}; "
                               f"{'selisih nyata' if m['p_value'] < 0.05 else 'p ≥ 0,05: selisih belum bisa dibedakan dari kebetulan'}). "
                               f"Model yang dipasang di aplikasi: seed "
                               f"{INFO.get('seed_terpilih', 0)} (dipilih dari VAL).")
            ef = INFO.get("efisiensi", {}).get("E3", {})
            st.markdown('<div class="e3-step">Model</div>', unsafe_allow_html=True)
            dm = pd.DataFrame([
                {"hal": "Arsitektur", "nilai": "YOLO26n + atensi prior material (P3 & P4)"},
                {"hal": "Resep latih", "nilai": f"bobot COCO, imgsz {IMGSZ}, oklusi sintetis, tas bersih 1:1, seed {INFO.get('seed', 0)}"},
                {"hal": "Parameter", "nilai": f"{koma(ef.get('params_juta', 0), 2)} juta" if ef else "-"},
                {"hal": "GFLOPs @960", "nilai": koma(ef.get("GFLOPs", 0), 1) if ef else "-"},
                {"hal": "FPS (GPU laptop RTX 5060)", "nilai": f"{koma(ef.get('fps_model_saja', 0), 0)} model saja · "
                                                         f"{koma(ef.get('fps_ujung_ke_ujung', 0), 0)} ujung-ke-ujung" if ef else "-"},
                {"hal": "Lama training", "nilai": f"{koma(INFO.get('lama_training_jam', 0), 1)} jam"},
            ]).set_index("hal")
            st.markdown(html_tabel(dm), unsafe_allow_html=True)
        with st.expander("Keterbatasan yang perlu diketahui", expanded=False):
            seed_ev = INFO.get("seed_dievaluasi", [0])
            mc = INFO.get("mcnemar")
            atensi_rata = bool(INFO.get("atensi")) and all(a["spasial_p95"] - a["spasial_p5"] < 0.05
                                                          for a in INFO["atensi"].values())
            st.markdown(
                (f"- Dievaluasi pada {len(seed_ev)} seed ({', '.join(map(str, seed_ev))}); aplikasi memakai seed "
                 f"{INFO.get('seed_terpilih', 0)} yang dipilih dari VAL.\n" if len(seed_ev) > 1 else
                 "- Baru satu seed (seed 0) yang dievaluasi; hasil seed lain bisa sedikit berbeda.\n")
                + (f"- Selisih E3 vs E2 di test kecil; uji McNemar p = {koma(mc['p_value'], 3)}, jadi keunggulan E3 "
                   "belum terbukti secara statistik.\n" if mc and mc["p_value"] >= 0.05 else "")
                + ("- Peta atensi spasial hampir rata: atensi bekerja per channel dan belum menyorot lokasi logam "
                   "(tab Cara kerja).\n" if atensi_rata else "") +
                "- Gambar latih adalah ekspor Roboflow yang di-*stretch* ke 640×640, sehingga aplikasi menerapkan stretch yang sama.\n"
                "- Audit 100 kotak: 83% kotak tepat (syarat 90%); sebagian kotak pistol kebesaran. Karena itu mAP@50 dipakai sebagai metrik utama.\n"
                "- Tas bersih untuk latihan dan uji berasal dari sesi pemindaian yang sama, jadi angka alarm palsu bisa terlalu optimistis.\n"
                "- Citra dari mesin X-Ray lain (warna dan resolusi berbeda) bisa memberi hasil berbeda.")

st.markdown('<div class="e3-foot">Alat bantu keputusan petugas, <b>bukan pengganti petugas</b>. Data: SIXray (Miao dkk., CVPR 2019; '
            'hanya untuk keperluan akademik) dengan anotasi kotak Roboflow Universe <code>laurettaio/sixraytraining</code> (CC BY 4.0). '
            'Proyek Forum Group Discussion (FGD) 2026 · model uji E3.</div>', unsafe_allow_html=True)
