"""Aturan preprocessing yang DIBEKUKAN dan dipakai ulang persis di aplikasi demo.

Flow FGD:
- Data Preparation B1: tetap RGB pseudo-color, tanpa grayscale; tanpa stretch bila gambar
  asli SIXray tersedia.
- Data Preparation B2: potong margin putih, sesuaikan koordinat kotak.
- Data Preparation B5: bekukan aturan preprocessing -> dipakai ulang persis di aplikasi demo.
- Deployment D2: preprocessing yang sama (RGB, potong margin putih bila dipakai).

Analogi: resep bumbu harus ditulis dan ditakar sama persis. Bila saat latihan
masakan diberi garam satu sendok tetapi saat lomba dua sendok, rasanya berubah.
Model juga begitu: gambar di aplikasi harus diolah persis seperti saat latihan.

File ini sengaja hanya bergantung pada numpy + OpenCV agar mudah disalin ke deployment.
"""
from __future__ import annotations

import numpy as np

ATURAN_DEFAULT = {
    "warna": "RGB pseudo-color (tanpa grayscale)",
    "stretch": {"aktif": False, "ukuran": [640, 640]},
    "potong_margin": {"aktif": True, "ambang_putih": 235, "min_porsi_putih": 0.985, "sisakan_px": 2, "min_potong_px": 4},
}


def _hitung_tepi(baris_putih: np.ndarray) -> tuple[int, int]:
    """Jumlah baris putih berurutan dari awal dan dari akhir."""
    if baris_putih.all():
        return 0, 0
    awal = int(np.argmax(~baris_putih))
    akhir = int(np.argmax(~baris_putih[::-1]))
    return awal, akhir


def jendela_tanpa_margin(img_bgr: np.ndarray, ambang_putih: int = 235, min_porsi_putih: float = 0.985,
                         sisakan_px: int = 2, min_potong_px: int = 4, kotak_xyxy=None) -> tuple[int, int, int, int]:
    """Cari jendela potong (x0, y0, x1, y1) yang membuang margin putih di tepi gambar.

    Bila ``kotak_xyxy`` diberikan, jendela diperluas agar SEMUA kotak tetap utuh di dalamnya.
    """
    h, w = img_bgr.shape[:2]
    putih = (img_bgr > ambang_putih).all(axis=2)
    atas, bawah = _hitung_tepi(putih.mean(1) >= min_porsi_putih)
    kiri, kanan = _hitung_tepi(putih.mean(0) >= min_porsi_putih)
    atas, bawah, kiri, kanan = (v if v >= min_potong_px else 0 for v in (atas, bawah, kiri, kanan))
    x0, y0 = max(0, kiri - sisakan_px), max(0, atas - sisakan_px)
    x1, y1 = min(w, w - kanan + sisakan_px), min(h, h - bawah + sisakan_px)
    if kotak_xyxy is not None and len(kotak_xyxy):
        k = np.asarray(kotak_xyxy, dtype=float)
        x0 = min(x0, int(np.floor(k[:, 0].min())))
        y0 = min(y0, int(np.floor(k[:, 1].min())))
        x1 = max(x1, int(np.ceil(k[:, 2].max())))
        y1 = max(y1, int(np.ceil(k[:, 3].max())))
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 16 or y1 - y0 < 16:  # gambar hampir kosong: jangan dipotong
        return 0, 0, w, h
    return x0, y0, x1, y1


def terapkan(img_bgr: np.ndarray, aturan: dict | None = None):
    """Terapkan aturan beku ke satu gambar (BGR dari cv2.imread).

    Mengembalikan (gambar_hasil, info) dengan info berisi skala & offset agar
    koordinat deteksi bisa dikembalikan ke gambar asli yang diunggah pengguna.
    """
    import cv2

    aturan = aturan or ATURAN_DEFAULT
    if img_bgr is None:
        raise ValueError("Gambar tidak terbaca (rusak atau bukan gambar).")
    if img_bgr.ndim == 2:  # gambar grayscale diubah ke 3 kanal (TIDAK diubah ke pseudo-color)
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)
    h0, w0 = img_bgr.shape[:2]
    sx = sy = 1.0
    st = aturan.get("stretch", {})
    if st.get("aktif"):
        tw, th = st.get("ukuran", [640, 640])
        img_bgr = cv2.resize(img_bgr, (int(tw), int(th)), interpolation=cv2.INTER_LINEAR)
        sx, sy = w0 / tw, h0 / th
    x0 = y0 = 0
    pm = aturan.get("potong_margin", {})
    if pm.get("aktif"):
        x0, y0, x1, y1 = jendela_tanpa_margin(img_bgr, pm.get("ambang_putih", 235), pm.get("min_porsi_putih", 0.985),
                                              pm.get("sisakan_px", 2), pm.get("min_potong_px", 4))
        img_bgr = img_bgr[y0:y1, x0:x1]
    info = {"ukuran_asli": [w0, h0], "skala": [sx, sy], "offset": [x0, y0], "ukuran_masuk_model": list(img_bgr.shape[1::-1])}
    return np.ascontiguousarray(img_bgr), info


def kembalikan_koordinat(xyxy: np.ndarray, info: dict) -> np.ndarray:
    """Kotak hasil deteksi (pada gambar hasil preprocessing) -> koordinat gambar asli."""
    xyxy = np.asarray(xyxy, dtype=float).reshape(-1, 4).copy()
    ox, oy = info["offset"]
    sx, sy = info["skala"]
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] + ox) * sx
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] + oy) * sy
    return xyxy


def apakah_grayscale(img_bgr: np.ndarray, ambang: float = 2.0) -> bool:
    """True bila ketiga kanal hampir sama (gambar abu-abu)."""
    if img_bgr.ndim == 2:
        return True
    b, g, r = (img_bgr[:, :, i].astype(np.int16) for i in range(3))
    return max(np.abs(r - g).mean(), np.abs(g - b).mean(), np.abs(r - b).mean()) < ambang
