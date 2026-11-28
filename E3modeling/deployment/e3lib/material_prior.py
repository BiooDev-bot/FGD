"""Modul atensi berpanduan prior material untuk E3 (port dari workflow/xray_common/material_prior.py).

Flow FGD halaman 5 (E3):
- Disisipkan di neck P3 dan P4 (YOLO26: keluaran layer 16 dan 19).
- Atensi channel (reduction ratio 16) dan atensi spasial.
- Prior material diambil dari warna input pseudo-color (oranye = organik, biru = logam/anorganik).

Dasar literatur: ZPGNet (Chen dkk., 2023) - warna X-Ray mewakili material; DOAM (Wei dkk., 2020) - kesadaran
material + atensi membantu objek tertutup; CBAM - atensi channel lalu spasial; Kisozi (2026) - pembaruan
"gated residual" agar fitur asli YOLO26 tetap terjaga.

Analogi: prior material = "kacamata berwarna" bagi model. Model diberi tahu area mana yang kemungkinan logam
(biru/gelap) - tempat pistol, pisau, tang, gunting, kunci pas biasanya berada - dan area mana yang organik
(oranye). Atensi channel memilih "jenis ciri" yang penting, atensi spasial memilih "lokasi" yang penting.

Perhitungan identik dengan versi tim. Tambahan satu-satunya: ``rekam_peta`` (default mati) untuk menyimpan peta
atensi spasial terakhir, dipakai notebook & aplikasi untuk menunjukkan "ke mana model melihat".
PENTING: file ini ikut disalin ke folder deployment karena bobot E3 menyimpan nama kelas ``e3lib.material_prior``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.tasks import DetectionModel

N_PRIOR = 4
NAMA_PRIOR = ["organik (oranye)", "campuran (hijau)", "logam/anorganik (biru)", "padat (gelap)"]


@torch.no_grad()
def prior_material(x: torch.Tensor, ambang_latar: float = 0.92, ambang_gelap: float = 0.40) -> torch.Tensor:
    """Ubah gambar RGB (B,3,H,W) bernilai 0..1 menjadi 4 peta prior material (B,4,H,W).

    - organik  : warna hangat/oranye  -> R jauh di atas B
    - campuran : warna hijau          -> G di atas R dan B
    - logam    : warna biru           -> B di atas R dan G
    - padat    : piksel gelap (serapan tinggi), hanya bila rata-rata < ambang_gelap
                 (abu padding 114/255 = 0,45 sengaja tidak dihitung padat)
    Latar putih (semua kanal > ambang_latar) dianggap kosong (prior = 0).
    """
    x = x.float()
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    terkecil = torch.minimum(torch.minimum(r, g), b)
    isi = (terkecil < ambang_latar).float()
    organik = (r - b).clamp(0, 1) * isi
    campuran = (g - torch.maximum(r, b)).clamp(0, 1) * isi
    logam = (b - torch.maximum(r, g)).clamp(0, 1) * isi
    rata = (r + g + b) / 3.0
    padat = ((ambang_gelap - rata) / ambang_gelap).clamp(0, 1) * isi
    return torch.cat([organik, campuran, logam, padat], 1)


class MaterialPriorAttention(nn.Module):
    """Pembungkus satu layer neck: keluaran layer diperkuat atensi channel + spasial.

    keluaran = y + gamma * (y * atensi_channel * atensi_spasial)
    gamma dimulai dari 0, sehingga di awal training model PERSIS sama dengan YOLO26n pra-latih;
    model sendiri yang belajar seberapa besar (dan ke arah mana) atensi dipakai.
    """

    MODE = ("penuh", "channel", "spasial", "tanpa_prior")

    def __init__(self, inner: nn.Module, channels: int, reduction: int = 16, kernel_spasial: int = 7, mode: str = "penuh"):
        super().__init__()
        if mode not in self.MODE:
            raise ValueError(f"mode atensi harus salah satu dari {self.MODE}")
        self.mode = mode
        self.inner = inner
        for attr in ("f", "i", "type", "np"):  # atribut yang dibutuhkan Ultralytics saat menjalankan layer berurutan
            if hasattr(inner, attr):
                setattr(self, attr, getattr(inner, attr))
        self.channels = channels
        hidden = max(channels // reduction, 4)
        # Atensi channel: rata-rata fitur global + rata-rata di area logam + rata-rata di area organik
        self.mlp = nn.Sequential(nn.Conv2d(3 * channels, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, channels, 1))
        # Atensi spasial: rata-rata & maksimum lintas channel + 4 peta prior material
        self.spasial = nn.Conv2d(2 + N_PRIOR, 1, kernel_spasial, padding=kernel_spasial // 2)
        self.gamma = nn.Parameter(torch.zeros(1))
        self._prior = None  # diisi otomatis oleh MaterialPriorDetectionModel tiap forward

    def forward(self, x):
        y = self.inner(x)
        prior = self._prior
        if prior is None:
            return y
        mode = getattr(self, "mode", "penuh")
        p = F.adaptive_avg_pool2d(prior.float(), y.shape[-2:])
        if mode == "tanpa_prior":
            p = torch.zeros_like(p)
        yf = y.float()
        eps = 1e-6
        m_logam = p[:, 2:3] + p[:, 3:4]  # area biru + area gelap = kandidat benda logam
        m_organik = p[:, 0:1]
        g_semua = yf.mean((2, 3), keepdim=True)
        g_logam = (yf * m_logam).sum((2, 3), keepdim=True) / (m_logam.sum((2, 3), keepdim=True) + eps)
        g_organik = (yf * m_organik).sum((2, 3), keepdim=True) / (m_organik.sum((2, 3), keepdim=True) + eps)
        if mode == "tanpa_prior":  # deskriptor channel ala CBAM: rata-rata + maksimum global
            g_logam = yf.amax((2, 3), keepdim=True)
            g_organik = torch.zeros_like(g_semua)
        desk = torch.cat([g_semua, g_logam, g_organik], 1).to(y.dtype)
        atensi_channel = torch.sigmoid(self.mlp(desk)) if mode != "spasial" else 1.0
        masuk_spasial = torch.cat([yf.mean(1, keepdim=True), yf.amax(1, keepdim=True), p], 1).to(y.dtype)
        atensi_spasial = torch.sigmoid(self.spasial(masuk_spasial)) if mode != "channel" else 1.0
        if getattr(self, "rekam_peta", False):  # hanya untuk visualisasi (notebook / aplikasi)
            self.peta_terakhir = {
                "spasial": atensi_spasial.detach().float().cpu() if torch.is_tensor(atensi_spasial) else None,
                "channel": atensi_channel.detach().float().cpu().flatten(1) if torch.is_tensor(atensi_channel) else None,
                "gamma": float(self.gamma.detach().float()),
            }
        return y + self.gamma.to(y.dtype) * (y * atensi_channel * atensi_spasial)


class MaterialPriorDetectionModel(DetectionModel):
    """DetectionModel YOLO biasa + pengisian prior material sebelum tiap forward."""

    def _predict_once(self, x, *args, **kwargs):
        moduls = [m for m in self.model if isinstance(m, MaterialPriorAttention)]
        if moduls:
            prior = prior_material(x)
            for m in moduls:
                m._prior = prior
        try:
            return super()._predict_once(x, *args, **kwargs)
        finally:
            for m in moduls:
                m._prior = None  # jangan sampai tensor ikut tersimpan di checkpoint


def _channels_keluar(layer: nn.Module) -> int:
    cv2 = getattr(layer, "cv2", None)
    conv = getattr(cv2, "conv", None)
    if isinstance(conv, nn.Conv2d):
        return conv.out_channels
    convs = [m for m in layer.modules() if isinstance(m, nn.Conv2d)]
    if not convs:
        raise ValueError("Tidak bisa menentukan jumlah channel keluaran layer.")
    return convs[-1].out_channels


def tambah_atensi_material(model: DetectionModel, layers=(16, 19), reduction: int = 16, kernel_spasial: int = 7,
                           mode: str = "penuh"):
    """Sisipkan MaterialPriorAttention ke layer-layer neck (default P3=16, P4=19 untuk YOLO26)."""
    perangkat = next(model.parameters()).device
    for idx in layers:
        layer = model.model[idx]
        if isinstance(layer, MaterialPriorAttention):
            continue
        c = _channels_keluar(layer)
        model.model[idx] = MaterialPriorAttention(layer, c, reduction, kernel_spasial, mode).to(perangkat)
    return model


def modul_atensi(model: nn.Module) -> list[tuple[str, MaterialPriorAttention]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, MaterialPriorAttention)]


def jumlah_parameter_atensi(model: nn.Module) -> int:
    return sum(sum(p.numel() for n, p in m.named_parameters() if not n.startswith("inner.")) for _, m in modul_atensi(model))


def rekam_peta_atensi(model: nn.Module, aktif: bool = True) -> None:
    """Nyalakan/matikan perekaman peta atensi spasial (untuk visualisasi)."""
    for _, m in modul_atensi(model):
        m.rekam_peta = aktif
        if not aktif and hasattr(m, "peta_terakhir"):
            del m.peta_terakhir
