"""Unified publication Matplotlib styling: English in Times New Roman, Chinese in SimSun."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

MODEL_COLORS: Dict[str, str] = {
    "mlp": "#2B5C8F",
    "cnn": "#D95F02",
    "vit": "#1B9E77",
}

MODEL_LABELS: Dict[str, str] = {
    "mlp": "MLP",
    "cnn": "CNN",
    "vit": "Transformer (ViT)",
}

MODEL_ORDER = ["mlp", "cnn", "vit"]


def _register_extra_fonts() -> None:
    """Register bundled or system Times New Roman / SimSun fonts if present."""
    candidate_dirs = [
        Path(__file__).resolve().parents[2] / "assets" / "fonts",
        Path("C:/Windows/Fonts"),
        Path("/usr/share/fonts"),
        Path.home() / ".local" / "share" / "fonts",
    ]
    target_files = {"times.ttf", "timesbd.ttf", "timesi.ttf", "simsun.ttc", "simsun.ttf"}
    for folder in candidate_dirs:
        if not folder.exists():
            continue
        for fpath in folder.rglob("*"):
            if fpath.is_file() and fpath.name.lower() in target_files:
                try:
                    fm.fontManager.addfont(str(fpath))
                except Exception:
                    pass


def apply_publication_style() -> None:
    """Apply clean, consistent styling with Times New Roman (EN) + SimSun (CN)."""
    _register_extra_fonts()
    available = {f.name for f in fm.fontManager.ttflist}
    candidates = [
        "Times New Roman",
        "SimSun",
        "NSimSun",
        "Songti SC",
        "Nimbus Roman",
        "Noto Serif CJK SC",
        "DejaVu Serif",
    ]
    font_list = [f for f in candidates if f in available] or ["DejaVu Serif"]
    plt.rcParams.update(
        {
            "font.family": font_list,
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.titlesize": 13.0,
            "figure.titleweight": "bold",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#CCCCCC",
            "grid.alpha": 0.45,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    """Export both vector PDF and 300-DPI PNG preview."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")
