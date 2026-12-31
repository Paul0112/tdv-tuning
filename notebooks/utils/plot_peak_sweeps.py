"""Compara CSV de CBSD68 sin cargar modelos. Sin argumentos usa los barridos de la presentación."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/results/entrenamiento_s20_bilevel/peaks"
BASELINE = ROOT / "docs/results/diagnosticos_3_100k/color/allplots.csv"


def read_curve(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        label = "P-P uniforme 100k" if path == BASELINE else reader.fieldnames[2]
        rows = sorted(reader, key=lambda r: float(r["peak"]), reverse=True)
    keys = ["peak", "PSNR entrada (dB)", "SSIM entrada", label, f"SSIM | {label}"]
    values = np.array([[float(r[k]) for k in keys] for r in rows])
    if not rows or not np.isfinite(values).all() or np.any(values[:, 0] <= 0) or len(set(values[:, 0])) != len(rows):
        raise ValueError(f"Barrido vacío, duplicado o no válido en {path}")
    return ("P-P S=10" if path == BASELINE else label), values


def plot(paths, output):
    curves = {}
    for path in paths:
        label, values = read_curve(Path(path))
        if not curves:
            reference = values[:, :3]
        elif not np.array_equal(values[:, 0], reference[:, 0]) or not np.allclose(
                values[:, 1:3], reference[:, 1:3], atol=1e-5, rtol=0):
            raise ValueError(f"Los peaks o las métricas de entrada no coinciden en {path}")
        if label in curves:
            raise ValueError(f"Etiqueta duplicada: {label}")
        curves[label] = values[:, 3:]

    peaks = reference[:, 0]
    styles = [("X", "-"), ("o", "--"), ("v", "-."), ("D", ":")]
    with plt.rc_context({"font.family": "serif", "font.size": 12}):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
        for i, ax in enumerate(axes):
            for j, (label, scores) in enumerate(curves.items()):
                marker, line = styles[j % len(styles)]
                ax.plot(peaks, scores[:, i], label=label, marker=marker, ls=line, lw=2)
            ax.plot(peaks, reference[:, i + 1], "k--", marker=".", alpha=.55, label="Entrada ruidosa")
            ax.set_xscale("log")
            ax.set_xticks(peaks, labels=[f"{p:g}" for p in peaks])
            ax.invert_xaxis()
            ax.set_xlabel("Peak Poisson")
            ax.set_ylabel(("PSNR medio (dB)", "SSIM medio")[i])
            ax.grid(color="#b5b5b5", linewidth=.7)
            ax.legend(loc="lower left", shadow=True, fontsize=10)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=200)
        plt.close(fig)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="*", type=Path, help="Un CSV por modelo, en orden de leyenda")
    parser.add_argument("--output", type=Path, default=OUTPUT / "comparison_peaks.png")
    args = parser.parse_args()
    paths = args.csv
    if not paths:
        baseline = OUTPUT / "s10.csv"
        paths = [baseline if baseline.exists() else BASELINE, OUTPUT / "s20.csv"]
        if (OUTPUT / "bilevel.csv").exists():
            paths.append(OUTPUT / "bilevel.csv")
    plot(paths, args.output)
