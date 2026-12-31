"""Genera las tres figuras del punto 1 a partir de los historiales de Training-TDV."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "checkpoints" / "inferencia"
OUTPUT = ROOT / "docs" / "results" / "entrenamiento_s20_bilevel"
RUNS = {
    10: "pp_uniform_p5_100_s0_100k_resumable",
    20: "pp_uniform_p5_100_s0_S20_100k_resumable_gpu1",
}
STYLES = [("#1f77b4", "-", "X"), ("#ff7f0e", "--", "o"), ("#2ca02c", "-.", "v")]


def load_history(steps, folder):
    path = CHECKPOINTS / folder
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    expected = dict(steps=steps, poisson_peak=50, noise_range=[5, 100],
                    distribution="uniform", noise_type="poisson", dataterm="poisson",
                    channels=3)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"{folder}: se esperaba {key}={value}")
    history = json.loads((path / "history.json").read_text(encoding="utf-8"))
    if [row["iteration"] for row in history] != list(range(1000, 100001, 1000)):
        raise ValueError(f"{folder}: se esperaban 100 evaluaciones de 1k a 100k")
    return history


def plot(histories, key, ylabel):
    wide = key == "psnr"
    fig, ax = plt.subplots(figsize=(12 if wide else 5.9, 3.65), layout="constrained")
    for (label, rows), (color, line, marker) in zip(histories.items(), STYLES):
        ax.plot([r["iteration"] / 1000 for r in rows], [r[key] for r in rows],
                label=label, color=color, linestyle=line, linewidth=1.9,
                marker=marker, markersize=5.7, markevery=[0, *range(4, len(rows), 5)])
    ax.set(xlabel="Iteraciones de entrenamiento (miles)", ylabel=ylabel, xlim=(0, 101))
    ax.set_xticks(range(0, 101, 10 if wide else 20))
    ax.grid(color="#b5b5b5", linewidth=0.7)
    ax.legend(loc="lower right" if wide else "best", ncol=2 if wide else 1,
              framealpha=1, shadow=True, fontsize=13)
    fig.savefig(OUTPUT / f"{key}.png", dpi=200)
    plt.close(fig)


def main():
    histories = {rf"P-P $S={s}$": load_history(s, folder) for s, folder in RUNS.items()}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm",
                         "font.size": 13, "axes.labelsize": 15}):
        for key, label in [("psnr", "PSNR (dB)"), ("lambda", r"$\lambda$"), ("T", r"$T$")]:
            plot(histories, key, label)
    print(f"Figuras guardadas en {OUTPUT}")


if __name__ == "__main__":
    main()
