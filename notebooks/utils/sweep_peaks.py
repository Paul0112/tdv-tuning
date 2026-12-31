"""Barrido Poisson en CBSD68 para un único checkpoint RGB de Training-TDV."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notebooks.utils.peaks_performance import cbsd68_files, evaluate_peak, load_model, save_outputs

OUTPUT = ROOT / "docs/results/entrenamiento_s20_bilevel/peaks"
PEAKS = (5, 10, 20, 30, 50, 100, 500, 1000)


def sweep(checkpoint, data=ROOT / "data/bsds500", device="cuda", output=None, name=None):
    """Devuelve las métricas por peak y guarda CSV y detalle por imagen tras cada evaluación."""
    model, info = load_model(Path(checkpoint), device)
    if info["channels"] != 3:
        raise ValueError("CBSD68 requiere un checkpoint RGB.")
    files = cbsd68_files(data)
    label = name or f"P-P S={model.S}"
    if not name and (info["fidelity"] != "poisson" or model.peak_scaling != "relative"):
        raise ValueError("Para otro tipo de modelo indica --name y --output.")
    if output is None:
        if info["iteration"] != 100000 or name or model.peak_reference != 50:
            raise ValueError("Indica --output para separar este experimento de los P-P de 100k.")
        output = OUTPUT / f"s{model.S}.csv"
    output = Path(output)
    report = dict(dataset="CBSD68", num_images=len(files), seed=1234, device=str(device),
                  methods=[label], checkpoints={label: info}, steps=model.S,
                  peak_scaling=model.peak_scaling, peak_reference=model.peak_reference,
                  peaks=PEAKS, results=[])
    for peak in PEAKS:
        # VNet aplica internamente lambda * peak / 50 en los P-P uniformes.
        row = evaluate_peak(model, files, peak, seed=report["seed"], name=label)
        report["results"].append(row)
        save_outputs(report, output)
        print(f"{label} | peak={peak} | PSNR={row['psnr'][label]:.4f} dB | "
              f"SSIM={row['ssim'][label]:.5f}", flush=True)
    print(output.with_suffix(".csv"))
    return report["results"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data/bsds500",
                        help="Directorio con cbsd68.txt e images/val/")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, help="CSV de salida. Se escribe también un JSON homónimo.")
    parser.add_argument("--name", help="Etiqueta de la curva en el CSV")
    sweep(**vars(parser.parse_args()))
