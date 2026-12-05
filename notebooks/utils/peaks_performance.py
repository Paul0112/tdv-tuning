"""PSNR y SSIM en CBSD68 frente al peak Poisson para un checkpoint.

Desde tdv-tuning:
python notebooks/utils/peaks_performance.py --checkpoint checkpoints/inferencia/pp_peak10_5k/best.pth
Añadir --poisson-train-peak 10 para adaptar lambda por peak_eval/peak_train.
Sin esa opcion se conserva lambda. CSV compatible con plot_peaks.py y JSON por imagen.
Protocolo: seed=1234+i, observacion y salida sin recorte, pesos fijos.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notebooks.utils.sigma_tuning import cbsd68_files, psnr
from tdv.model import VNet

PEAKS = (1000, 500, 100, 50, 20, 10, 5)


def tensor_ssim(x, y):
    x = x[0].detach().float().cpu().permute(1, 2, 0).numpy()
    y = y[0].detach().float().cpu().permute(1, 2, 0).numpy()
    return float(structural_similarity(x, y, data_range=1.0, channel_axis=-1))


def load_model(path, device, train_peak=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    config = ck["config"]
    fidelity = config["D"]["type"]
    channels = config["R"]["config"]["in_channels"]
    if config["R"]["type"] != "tdv" or channels not in (1, 3):
        raise ValueError("Se requiere un checkpoint TDV 2D gris o RGB.")
    if train_peak is not None:
        if not np.isfinite(train_peak) or train_peak <= 0:
            raise ValueError("El peak de entrenamiento debe ser positivo y finito.")
        if fidelity != "poisson":
            raise ValueError("El escalado de lambda requiere fidelidad Poisson.")
        if config["D"].get("config", {}).get("peak_scaling", "none") != "none":
            raise ValueError("El checkpoint ya declara escalado por peak.")
    vn = VNet(config, efficient=False)
    vn.load_state_dict(ck["model"], strict=True)
    return vn.to(device).eval(), {
        "path": str(path.resolve()), "iteration": ck.get("iteration"),
        "fidelity": fidelity, "channels": channels,
    }


@torch.no_grad()
def evaluate_peak(vn, files, peak, seed=1234, name="checkpoint"):
    """Una realizacion de ruido por imagen y peak para un unico modelo."""
    if not files or not np.isfinite(peak) or peak <= 0:
        raise ValueError("Se requieren imagenes y un peak positivo y finito.")
    parameter = next(vn.parameters())
    channels = vn.R.in_channels
    rows = []
    for i, path in enumerate(files):
        with Image.open(path) as image:
            y = np.asarray(image.convert("L" if channels == 1 else "RGB"), dtype=np.float32) / 255.0
        if channels == 1:
            y = y[..., None]
        clean_cpu = torch.from_numpy(np.ascontiguousarray(y.transpose(2, 0, 1)[None]))
        gen = torch.Generator(device="cpu").manual_seed(seed + i)
        noisy_cpu = torch.poisson(clean_cpu * peak, generator=gen) / peak
        clean = clean_cpu.to(device=parameter.device, dtype=parameter.dtype)
        noisy = noisy_cpu.to(device=parameter.device, dtype=parameter.dtype)
        row = {"name": Path(path).stem, "psnr_noisy": psnr(noisy, clean),
               "ssim_noisy": tensor_ssim(noisy, clean), "psnr": {}, "ssim": {}}

        restored = vn(noisy, noisy, peak=peak)[-1]
        if not torch.isfinite(restored).all():
            raise RuntimeError(f"Salida no finita: {name}, peak={peak:g}, imagen={path}")
        row["psnr"][name] = psnr(restored, clean)
        row["ssim"][name] = tensor_ssim(restored, clean)
        rows.append(row)
        print(f"peak={peak:g} [{i + 1}/{len(files)}] {Path(path).name}", flush=True)

    return {"peak": float(peak), "psnr_noisy": float(np.mean([r["psnr_noisy"] for r in rows])),
            "psnr": {name: float(np.mean([r["psnr"][name] for r in rows]))},
            "ssim_noisy": float(np.mean([r["ssim_noisy"] for r in rows])),
            "ssim": {name: float(np.mean([r["ssim"][name] for r in rows]))},
            "per_image": rows}


def save_outputs(report, output):
    methods = report["methods"]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["peak", "PSNR entrada (dB)", *methods,
                         "SSIM entrada", *[f"SSIM | {m}" for m in methods]])
        for row in report["results"]:
            writer.writerow([row["peak"], row["psnr_noisy"], *[row["psnr"][m] for m in methods],
                             row["ssim_noisy"], *[row["ssim"][m] for m in methods]])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/bsds500")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Archivo .pth a evaluar")
    parser.add_argument("--name", help="Etiqueta en CSV y graficos; por defecto nombre de carpeta/checkpoint")
    parser.add_argument("--poisson-train-peak", type=float,
                        help="Activa lambda_eval = lambda_checkpoint * peak_eval / peak_train")
    parser.add_argument("--peaks", type=float, nargs="+", default=PEAKS)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, help="Prefijo de salida JSON/CSV; por defecto deriva del checkpoint y escalado")
    args = parser.parse_args()
    if not all(np.isfinite(p) and p > 0 for p in args.peaks):
        parser.error("Todos los peaks deben ser positivos y finitos.")
    peaks = sorted(set(args.peaks), reverse=True)
    files = cbsd68_files(args.data)
    vn, checkpoint = load_model(args.checkpoint, args.device, args.poisson_train_peak)
    name = args.name or f"{args.checkpoint.parent.name}/{args.checkpoint.stem}"
    suffix = (f"scaled_from_peak{args.poisson_train_peak:g}"
              if args.poisson_train_peak is not None else "unscaled")
    output = args.output or ROOT / "docs/results/diagnosticos_1" / f"peaks_{args.checkpoint.parent.name}_{args.checkpoint.stem}_{suffix}"
    lambda_original = vn.lmbda.detach().clone()
    report = {"dataset": "CBSD68", "data": str(args.data.resolve()), "num_images": len(files),
              "seed": args.seed, "device": args.device, "clip_noisy": False,
              "poisson_prox": "stable_exact_v1",
              "clip_output": {name: False}, "methods": [name],
              "adapt_poisson_weights": args.poisson_train_peak is not None,
              "poisson_peak_train": args.poisson_train_peak,
              "lambda_checkpoint": lambda_original.item(),
              "checkpoints": {name: checkpoint}, "peaks": peaks, "results": []}
    for peak in peaks:
        with torch.no_grad():
            factor = peak / args.poisson_train_peak if args.poisson_train_peak is not None else 1.0
            scaled_lambda = lambda_original * factor
            if not np.isfinite(factor) or not torch.isfinite(scaled_lambda).all():
                raise ValueError("Lambda escalada no es finita.")
            vn.lmbda.copy_(scaled_lambda)
        try:
            row = evaluate_peak(vn, files, peak, args.seed, name)
            row.update(lambda_scale=factor, lambda_eval=vn.lmbda.item())
        finally:
            with torch.no_grad():
                vn.lmbda.copy_(lambda_original)
        report["results"].append(row)
        # Guardar cada peak para conservar resultados si se interrumpe la corrida.
        save_outputs(report, output)
        print(f"\npeak={peak:g} | entrada={row['psnr_noisy']:.2f} dB | SSIM={row['ssim_noisy']:.4f}", flush=True)
        print(f"  {name}: {row['psnr'][name]:.2f} dB | SSIM={row['ssim'][name]:.4f} | lambda={row['lambda_eval']:.6g}", flush=True)
    print(f"\nResultados: {output}.[json,csv]")


if __name__ == "__main__":
    main()
