"""Reconstrucción TDV y residuo firmado x-z para imágenes con ruido real o Poisson simulado.

Ejemplo desde la raíz del repositorio
    python notebooks/utils/reconstruct.py --checkpoint modelo/last.pth --images a.png b.jpg --peaks 5 50 1000

Por defecto, cada imagen se usa como referencia limpia para simular ruido Poisson.
Con --observed, la imagen ya es la observación y el peak se pasa al modelo.
Los PNG son vistas en 8 bits. arrays.npz guarda z, x, residual y, si se conoce,
reference en float32 sin recorte de intensidades. En residual.png, el gris medio
representa cero y cada canal se escala de -limit a +limit.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notebooks.utils.eigenfunctions import load_image, pixels
from notebooks.utils.peaks_performance import load_model, psnr, tensor_ssim


@torch.no_grad()
def reconstruct(model, z, peak):
    """Recibe una observación NCHW en el dispositivo del modelo. No recorta los valores."""
    if not math.isfinite(peak) or peak <= 0:
        raise ValueError("El peak debe ser positivo y finito.")
    x = model(z, z, peak=peak)[-1]
    if not torch.isfinite(x).all():
        raise RuntimeError(f"Reconstrucción no finita para peak={peak}.")
    return x, x - z


def save_png(path, array):
    Image.fromarray(np.rint(array.clip(0, 1) * 255).astype(np.uint8)).save(path)


def process_image(model, info, path, peaks, output, seed, observed=False, limit=None):
    source = load_image(path, info["channels"])
    device = next(model.parameters()).device
    folder = output / path.stem / ("observed" if observed else "poisson")
    folder.mkdir(parents=True, exist_ok=True)
    if not observed:
        save_png(folder / "reference.png", pixels(source))
    for peak in peaks:
        # La realización no depende del checkpoint ni del orden del barrido.
        if observed:
            z = source
        else:
            rng = torch.Generator(device="cpu").manual_seed(seed)
            z = torch.poisson(source * peak, generator=rng) / peak
        z = z.to(device)
        x, residual = reconstruct(model, z, peak)
        arrays = dict(z=pixels(z), x=pixels(x), residual=pixels(residual))
        # Escala compartida entre modelos. 1/sqrt(peak) es sigma a intensidad 1.
        bound = limit if limit is not None else 2 / math.sqrt(peak)
        metrics = dict(image=str(path), checkpoint=info, steps=model.S, peak=peak,
                       peak_scaling=model.peak_scaling, peak_reference=model.peak_reference,
                       observed=observed, seed=None if observed else seed,
                       residual="x-z", residual_limit=bound,
                       residual_rms=float(np.sqrt(np.mean(arrays["residual"] ** 2))))
        if not observed:
            clean = source.to(device)
            arrays["reference"] = pixels(clean)
            if min(clean.shape[-2:]) >= 7:
                metrics.update(ssim_noisy=tensor_ssim(z, clean), ssim=tensor_ssim(x, clean))
            for key, image in (("psnr_noisy", z), ("psnr", x)):
                value = psnr(image, clean)
                metrics[key] = value if math.isfinite(value) else None
        dest = folder / f"peak_{str(peak).removesuffix('.0')}"
        dest.mkdir(exist_ok=True)
        np.savez_compressed(dest / "arrays.npz", **arrays)
        save_png(dest / "observation.png", arrays["z"])
        save_png(dest / "reconstruction.png", arrays["x"])
        save_png(dest / "residual.png", 0.5 + arrays["residual"] / (2 * bound))
        (dest / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False),
                                            encoding="utf-8")
        print(dest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--images", "--image", required=True, nargs="+", type=Path)
    parser.add_argument("--peaks", "--peak", required=True, nargs="+", type=float)
    parser.add_argument("--observed", action="store_true",
                        help="Usa la entrada como z sin simular ruido. El peak solo controla la inferencia.")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--limit", type=float, help="Límite simétrico del PNG del residuo (por defecto 2/√peak).")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/results/reconstructions")
    args = parser.parse_args()
    if any(not math.isfinite(p) or p <= 0 for p in args.peaks):
        parser.error("Los peaks deben ser positivos y finitos.")
    if args.limit is not None and not 0 < args.limit < math.inf:
        parser.error("--limit debe ser positivo y finito.")
    if len({p.stem for p in args.images}) != len(args.images):
        parser.error("Dos entradas tienen el mismo nombre base. Usa directorios de salida distintos.")
    model, info = load_model(args.checkpoint, args.device)
    output = args.output / args.checkpoint.parent.name / args.checkpoint.stem
    for path in args.images:
        process_image(model, info, path, args.peaks, output, args.seed, args.observed, args.limit)


if __name__ == "__main__":
    main()
