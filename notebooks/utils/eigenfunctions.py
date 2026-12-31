"""Autofunciones no lineales de TDV (Kobler et al., sección 5.6, ec. 12).

https://arxiv.org/abs/2006.08789
https://github.com/VLOGroup/tdv/blob/master/eigenfunctions.py

Desde la raíz del proyecto, python notebooks/utils/eigenfunctions.py reproduce
la configuración de face.jpg y TDV RGB. Usa --help para cambiar el experimento.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.filters import gaussian
from torch.nn.functional import pad as pad_tensor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tdv.ddr import TDV

# VLOGroup ejecuta el bucle desde j=0 hasta j=1000, ambos incluidos.
DEFAULT_STEPS = 1001


def load_regularizer(checkpoint, device):
    """Extrae solo R. Los archivos resume incluyen el estado aleatorio de NumPy."""
    with torch.serialization.safe_globals([
        np.ndarray, np.dtype, np._core.multiarray._reconstruct,
        np.dtypes.UInt32DType, np.dtypes.Float64DType,
    ]):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = ck["config"]["R"]
    if config["type"] != "tdv" or config["config"]["in_channels"] not in (1, 3):
        raise ValueError("Se necesita un regularizador TDV en gris o RGB.")
    regularizer = TDV(config["config"])
    weights = {k[2:]: v for k, v in ck["model"].items() if k.startswith("R.")}
    regularizer.load_state_dict(weights, strict=True)
    return regularizer.to(device).eval().requires_grad_(False)


def load_image(path, channels, crop=None):
    """Devuelve [1,C,H,W] en [0,1]. En gris se promedia RGB como en VLOGroup."""
    with Image.open(path) as image:
        if crop is not None:
            if not 0 < crop <= min(image.size):
                raise ValueError("El recorte debe ser positivo y caber en la imagen.")
            x, y = (image.width - crop) // 2, (image.height - crop) // 2
            image = image.crop((x, y, x + crop, y + crop))
        if image.mode.startswith("I;16"):
            data = np.asarray(image, dtype=np.float32) / 65535
            data = np.repeat(data[..., None], channels, axis=2)
        else:
            data = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
            if channels == 1:
                data = data.mean(axis=2, keepdims=True)
    return torch.from_numpy(data).permute(2, 0, 1).unsqueeze(0).contiguous()


def _initialize(image, pad):
    if not pad:
        return image
    padded = pad_tensor(image, (pad,) * 4, mode="replicate")
    mask = np.zeros(padded.shape[-2:], dtype=np.float32)
    margin = pad // 2
    mask[margin:mask.shape[0]-margin, margin:mask.shape[1]-margin] = 1
    mask = gaussian(mask, sigma=pad // 4)
    return padded * torch.as_tensor(mask, device=image.device, dtype=image.dtype)


def objective(regularizer, x):
    """MSE del residuo en todo el dominio, con un autovalor común a los canales."""
    g = regularizer.grad(x)
    eigenvalue = (g * x).sum() / x.square().sum()
    loss = (g - eigenvalue * x).square().mean()
    return loss, eigenvalue, g


@torch.enable_grad()
def calcular_autofuncion(regularizer, image, iters=DEFAULT_STEPS, tau=0.05, pad=50):
    """Nesterov proyectado. Devuelve la imagen sin margen y el historial sobre el dominio extendido."""
    if iters < 1 or not math.isfinite(tau) or tau <= 0:
        raise ValueError("iters y tau deben ser positivos y finitos.")
    if pad < 0:
        raise ValueError("El margen debe ser no negativo.")
    if image.ndim != 4 or image.shape[:2] != (1, regularizer.in_channels):
        raise ValueError("Se espera una imagen [1,C,H,W] compatible con el checkpoint.")
    if not torch.isfinite(image).all() or image.min() < 0 or not 0 < image.max() <= 1:
        raise ValueError("Se requiere una imagen finita, no nula y en [0,1].")

    x = previous = _initialize(image.detach(), pad)
    history = []

    @torch.no_grad()
    def record(step):
        loss, eigenvalue, g = objective(regularizer, x)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Objetivo no finito en el paso {step}. Prueba reducir --tau.")
        grad_mse = g.square().mean().item()
        relative = math.sqrt(loss.item() / grad_mse) if grad_mse > 0 else None
        history.append(dict(step=step, mse=loss.item(), eigenvalue=eigenvalue.item(),
                            residual_over_grad_norm=relative))
        print(f"{step:4d}/{iters} | MSE={loss.item():.6e} | Lambda={eigenvalue.item():+.6e}",
              flush=True)

    record(0)
    for j in range(iters):
        extrapolated = x + ((j - 1) / (j + 2)) * (x - previous)
        extrapolated.requires_grad_(True)
        # Diferenciar a través de R.grad es esencial para minimizar la ec. (12).
        loss = objective(regularizer, extrapolated)[0]
        (direction,) = torch.autograd.grad(loss, extrapolated)
        with torch.no_grad():
            previous, x = x, (extrapolated - tau * direction).clamp(0, 1)
        if (j + 1) % 25 == 0 or j + 1 == iters:
            record(j + 1)

    if pad:
        x = x[..., pad:-pad, pad:-pad].contiguous()
    return x, history


def pixels(x):
    array = x[0].permute(1, 2, 0).detach().cpu().numpy()
    return array[..., 0] if array.shape[2] == 1 else array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / "data/examples/face.jpg")
    parser.add_argument("--checkpoint", type=Path, default=(
        ROOT / "checkpoints/inferencia/gg_sigma25_100k/tdv3-3-25-f32-color.pth"))
    parser.add_argument("--iters", type=int, default=DEFAULT_STEPS, help="Número de actualizaciones")
    parser.add_argument("--tau", "--lr", type=float, default=0.05, help="Paso de Nesterov")
    parser.add_argument("--pad", type=int, default=50, help="Margen suavizado (0 para omitirlo)")
    parser.add_argument("--crop", type=int, help="Lado del recorte central en píxeles")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/results/eigenfunctions",
                        help="Directorio base de los resultados")
    args = parser.parse_args()

    regularizer = load_regularizer(args.checkpoint, args.device)
    image = load_image(args.image, regularizer.in_channels, args.crop).to(args.device)
    print(f"{args.checkpoint} | {args.device} | {tuple(image.shape)}", flush=True)
    eigen, history = calcular_autofuncion(regularizer, image, args.iters, args.tau, args.pad)
    if history[-1]["mse"] >= history[0]["mse"]:
        print("Aviso: el residuo no disminuyó. Prueba reducir --tau.")

    label = f"crop{args.crop}" if args.crop else "full"
    folder = (args.output / args.checkpoint.parent.name / args.checkpoint.stem
              / f"{args.image.stem}_{label}")
    folder.mkdir(parents=True, exist_ok=True)
    result = pixels(eigen)
    np.save(folder / "eigenfunction.npy", result)
    comparison = np.concatenate([pixels(image), result], axis=1)
    for name, array in [("eigenfunction", result), ("comparison", comparison)]:
        Image.fromarray(np.rint(array * 255).astype(np.uint8)).save(folder / f"{name}.png")
    report = dict(image=str(args.image.resolve()), checkpoint=str(args.checkpoint.resolve()),
                  shape=list(result.shape), device=args.device, crop=args.crop, pad=args.pad,
                  iters=args.iters, tau=args.tau, history_padded=history)
    (folder / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Resultados en {folder}")


if __name__ == "__main__":
    main()
