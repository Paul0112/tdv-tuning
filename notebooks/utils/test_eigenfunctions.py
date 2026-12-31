"""Pruebas CPU de la ecuación (12) y del descenso proyectado de TDV."""
import unittest

import torch

from notebooks.utils.eigenfunctions import calcular_autofuncion, objective


class Cubic:
    """Gradiente de la energía sum(x**4)/4, con derivada conocida."""
    in_channels = 3

    def grad(self, x):
        return x ** 3


class EigenfunctionTest(unittest.TestCase):
    def setUp(self):
        self.image = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64).view(1, 3, 1, 1)

    def test_joint_rayleigh_and_derivative(self):
        x = self.image.requires_grad_()
        loss, lam, _ = objective(Cubic(), x)
        expected = x.pow(4).sum() / x.square().sum()
        torch.testing.assert_close(lam, expected)
        residual = x.pow(3) - expected * x
        # <residual,x> = 0 cancela el término que contiene la derivada de Lambda.
        derivative = 2 * residual * (3 * x.square() - expected) / x.numel()
        torch.testing.assert_close(torch.autograd.grad(loss, x)[0], derivative)

    def test_projected_nesterov(self):
        current = previous = self.image
        for momentum in (-0.5, 0.0, 0.25):
            z = current + momentum * (current - previous)
            lam = z.pow(4).sum() / z.square().sum()
            direction = 2 * (z.pow(3) - lam * z) * (3 * z.square() - lam) / z.numel()
            previous, current = current, (z - 0.3 * direction).clamp(0, 1)
        result, history = calcular_autofuncion(Cubic(), self.image, iters=3, tau=0.3, pad=0)
        torch.testing.assert_close(result, current)
        self.assertLess(history[-1]["mse"], history[0]["mse"])
        self.assertFalse(result.requires_grad)

    def test_crop_and_zero_input(self):
        image = self.image.expand(1, 3, 7, 9)
        result, _ = calcular_autofuncion(Cubic(), image, iters=1, pad=8)
        self.assertEqual(result.shape, image.shape)
        with self.assertRaises(ValueError):
            calcular_autofuncion(Cubic(), torch.zeros_like(image))


if __name__ == "__main__":
    unittest.main()
