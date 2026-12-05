import torch
import torch.utils.checkpoint as cp
import numpy as np
from .ddr import TDV


class Dataterm(torch.nn.Module):
    """
    Basic dataterm function
    """

    def __init__(self, config):
        super(Dataterm, self).__init__()

    def forward(self, x, *args):
        raise NotImplementedError

    def energy(self):
        raise NotImplementedError

    def prox(self, x, *args):
        raise NotImplementedError

    def grad(self, x, *args):
        raise NotImplementedError


class L2DenoiseDataterm(Dataterm):
    def __init__(self, config):
        super(L2DenoiseDataterm, self).__init__(config)
        self.eps = 1e-6

    def energy(self, x, z):
        return 0.5*(x-z)**2

    def prox(self, x, z, tau):
        return (x + tau * z) / (1 + tau) 

    def grad(self, x, z):
        return x-z


class PoissonDenoiseDataterm(Dataterm):
    def __init__(self, config):
        super(PoissonDenoiseDataterm, self).__init__(config)

    def energy(self, x, z):
        x_s = torch.clamp(x, min= 1e-6)
        return x_s-z*torch.log(x_s)

    def prox(self, x, z, tau):
        b = x - tau
        d = b.square() + 4.0 * tau * z
        root = torch.sqrt(d)

        # casos borde
        positive = d > 0
        root = torch.sqrt(torch.where(positive, d, torch.ones_like(d)))
        root = torch.where(positive, root, torch.zeros_like(root))
        denominator = torch.where(b < 0, root - b, torch.ones_like(root))
        out = torch.where(b < 0, 2.0 * tau * z / denominator, 0.5 * (b + root))

        #out = 0.5 * (b + root)
        return torch.where(z == 0, torch.relu(b), out)
        #return out
    
    def grad(self, x, z):
        x_s = torch.clamp(x, min= 1e-6)
        return 1.0 - (z/x_s)
    

    
class VNet(torch.nn.Module):
    """
    Variational Network
    """

    def __init__(self, config, efficient=False):
        super(VNet, self).__init__()

        self.efficient = efficient
        
        self.S = config['S']
        self.noise_training = config.get('noise_training', {})
        dc = config['D']['config']
        self.peak_scaling = dc.get('peak_scaling', 'none')
        self.peak_reference = float(dc.get('peak_reference', 50.0))
        if self.peak_scaling not in ('none', 'relative') or not np.isfinite(self.peak_reference) or self.peak_reference <= 0:
            raise ValueError('Configuracion de escalado por peak invalida')
        if self.peak_scaling == 'relative' and config['D']['type'] != 'poisson':
            raise ValueError('El escalado relativo requiere fidelidad Poisson')

        # setup the stopping time
        if config['T_mode'] == 'fixed':
            self.register_buffer('T', torch.tensor(config['T']['init']))
        elif config['T_mode'] == 'learned':
            self.T = torch.nn.Parameter(torch.Tensor(1))
            self.reset_scalar(self.T, **config["T"])
            self.T.L_init = 1e+3
        else:
            raise RuntimeError('T_mode unknown!')

        if config['lambda_mode'] == 'fixed':
            self.register_buffer('lmbda', torch.tensor(config['lambda']['init']))
        elif config['lambda_mode'] == 'learned':
            self.lmbda = torch.nn.Parameter(torch.Tensor(1))
            self.reset_scalar(self.lmbda, **config["lambda"])
            self.lmbda.L_init = 1e+3
        else:
            raise RuntimeError('lambda_mode unknown!')

        # setup the regularization
        R_types = {
            'tdv': TDV,
        }
        self.R = R_types[config['R']['type']](config['R']['config'])

        # setup the dataterm
        self.use_prox = config['D']['config']['use_prox']
        D_types = {
            'denoise': L2DenoiseDataterm,
            'poisson': PoissonDenoiseDataterm,
        }
        self.D = D_types[config['D']['type']](config['D']['config'])

    def reset_scalar(self, scalar, init=1., min=0, max=1000):
        scalar.data = torch.tensor(init, dtype=scalar.dtype)
        # add a positivity constraint
        scalar.proj = lambda: scalar.data.clamp_(min, max)

    def forward(self, x, z, get_grad_R=False, peak=None):

        x_all = x.new_empty((self.S+1,*x.shape))
        x_all[0] = x
        if get_grad_R:
            grad_R_all = x.new_empty((self.S, *x.shape))

        # define the step size
        tau = self.T / self.S
        tau_D = self.lmbda / self.S
        if self.peak_scaling == 'relative':
            if peak is None:
                raise ValueError('Este checkpoint requiere peak en cada forward')
            peaks = torch.as_tensor(peak, device=x.device, dtype=x.dtype)
            if peaks.ndim == 1:
                peaks = peaks.reshape(-1, *([1] * (x.ndim - 1)))
            if not torch.isfinite(peaks).all() or (peaks <= 0).any():
                raise ValueError('peak debe ser positivo y finito')
            tau_D = tau_D * (peaks / self.peak_reference)
        for s in range(1,self.S+1):
            # compute a single step
            if self.efficient and x.requires_grad:
                grad_R = cp.checkpoint(self.R.grad, x)
            else:
                grad_R = self.R.grad(x)
            if self.use_prox:
                x = self.D.prox(x - tau * grad_R, z, tau_D)
            else:
                x = x - tau * grad_R - tau_D * self.D.grad(x, z)
            if get_grad_R:
                grad_R_all[s-1] = grad_R
            x_all[s] = x
        
        if get_grad_R:
            return x_all, grad_R_all
        else:
            return x_all

    def set_end(self, s):
        assert 0 < s
        self.S = s

    def extra_repr(self):
        s = "S={S}"
        return s.format(**self.__dict__)
