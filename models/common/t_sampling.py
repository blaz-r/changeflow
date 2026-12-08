import torch

def genmask_sample(batch_size, device, a=0.2, eps=1e-6):
    u = torch.rand(batch_size, device=device).clamp_(eps, 1.0 - eps)
    s = a * torch.sqrt(u / (1.0 + a * a - u))
    t = 1.0 - s
    return t.clamp_(eps, 1.0 - eps)


def beta_sample(batch_size, device, b=0.6, eps=1e-6):
    u = torch.rand(batch_size, device=device).clamp_(eps, 1.0 - eps)
    t = 1.0 - (1.0 - u).pow(1.0 / b)
    return t.clamp_(eps, 1.0 - eps)
