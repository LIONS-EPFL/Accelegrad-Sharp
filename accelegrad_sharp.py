"""AcceleGrad#"""

import math
from contextlib import contextmanager
import torch


@torch.compile
def zeropower_via_newtonschulz5(G, steps=5):
    shape = G.shape
    G = G.reshape(len(G), -1)
    X = G.bfloat16()
    if G.size(0) > G.size(1):
        X = X.T
    X = X / (X.norm() + 1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype).reshape(shape)


class Norm:
    """Norm backend providing an LMO direction and a dual norm.

    scaled_lmo_and_dual_norm(g, radius) returns
    (radius * LMO(g), radius * dual_norm(g)). Sharp and clipped updates
    sum the scaled dual norms across all parameters before scaling each LMO.
    """

    def __init__(self, *, normalized=True, max=False, steps=5):
        self.normalized = normalized
        self.max = max
        self.steps = steps

    def lmo(self, g):
        raise NotImplementedError

    def scaled_lmo_and_dual_norm(self, g, radius):
        """Return the radius-scaled LMO direction and dual norm magnitude."""
        raise NotImplementedError

    def sharp(self, g, radius=1.0):
        scaled_lmo, dual_norm = self.scaled_lmo_and_dual_norm(g, radius)
        return dual_norm * scaled_lmo


class Spectral(Norm):
    def _spectral(self, g):
        return zeropower_via_newtonschulz5(g, steps=self.steps)

    def _scale(self, g):
        scale = (g.shape[0] / g.shape[1]) ** 0.5 if self.normalized else g.shape[0] ** 0.5
        return max(1, scale) if self.max else scale

    def lmo(self, g):
        return 1.0 * self._scale(g) * self._spectral(g)

    def scaled_lmo_and_dual_norm(self, g, radius):
        scale = radius * ((g.shape[0] / g.shape[1]) ** 0.5
                          if self.normalized else g.shape[0] ** 0.5)
        if self.max:
            scale = max(radius, scale)
        scaled_lmo = scale * self._spectral(g)
        dual_norm = scale * torch.linalg.matrix_norm(g.reshape(len(g), -1), ord="nuc")
        return scaled_lmo, dual_norm


class SpectralConv(Spectral):
    def _scale(self, g):
        scale = ((g.shape[0] / g.shape[1]) ** 0.5
                 if self.normalized else g.shape[0] ** 0.5)
        scale /= g.shape[2] ** (g.ndim - 2)
        return max(1, scale) if self.max else scale

    def scaled_lmo_and_dual_norm(self, g, radius):
        flat = g.reshape(len(g), -1)
        out_channels, in_channels, k, _ = g.shape
        scale = radius * (out_channels / in_channels) ** 0.5 / (k ** 2)
        scaled_lmo = scale * self._spectral(flat).reshape(g.shape)
        dual_norm = scale * torch.linalg.matrix_norm(flat, ord="nuc")
        return scaled_lmo, dual_norm


class Sign(Norm):
    def lmo(self, g):
        return (1 / g.shape[1]) * g.sign() if self.normalized else g.sign()

    def scaled_lmo_and_dual_norm(self, g, radius):
        scale = radius / g.size(1) if self.normalized else radius
        return scale * g.sign(), scale * g.abs().sum()


class ColNorm(Norm):
    def __init__(self, normalized=False, transpose=False, steps=5):
        super().__init__(normalized=normalized, steps=steps)
        self.transpose = transpose

    def lmo(self, g):
        eps = 1e-8
        if self.transpose:
            g = g.transpose(0, 1)
        rms_values = (1 / math.sqrt(g.size(0))) * torch.sqrt(torch.sum(g ** 2, dim=0, keepdim=True))
        if self.normalized:
            rms_values *= g.size(1)
        g = g / (rms_values + eps)
        if self.transpose:
            g = g.transpose(0, 1)
        return g

    def init(self, w):
        dtype = w.data.dtype
        device = w.data.device
        tmp = torch.empty_like(w.data, device="cpu", dtype=torch.float32)
        if self.transpose:
            tmp = tmp.transpose(0, 1)
        torch.nn.init.normal_(tmp)
        tmp /= tmp.norm(dim=0, keepdim=True).clamp_min(1e-8)
        tmp *= math.sqrt(tmp.size(0))
        if self.normalized:
            tmp /= tmp.size(1)
        if self.transpose:
            tmp = tmp.transpose(0, 1)
        w.data.copy_(tmp.to(device=device, dtype=dtype))
        return w


    def scaled_lmo_and_dual_norm(self, g, radius):
        matrix = g.transpose(0, 1) if self.transpose else g
        scale = math.sqrt(matrix.size(0))
        if self.normalized:
            scale /= matrix.size(1)
        dual_norm = scale * matrix.norm(dim=0).sum()
        return radius * self.lmo(g), radius * dual_norm


class RowNorm(Norm):
    def __init__(self, normalized=True, transpose=False, steps=5):
        super().__init__(normalized=normalized, steps=steps)
        self.transpose = transpose

    def lmo(self, g):
        eps = 1e-8
        if self.transpose:
            g = g.transpose(0, 1)
        rms_values = torch.sqrt(torch.sum(g ** 2, dim=-1, keepdim=True))
        if self.normalized:
            rms_values *= math.sqrt(g.size(-1))
        g = g / (rms_values + eps)
        if self.transpose:
            g = g.transpose(0, 1)
        return g

    def init(self, w):
        dtype = w.data.dtype
        device = w.data.device
        tmp = torch.empty_like(w.data, device="cpu", dtype=torch.float32)
        if self.transpose:
            tmp = tmp.transpose(0, 1)
        torch.nn.init.normal_(tmp)
        tmp /= tmp.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        if self.normalized:
            tmp /= math.sqrt(tmp.size(-1))
        if self.transpose:
            tmp = tmp.transpose(0, 1)
        w.data.copy_(tmp.to(device=device, dtype=dtype))
        return w


    def scaled_lmo_and_dual_norm(self, g, radius):
        matrix = g.transpose(0, 1) if self.transpose else g
        scale = 1 / math.sqrt(matrix.size(-1)) if self.normalized else 1.0
        dual_norm = scale * matrix.norm(dim=-1).sum()
        return radius * self.lmo(g), radius * dual_norm


class BiasRMS(Norm):
    def lmo(self, g):
        return g / (torch.sqrt(torch.mean(g**2, dim=0, keepdim=True)) + 1e-8)

    def scaled_lmo_and_dual_norm(self, g, radius):
        scale = radius * g.numel() ** 0.5
        norm = g.norm()
        return scale * g / norm.clamp_min(1e-12), scale * norm


NORM_BACKENDS = {
    "Spectral": Spectral,
    "SpectralConv": SpectralConv,
    "Sign": Sign,
    "BiasRMS": BiasRMS,
    "ColNorm": ColNorm,
    "RowNorm": RowNorm,
}


class AcceleGradSharp(torch.optim.Optimizer):
    """AcceleGrad# with coupled query x, geometry iterate y, and adaptive anchor z.

    Model parameters store x_{t+1}.
    State stores y_t, z_t, and the adaptive anchor accumulator.
    """

    def __init__(self, params, lr=1e-3, *, alpha_schedule=None,
                 geometry_mode="clipped", anchor_lr=None, accumulator_init=0.0,
                 accumulation_power=0.0, anchor_eps=1e-8, anchor_clip=None,
                 geometry_clip=None, state_dtype=None, ns_steps=5):
        if lr < 0 or (anchor_lr is not None and anchor_lr < 0):
            raise ValueError("Learning rates must be nonnegative")
        if accumulator_init < 0 or anchor_eps < 0:
            raise ValueError("Accumulator initialization and epsilon must be nonnegative")
        if accumulator_init == 0 and anchor_eps == 0:
            raise ValueError("A positive accumulator initialization or epsilon is required")
        if geometry_mode not in ("sharp", "clipped"):
            raise ValueError("geometry_mode must be sharp, or clipped")
        if any(c is not None and c <= 0 for c in (anchor_clip, geometry_clip)):
            raise ValueError("Clipping thresholds must be positive or None")
        if geometry_mode != "clipped" and geometry_clip is not None:
            raise ValueError("geometry_clip requires clipped geometry")
        if geometry_mode == "clipped" and geometry_clip is None:
            raise ValueError("clipped geometry requires geometry_clip")
        self.alpha_schedule = alpha_schedule
        self.geometry_mode = geometry_mode
        self.anchor_lr = anchor_lr
        self.accumulator_init = accumulator_init
        self.accumulation_power = accumulation_power
        self.anchor_eps = anchor_eps
        self.anchor_clip = anchor_clip
        self.geometry_clip = geometry_clip
        self.state_dtype = state_dtype
        self.t = 0
        super().__init__(params, dict(lr=lr, scale=1.0, norm="Spectral",
                                     norm_kwargs={}, ns_steps=ns_steps))
        seen = set()
        for group in self.param_groups:
            if group["norm"] not in NORM_BACKENDS:
                raise ValueError(f"Unsupported geometry: {group['norm']}")
            if group["norm_kwargs"].get("steps", group["ns_steps"]) < 1:
                raise ValueError("Newton–Schulz steps must be positive")
            for param in group["params"]:
                if not param.requires_grad or id(param) in seen:
                    raise ValueError("Groups must contain unique trainable parameters")
                seen.add(id(param))
        self.init_states()

    def alpha_t(self, t):
        value = float(t) if self.alpha_schedule is None else float(self.alpha_schedule(t))
        if value <= 0:
            raise ValueError("Coupling coefficients must be positive")
        return value

    @torch.no_grad()
    def init_states(self):
        self.t = 0
        for group in self.param_groups:
            for p in group["params"]:
                x = p.detach().to(dtype=self.state_dtype or p.dtype)
                self.state[p].update(y=x.clone(), z=x.clone(),
                                     v=torch.full_like(x, self.accumulator_init))

    def _backend(self, group):
        kwargs = dict(steps=group["ns_steps"])
        kwargs.update(group["norm_kwargs"])
        return NORM_BACKENDS[group["norm"]](**kwargs)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        entries = [(p, p.grad.detach().to(dtype=self.state_dtype or p.dtype), group)
                   for group in self.param_groups for p in group["params"]
                   if p.grad is not None]
        if not entries:
            return loss
        # Clip anchor gradients separately from the geometry direction.
        anchor_clip_factor = 1.0
        if self.anchor_clip is not None:
            grad_norm = torch.stack([g.square().sum() for _, g, _ in entries]).sum().sqrt()
            anchor_clip_factor = (self.anchor_clip / grad_norm.clamp_min(1e-12)).clamp(max=1.0)
        lmos_and_dual_norms = [
            self._backend(group).scaled_lmo_and_dual_norm(g, group["scale"])
            for _, g, group in entries
        ]
        # Product geometry uses one global magnitude for every parameter.
        global_dual_norm = torch.stack([
            dual_norm for _, dual_norm in lmos_and_dual_norms
        ]).sum()
        magnitude = global_dual_norm
        if self.geometry_mode == "clipped":
            magnitude = magnitude.clamp(max=self.geometry_clip)
        directions = [magnitude * scaled_lmo for scaled_lmo, _ in lmos_and_dual_norms]
        alpha = self.alpha_t(self.t + 1)
        for (p, g, group), direction in zip(entries, directions):
            state = self.state[p]
            u = anchor_clip_factor * g
            state["v"].addcmul_(u, u, value=alpha ** self.accumulation_power)
            anchor_lr = group["lr"] if self.anchor_lr is None else self.anchor_lr
            if self.anchor_eps == 0:
                state["z"].addcdiv_(u, state["v"].sqrt(), value=-anchor_lr * alpha)
            else:
                adapted_g = u / (state["v"].sqrt() + self.anchor_eps)
                state["z"] = state["z"] - anchor_lr * alpha * adapted_g
            x = p.detach().to(dtype=self.state_dtype or p.dtype)
            if self.geometry_mode in ("sharp", "clipped"):
                state["y"].copy_(x - group["lr"] * direction)
            else:
                state["y"] = x - group["lr"] * group["scale"] * direction
        # Couple the updated anchor z and geometry iterate y into the next query.
        tau_next = 1.0 / self.alpha_t(self.t + 2)
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                p.copy_(tau_next * state["z"] + (1.0 - tau_next) * state["y"])
        self.t += 1
        return loss

    _config_keys = ("geometry_mode", "anchor_lr", "accumulator_init",
                    "accumulation_power", "anchor_eps", "anchor_clip",
                    "geometry_clip", "state_dtype")

    def state_dict(self):
        result = super().state_dict()
        result.update(iteration=self.t,
                      config={key: getattr(self, key) for key in self._config_keys})
        # Callables are supplied by the caller when restoring the optimizer.
        return result

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        for key, value in state_dict["config"].items():
            setattr(self, key, value)
        for group, saved_group in zip(self.param_groups, state_dict["param_groups"]):
            for p, key in zip(group["params"], saved_group["params"]):
                for name in ("y", "z", "v"):
                    self.state[p][name] = state_dict["state"][key][name].to(
                        device=p.device, dtype=self.state_dtype or p.dtype).clone()
        self.t = state_dict["iteration"]

    @contextmanager
    def evaluation_parameters(self):
        """Temporarily evaluate y, restoring query parameters on exit."""
        with torch.no_grad():
            backup = [(p, p.detach().clone()) for group in self.param_groups for p in group["params"]]
            for p, _ in backup:
                p.copy_(self.state[p]["y"])
        try:
            yield
        finally:
            with torch.no_grad():
                for p, value in backup:
                    p.copy_(value)
