"""Fixed per-layer projection bases for all-token supervision in a low-dimensional subspace."""

from __future__ import annotations

import functools
import hashlib
import math
import os
from dataclasses import dataclass

import torch

KINDS = ("teacher_pca", "gap_pca", "random")
ORTHONORMAL_TOL = 1e-4
RANDOM_LAYER_STRIDE = 1000
ENV_FILE = "TOKSEL_PROJ_FILE"
ENV_RANK = "TOKSEL_PROJ_RANK"


class MomentAccumulator:
    """Per-layer sum and sum of outer products of streamed states, in float64."""

    def __init__(self, n_layers: int, d: int) -> None:
        self.n_layers = n_layers
        self.d = d
        self.count = 0
        self._sum: torch.Tensor | None = None
        self._outer: torch.Tensor | None = None

    def update(self, x: torch.Tensor) -> None:
        if x.dim() != 3 or x.shape[0] != self.n_layers or x.shape[2] != self.d:
            raise ValueError(f"expected states ({self.n_layers}, n, {self.d}), got {tuple(x.shape)}")
        x64 = x.detach().double()
        if self._sum is None:
            self._sum = torch.zeros(self.n_layers, self.d, dtype=torch.float64, device=x64.device)
            self._outer = torch.zeros(self.n_layers, self.d, self.d, dtype=torch.float64, device=x64.device)
        self._sum += x64.sum(dim=1)
        self._outer += torch.bmm(x64.transpose(1, 2), x64)
        self.count += x64.shape[1]

    def _require_data(self) -> None:
        if self.count == 0:
            raise ValueError("no states accumulated")

    def mean(self) -> torch.Tensor:
        self._require_data()
        return self._sum / self.count

    def second_moment(self) -> torch.Tensor:
        self._require_data()
        return self._outer / self.count

    def covariance(self) -> torch.Tensor:
        mean = self.mean()
        return self.second_moment() - torch.einsum("li,lj->lij", mean, mean)


def top_eigvecs(mat: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-r eigenvectors (L, D, r) and eigenvalues (L, r), descending, of symmetric matrices (L, D, D)."""
    sym = 0.5 * (mat.double() + mat.double().transpose(-1, -2))
    vals, vecs = torch.linalg.eigh(sym)
    vals, vecs = vals.flip(-1), vecs.flip(-1)
    return vecs[..., :r].contiguous(), vals[..., :r].contiguous()


def random_orthonormal(n_layers: int, d: int, r: int, seed: int) -> torch.Tensor:
    """Per layer, the sign-fixed Q factor of a CPU-seeded Gaussian d x r matrix (float64)."""
    layers = []
    for layer in range(n_layers):
        gen = torch.Generator(device="cpu").manual_seed(seed * RANDOM_LAYER_STRIDE + layer)
        q, rr = torch.linalg.qr(torch.randn(d, r, generator=gen, dtype=torch.float64))
        signs = torch.sign(torch.diagonal(rr))
        signs[signs == 0] = 1.0
        layers.append(q * signs)
    return torch.stack(layers)


def energy_fraction(basis: torch.Tensor, moment: torch.Tensor) -> torch.Tensor:
    """trace(B^T M B) / trace(M) per layer (L,); NaN where trace(M) == 0."""
    m = moment.double()
    b = basis.to(device=m.device, dtype=torch.float64)
    kept = torch.einsum("ldr,lde,ler->l", b, m, b)
    total = torch.diagonal(m, dim1=-2, dim2=-1).sum(-1)
    return torch.where(total == 0, torch.full_like(total, math.nan), kept / total)


def project_scaled(h: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """sqrt(r / D) * (h @ B) per layer: (..., L, D) -> (..., L, r), computed and returned in at least float32."""
    d, r = basis.shape[-2], basis.shape[-1]
    dtype = torch.promote_types(h.dtype, torch.float32)
    b = basis.to(device=h.device, dtype=dtype)
    # The actor's rep forward runs under bf16 autocast, which would run this matmul in bf16 despite the casts.
    with torch.autocast(device_type=h.device.type, enabled=False):
        return torch.einsum("...ld,ldr->...lr", h.to(dtype), b) * math.sqrt(r / d)


def basis_sha256(basis: torch.Tensor) -> str:
    """SHA-256 of the basis as contiguous float32 bytes."""
    data = basis.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def save_basis(
    path: str,
    *,
    kind: str,
    basis: torch.Tensor,
    eigvals: torch.Tensor | None,
    mean: torch.Tensor | None,
    layers: list[int],
    source: dict,
    seed: int | None,
) -> str:
    """Write a basis file (atomically) and return the basis hash."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    b32 = basis.detach().to(device="cpu", dtype=torch.float32).contiguous()
    digest = basis_sha256(b32)
    payload = {
        "kind": kind,
        "basis": b32,
        "eigvals": None if eigvals is None else eigvals.detach().to(device="cpu", dtype=torch.float32),
        "mean": None if mean is None else mean.detach().to(device="cpu", dtype=torch.float32),
        "layers": list(layers),
        "source": dict(source),
        "seed": seed,
        "d_model": int(b32.shape[-2]),
        "r_max": int(b32.shape[-1]),
        "sha256": digest,
    }
    tmp = f"{path}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return digest


def load_basis(path: str) -> dict:
    """Read a basis file; ValueError if its hash or orthonormality does not hold."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    basis = payload["basis"]
    if basis_sha256(basis) != payload["sha256"]:
        raise ValueError(f"{path}: basis hash does not match the stored sha256")
    b = basis.double()
    gram = b.transpose(-1, -2) @ b
    err = (gram - torch.eye(b.shape[-1], dtype=torch.float64)).abs().max().item()
    if err > ORTHONORMAL_TOL:
        raise ValueError(f"{path}: basis is not orthonormal (max |B^T B - I| = {err:.3g})")
    return payload


# --- training-time projection: configured per process from the environment -------------------------------


@dataclass(frozen=True)
class Projection:
    """The first `rank` columns of a basis file, as every training process uses them."""

    path: str
    rank: int
    sha256: str
    layers: tuple[int, ...]
    d_model: int
    basis: torch.Tensor  # float32, (L, D, rank)


@functools.lru_cache(maxsize=4)
def _load_projection(path: str, rank: int) -> Projection:
    payload = load_basis(path)
    r_max = payload["basis"].shape[-1]
    if not 1 <= rank <= r_max:
        raise ValueError(f"{ENV_RANK}={rank} must be in 1..{r_max} for {path}")
    return Projection(path=path, rank=rank, sha256=payload["sha256"], layers=tuple(payload["layers"]),
                      d_model=int(payload["basis"].shape[-2]),
                      basis=payload["basis"][..., :rank].contiguous())


def env_projection() -> Projection | None:
    """This process's projection from TOKSEL_PROJ_FILE / TOKSEL_PROJ_RANK; None when both are unset or empty."""
    path, rank = os.environ.get(ENV_FILE, ""), os.environ.get(ENV_RANK, "")
    if not path and not rank:
        return None
    if not path or not rank:
        raise ValueError(f"set both {ENV_FILE} and {ENV_RANK} or neither (got {path!r}, {rank!r})")
    try:
        rank_int = int(rank)
    except ValueError as err:
        raise ValueError(f"{ENV_RANK} must be an integer, got {rank!r}") from err
    return _load_projection(path, rank_int)


def project_layer(h: torch.Tensor, hidden_index: int, proj: Projection) -> torch.Tensor:
    """Project one distilled layer's states (..., T, D) with the basis row of HF hidden_states index hidden_index."""
    if hidden_index not in proj.layers:
        raise ValueError(f"hidden_states index {hidden_index} is not in the basis layers {proj.layers}")
    row = proj.layers.index(hidden_index)
    return project_scaled(h.unsqueeze(-2), proj.basis[row:row + 1]).squeeze(-2)


def projection_meta(proj: Projection | None) -> dict | None:
    """What the driver sends in meta_info so every worker can check it uses the same projection."""
    return None if proj is None else {"sha256": proj.sha256, "rank": proj.rank, "path": proj.path}


def check_projection_meta(meta: dict | None, where: str) -> None:
    """RuntimeError unless this process's projection is the driver's (same basis hash and rank, or both none)."""
    mine = projection_meta(env_projection())
    same = (mine is None and meta is None) or (
        mine is not None and meta is not None and mine["sha256"] == meta["sha256"] and mine["rank"] == meta["rank"])
    if not same:
        raise RuntimeError(f"{where}: this process's projection {mine} is not the driver's {meta} "
                           f"({ENV_FILE}/{ENV_RANK} differ between processes)")


def check_projection_config(positions: str, layers: str) -> None:
    """The driver's start-of-fit check: a projection needs the rep loss on every position of every distilled layer
    (rep_distillation_positions = layers = "all"); otherwise some path would silently train unprojected."""
    proj = env_projection()
    if proj is not None and (positions != "all" or layers != "all"):
        raise ValueError(f"{ENV_FILE}/{ENV_RANK} are set ({proj.path}, rank {proj.rank}) but rep_distillation_positions="
                         f"{positions!r} and rep_distillation_layers={layers!r}; the projection needs both 'all'")
