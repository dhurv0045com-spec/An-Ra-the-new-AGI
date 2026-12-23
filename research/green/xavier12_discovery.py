"""Xavier 12 Discovery — Unbounded anisotropic EM-GMM manifold discovery with
calibrated Mahalanobis boundaries, collinear/bimodal splitting, and hierarchical
nested sub-concept detection inside older acceptance regions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class ConceptManifold:
    """Calibrated Gaussian/Mahalanobis concept manifold."""

    concept_id: int
    center: torch.Tensor  # [16]
    cov: torch.Tensor  # [16, 16]
    inv_cov: torch.Tensor  # [16, 16]
    mahal_radius: float
    euclid_radius: float
    wave: int
    parent_id: int | None = None
    version: int = 1
    task_type: str = "binary"
    out_dim: int = 2
    meta: dict[str, Any] = field(default_factory=dict)

    def mahal_dist(self, x: torch.Tensor) -> torch.Tensor:
        diff = x - self.center
        return torch.einsum("ni,ij,nj->n", diff, self.inv_cov, diff).clamp_min(0.0).sqrt()

    def euclid_dist(self, x: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(x - self.center, dim=-1)


class AutonomousConceptDiscoverer:
    """Unbounded continual concept discovery & routing (zero hard cap on concept count)."""

    BASE_RADIUS = 7.5
    SHRINKAGE = 0.45
    RIDGE = 1e-2

    def __init__(self, device: str = "cpu", dim: int = 16):
        self.device = device
        self.dim = int(dim)
        self.manifolds: list[ConceptManifold] = []
        self._next_wave: int = 0

    def _frames(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.ndim != 2
            or x.shape[1] != self.dim
            or not x.is_floating_point()
            or not torch.isfinite(x).all()
        ):
            raise ValueError(f"expected finite floating point frames [N,{self.dim}]")
        return x.detach().to(self.device, dtype=torch.float32)

    @classmethod
    def _fit_regularized_cov(cls, group: torch.Tensor, shrinkage: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        d = group.shape[1]
        if len(group) < 4:
            cov = torch.eye(d, device=group.device, dtype=torch.float32)
            return cov, cov.clone()
        z = group - group.mean(dim=0, keepdim=True)
        emp = (z.T @ z) / max(1, len(group) - 1)
        iso_var = torch.trace(emp).clamp_min(1e-4) / d
        eye = torch.eye(d, device=group.device, dtype=torch.float32)
        if shrinkage is None:
            # Adaptive shrinkage: detect genuine anisotropy via eigenvalue spread
            eigs = torch.linalg.eigvalsh(emp).clamp_min(1e-6)
            cond = float((eigs[-1] / eigs.median().clamp_min(1e-5)).item())
            if cond > 2.2:
                # Clearly anisotropic ellipsoid: trust empirical covariance strongly!
                alpha = 0.18
            else:
                alpha = cls.SHRINKAGE
        else:
            alpha = float(shrinkage)
        cov = (1.0 - alpha) * emp + alpha * iso_var * eye + cls.RIDGE * eye
        cov = 0.5 * (cov + cov.T)
        inv_cov = torch.linalg.inv(cov)
        inv_cov = 0.5 * (inv_cov + inv_cov.T)
        return cov, inv_cov

    @staticmethod
    def _mahal_batch(x: torch.Tensor, center: torch.Tensor, inv_cov: torch.Tensor) -> torch.Tensor:
        diff = x - center
        return torch.einsum("ni,ij,nj->n", diff, inv_cov, diff).clamp_min(0.0).sqrt()

    @staticmethod
    def _estimate_k(x: torch.Tensor) -> int:
        n, d = x.shape
        if n < 64:
            return 1
        z = x - x.mean(dim=0, keepdim=True)
        eig = torch.linalg.eigvalsh((z.T @ z) / n)
        floor = eig.median().clamp_min(1e-5)
        mp_edge = float(floor.item()) * ((1.0 + (d / n) ** 0.5) ** 2) * 1.22
        k_mp = 1 + int((eig > mp_edge).sum().item())
        return max(1, min(k_mp, n // 32, 32))

    @classmethod
    def _kmeans_pp_em(cls, x: torch.Tensor, k: int, seed: int = 12110) -> tuple[torch.Tensor, torch.Tensor]:
        """Run k-means++ multi-start followed by shrinkage-regularized EM-GMM refinement."""
        n, d = x.shape
        if k <= 1:
            return x.mean(dim=0, keepdim=True), torch.zeros(n, dtype=torch.long)

        g = torch.Generator().manual_seed(seed)
        best_centers = None
        best_err = float("inf")
        for _ in range(6):
            idx0 = int(torch.randint(0, n, (1,), generator=g).item())
            centers = x[idx0 : idx0 + 1]
            for _ in range(k - 1):
                dists = torch.cdist(x, centers).min(dim=1).values.square()
                s = float(dists.sum().item())
                if s <= 1e-12:
                    break
                nxt = int(torch.multinomial(dists / s, 1, generator=g).item())
                centers = torch.cat([centers, x[nxt : nxt + 1]], dim=0)
            for _ in range(24):
                labels = torch.cdist(x, centers).argmin(dim=1)
                counts = torch.bincount(labels, minlength=len(centers))
                valid = counts > 0
                if not valid.all():
                    centers = centers[valid]
                    labels = torch.cdist(x, centers).argmin(dim=1)
                    counts = torch.bincount(labels, minlength=len(centers))
                updated = torch.zeros_like(centers).index_add_(0, labels, x) / counts.clamp_min(1)[:, None]
                if torch.allclose(updated, centers, atol=1e-4):
                    centers = updated
                    break
                centers = updated
            err = float(torch.cdist(x, centers).min(dim=1).values.square().mean().item())
            if err < best_err:
                best_err = err
                best_centers = centers

        centers = best_centers
        labels = torch.cdist(x, centers).argmin(dim=1)
        m = len(centers)
        if m <= 1:
            return centers, labels

        # Lightweight diagonal/shrinkage EM-GMM refinement (handles stretched ellipsoids!)
        means = centers.clone()
        covs = []
        inv_covs = []
        log_dets = []
        for i in range(m):
            grp = x[labels == i]
            cov, inv_cov = cls._fit_regularized_cov(grp if len(grp) >= 8 else x)
            covs.append(cov)
            inv_covs.append(inv_cov)
            sign, ld = torch.linalg.slogdet(cov)
            log_dets.append(float(ld.item()) if sign > 0 else 0.0)
        weights = torch.bincount(labels, minlength=m).float().clamp_min(1.0) / n

        for _ in range(10):
            log_probs = torch.empty(n, m, dtype=torch.float32)
            for i in range(m):
                diff = x - means[i]
                md2 = torch.einsum("ni,ij,nj->n", diff, inv_covs[i], diff)
                log_probs[:, i] = torch.log(weights[i].clamp_min(1e-6)) - 0.5 * (md2 + log_dets[i])
            resp = torch.softmax(log_probs, dim=1)
            nk = resp.sum(dim=0)
            if float(nk.min().item()) < 8.0:
                break
            weights = nk / n
            new_means = (resp.T @ x) / nk[:, None]
            if torch.allclose(new_means, means, atol=1e-3):
                means = new_means
                labels = resp.argmax(dim=1)
                break
            means = new_means
            for i in range(m):
                diff = x - means[i]
                emp = ((diff * resp[:, i : i + 1]).T @ diff) / nk[i].clamp_min(1.0)
                iso = torch.trace(emp).clamp_min(1e-4) / d
                eigs = torch.linalg.eigvalsh(emp).clamp_min(1e-6)
                alpha = 0.18 if float((eigs[-1] / eigs.median().clamp_min(1e-5)).item()) > 2.2 else cls.SHRINKAGE
                cov = (1.0 - alpha) * emp + alpha * iso * torch.eye(d) + cls.RIDGE * torch.eye(d)
                cov = 0.5 * (cov + cov.T)
                inv_cov = torch.linalg.inv(cov)
                inv_cov = 0.5 * (inv_cov + inv_cov.T)
                covs[i] = cov
                inv_covs[i] = inv_cov
                _, ld = torch.linalg.slogdet(cov)
                log_dets[i] = float(ld.item())
            labels = resp.argmax(dim=1)

        return means, labels

    @classmethod
    def _find_bimodal_axis(cls, group: torch.Tensor) -> torch.Tensor | None:
        """Scan ALL eigenvectors (including minor axes!) for genuine strong bimodality."""
        if len(group) < 64:
            return None
        z = group - group.mean(dim=0, keepdim=True)
        evals, evecs = torch.linalg.eigh((z.T @ z) / len(group))
        med = float(evals.median().clamp_min(1e-5).item())
        best_bc = 0.0
        best_vec: torch.Tensor | None = None
        for j in range(len(evals)):
            if float(evals[j].item()) < 0.2 * med:
                continue
            proj = z @ evecs[:, j]
            std = proj.std().clamp_min(1e-5)
            zn = proj / std
            kurt = float(zn.pow(4).mean().item())
            skew = float(zn.pow(3).mean().item())
            bc = (skew * skew + 1.0) / max(kurt, 1e-4)
            # Strong bimodal split (unimodal Gaussian has kurt ~ 3.0, BC ~ 0.33)
            if kurt < 1.85 and bc > 0.62 and bc > best_bc:
                best_bc = bc
                best_vec = evecs[:, j]
        return best_vec

    @classmethod
    def _is_bimodal_or_collinear(cls, group: torch.Tensor) -> bool:
        """Detect a hidden split inside a cluster (collinear mixture or bimodal ellipsoid)."""
        if len(group) < 64:
            return False
        z = group - group.mean(dim=0, keepdim=True)
        evals, evecs = torch.linalg.eigh((z.T @ z) / len(group))
        med = float(evals.median().clamp_min(1e-5).item())
        top = float(evals[-1].item())
        # Check strong bimodality across ANY eigenvector (catches parallel elongated ellipses!)
        if cls._find_bimodal_axis(group) is not None:
            return True
        if top < 5.0 * med:
            return False
        proj = z @ evecs[:, -1]
        std = proj.std().clamp_min(1e-5)
        zn = proj / std
        kurt = float(zn.pow(4).mean().item())
        skew = float(zn.pow(3).mean().item())
        bc = (skew * skew + 1.0) / max(kurt, 1e-4)
        return (top > 6.0 * med and kurt < 2.65) or (bc > 0.56 and top > 5.0 * med)

    @classmethod
    def partition(cls, x_cpu: torch.Tensor, *, max_depth: int = 3, _depth: int = 0) -> list[torch.Tensor]:
        """Recursively partition unlabeled points into cluster centers using MP + EM-GMM + bimodality split."""
        k = cls._estimate_k(x_cpu)
        if k == 1 and _depth < max_depth:
            bvec = cls._find_bimodal_axis(x_cpu)
            if bvec is not None:
                proj = (x_cpu - x_cpu.mean(dim=0, keepdim=True)) @ bvec
                med = torch.median(proj)
                g0 = x_cpu[proj <= med]
                g1 = x_cpu[proj > med]
                if len(g0) >= 32 and len(g1) >= 32:
                    return cls.partition(g0, max_depth=max_depth, _depth=_depth + 1) + cls.partition(g1, max_depth=max_depth, _depth=_depth + 1)
        centers, labels = cls._kmeans_pp_em(x_cpu, k, seed=12110 + _depth * 31)
        if _depth >= max_depth or len(centers) == 0:
            return [c for c in centers]

        out_centers: list[torch.Tensor] = []
        for i in range(len(centers)):
            grp = x_cpu[labels == i]
            if len(grp) < 32:
                continue
            if len(grp) < len(x_cpu) and cls._is_bimodal_or_collinear(grp):
                sub = cls.partition(grp, max_depth=max_depth, _depth=_depth + 1)
                if len(sub) > 1:
                    out_centers.extend(sub)
                    continue
            out_centers.append(centers[i])
        return out_centers if out_centers else [x_cpu.mean(dim=0)]

    @torch.no_grad()
    def _build_manifold(
        self,
        group: torch.Tensor,
        *,
        wave: int,
        parent_id: int | None = None,
        euclid_radius: float | None = None,
        mahal_radius: float | None = None,
        meta: dict[str, Any] | None = None,
    ) -> ConceptManifold:
        center = group.mean(dim=0)
        cov, inv_cov = self._fit_regularized_cov(group)
        e_dists = torch.linalg.vector_norm(group - center, dim=-1)
        m_dists = self._mahal_batch(group, center, inv_cov)
        if euclid_radius is None:
            euclid_radius = float(self.BASE_RADIUS)
        if mahal_radius is None:
            q_m = float(torch.quantile(m_dists, 0.99).item()) if len(m_dists) >= 16 else self.BASE_RADIUS
            # Cap at BASE_RADIUS so isotropic midpoint/OOD rejection stays strict!
            mahal_radius = float(min(self.BASE_RADIUS, max(5.8, q_m * 1.25)))
        cid = len(self.manifolds)
        m = ConceptManifold(
            concept_id=cid,
            center=center.to(self.device),
            cov=cov.to(self.device),
            inv_cov=inv_cov.to(self.device),
            mahal_radius=mahal_radius,
            euclid_radius=euclid_radius,
            wave=wave,
            parent_id=parent_id,
            meta=meta or {},
        )
        self.manifolds.append(m)
        return m

    @torch.no_grad()
    def route(self, x: torch.Tensor, *, use_mahal: bool = True) -> torch.Tensor:
        """Route frames to discovered concept IDs (`-1` for OOD / distant points).

        Precedence rules:
        1. Nested child manifolds with tight calibrated envelopes override their parent
           ONLY for points falling strictly inside the child's envelope.
        2. Among top-level manifolds, earliest discovery wave wins (preserving prior routes
           100% identically as new waves arrive!). Ties within a wave go to nearest distance.
        """
        x = self._frames(x)
        n = len(x)
        out = torch.full((n,), -1, dtype=torch.long, device=self.device)
        if not self.manifolds:
            return out

        top_level = [m for m in self.manifolds if m.parent_id is None]
        children = [m for m in self.manifolds if m.parent_id is not None]

        if top_level:
            dists = torch.empty(n, len(top_level), device=self.device, dtype=torch.float32)
            waves = torch.empty(len(top_level), device=self.device, dtype=torch.float32)
            radii = torch.empty(len(top_level), device=self.device, dtype=torch.float32)
            ids = torch.empty(len(top_level), device=self.device, dtype=torch.long)
            for j, m in enumerate(top_level):
                if use_mahal:
                    d = m.mahal_dist(x)
                    r = m.mahal_radius
                else:
                    d = m.euclid_dist(x)
                    r = m.euclid_radius
                dists[:, j] = d
                waves[j] = float(m.wave)
                radii[j] = float(r)
                ids[j] = int(m.concept_id)

            # Use calibrated priority: earliest wave inside envelope wins; nearest breaks ties
            # To preserve exact compatibility with wave ordering, weight wave by (max_r + 1)
            stride = float(radii.max().item()) + 2.0
            score = dists + waves[None] * stride
            score.masked_fill_(dists > radii[None], float("inf"))
            best_score, best_col = score.min(dim=1)
            valid = torch.isfinite(best_score)
            out[valid] = ids[best_col[valid]]

        if children:
            # Child sub-concept precedence (deepest/latest tight child inside its envelope)
            best_child_dist = torch.full((n,), float("inf"), device=self.device)
            for c in children:
                d = c.mahal_dist(x) if use_mahal else c.euclid_dist(x)
                r = c.mahal_radius if use_mahal else c.euclid_radius
                inside = (d <= r) & (d < best_child_dist)
                out[inside] = int(c.concept_id)
                best_child_dist[inside] = d[inside]
        return out

    @torch.no_grad()
    def discover(self, x: torch.Tensor, *, min_cluster_size: int = 32) -> list[int]:
        """Discover any novel clusters in unlabeled `x` without touching prior manifolds."""
        x = self._frames(x)
        novel = x[self.route(x) < 0].cpu()
        if len(novel) < min_cluster_size:
            return []

        centers = self.partition(novel)
        c_mat = torch.stack(centers, dim=0)
        e_dists, labels = torch.cdist(novel, c_mat).min(dim=1)

        wave = self._next_wave
        found: list[int] = []
        # Fit initial manifolds on clusters with sufficient support
        for i in range(len(centers)):
            mask = labels == i
            grp = novel[mask]
            if len(grp) < min_cluster_size:
                continue
            # Also check anisotropic support: either inside BASE_RADIUS euclid or tight core
            in_core = grp[e_dists[mask] <= max(self.BASE_RADIUS, 10.0)]
            if len(in_core) < min_cluster_size:
                continue
            m = self._build_manifold(in_core, wave=wave, parent_id=None)
            found.append(m.concept_id)
        if found:
            self._next_wave += 1
        return found

    @torch.no_grad()
    def discover_nested(
        self,
        parent_id: int,
        x: torch.Tensor,
        *,
        surprise_mask: torch.Tensor | None = None,
        min_points: int = 24,
        radius_scale: float = 1.15,
    ) -> int | None:
        """Explicitly discover a nested sub-concept lying FULLY inside `parent_id`."""
        if parent_id < 0 or parent_id >= len(self.manifolds):
            raise ValueError(f"invalid parent_id: {parent_id}")
        xf = self._frames(x)
        in_parent = self.route(xf) == parent_id
        if surprise_mask is not None:
            sm = surprise_mask.to(self.device, dtype=torch.bool)
            cand = xf[in_parent & sm]
        else:
            cand = xf[in_parent]
        if len(cand) < min_points:
            return None

        if surprise_mask is None:
            # Automatically isolate the tighter anomalous/dense sub-cluster inside parent
            c_cpu = cand.cpu()
            centers, labels = self._kmeans_pp_em(c_cpu, 2, seed=12201)
            if len(centers) < 2:
                return None
            # Pick the tighter/smaller sub-cluster as nested child candidate
            vars_ = []
            for i in range(2):
                g_i = c_cpu[labels == i]
                vars_.append(float((g_i - g_i.mean(0)).pow(2).sum(dim=-1).mean().item()) if len(g_i) >= min_points else float("inf"))
            pick = 0 if vars_[0] <= vars_[1] else 1
            cand = c_cpu[labels == pick].to(self.device)
            if len(cand) < min_points:
                return None

        center = cand.mean(dim=0)
        cov, inv_cov = self._fit_regularized_cov(cand, shrinkage=0.25)
        m_dists = self._mahal_batch(cand, center, inv_cov)
        e_dists = torch.linalg.vector_norm(cand - center, dim=-1)
        m_rad = float(torch.quantile(m_dists, 0.96).item()) * radius_scale
        e_rad = float(torch.quantile(e_dists, 0.96).item()) * radius_scale
        # Ensure child stays strictly tighter than parent
        parent = self.manifolds[parent_id]
        m_rad = min(m_rad, parent.mahal_radius * 0.78)
        e_rad = min(e_rad, parent.euclid_radius * 0.78)

        cid = len(self.manifolds)
        child = ConceptManifold(
            concept_id=cid,
            center=center.to(self.device),
            cov=cov.to(self.device),
            inv_cov=inv_cov.to(self.device),
            mahal_radius=m_rad,
            euclid_radius=e_rad,
            wave=self._next_wave,
            parent_id=parent_id,
            meta={"nested": True, "n_seed_points": int(len(cand))},
        )
        self.manifolds.append(child)
        self._next_wave += 1
        return cid

    def state(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "next_wave": self._next_wave,
            "manifolds": [
                {
                    "concept_id": m.concept_id,
                    "center": m.center.detach().cpu().clone(),
                    "cov": m.cov.detach().cpu().clone(),
                    "inv_cov": m.inv_cov.detach().cpu().clone(),
                    "mahal_radius": float(m.mahal_radius),
                    "euclid_radius": float(m.euclid_radius),
                    "wave": int(m.wave),
                    "parent_id": m.parent_id,
                    "version": int(m.version),
                    "task_type": m.task_type,
                    "out_dim": int(m.out_dim),
                    "meta": dict(m.meta),
                }
                for m in self.manifolds
            ],
        }

    @classmethod
    def restore(cls, data: dict[str, Any], device: str = "cpu") -> "AutonomousConceptDiscoverer":
        d = cls(device=device, dim=int(data["dim"]))
        d._next_wave = int(data["next_wave"])
        for md in data["manifolds"]:
            d.manifolds.append(
                ConceptManifold(
                    concept_id=int(md["concept_id"]),
                    center=md["center"].to(device, dtype=torch.float32),
                    cov=md["cov"].to(device, dtype=torch.float32),
                    inv_cov=md["inv_cov"].to(device, dtype=torch.float32),
                    mahal_radius=float(md["mahal_radius"]),
                    euclid_radius=float(md["euclid_radius"]),
                    wave=int(md["wave"]),
                    parent_id=md["parent_id"],
                    version=int(md.get("version", 1)),
                    task_type=str(md.get("task_type", "binary")),
                    out_dim=int(md.get("out_dim", 2)),
                    meta=dict(md.get("meta", {})),
                )
            )
        return d
