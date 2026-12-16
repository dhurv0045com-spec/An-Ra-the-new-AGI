"""An-Ra mainline model and tokenizer definitions.

Canonical exports:
- CausalTransformer          -> V2 mainline decoder
- CausalTransformerV2        -> explicit V2 class name
- CharTokenizer             -> legacy char tokenizer (kept for compatibility)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from anra.core.registry import MODEL_REGISTRY
from identity.esv import ESVModule
try:
    from identity.hal import HALModule
except Exception:  # pragma: no cover - HAL is optional for old runtimes.
    HALModule = None
from tokenizer.char_tokenizer import CharTokenizer


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * scale * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: int = 10000,
                 base_seq_len: int = 512, target_seq_len: int = 2048):
        super().__init__()
        self.dim = dim
        self.base = base
        self.base_seq_len = base_seq_len
        self.target_seq_len = target_seq_len
        inv_freq = self._yarn_inv_freq()
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_seq_len = 0
        self._cached_cos: torch.Tensor | None = None
        self._cached_sin: torch.Tensor | None = None

    def _yarn_inv_freq(self) -> torch.Tensor:
        import math
        scale = self.target_seq_len / self.base_seq_len
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        dim_threshold = self.dim * math.log(scale) / (2 * math.log(self.base * self.base_seq_len / (2 * math.pi)))
        dim_threshold = max(0, min(self.dim // 2 - 1, int(dim_threshold)))
        scaling = torch.ones(self.dim // 2)
        scaling[:dim_threshold] = 1.0 / scale
        self._attn_scale = 0.1 * math.log(scale) + 1.0
        return inv_freq * scaling

    def _build_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        if (self._cached_cos is not None
                and self._cached_seq_len >= seq_len
                and self._cached_cos.dtype == dtype):
            return
        positions = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(positions, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        self._cached_cos = emb.cos()[None, None, :, :].to(dtype=dtype)
        self._cached_sin = emb.sin()[None, None, :, :].to(dtype=dtype)
        self._cached_seq_len = seq_len

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.size(-2)
        self._build_cache(seq_len, q.device, q.dtype)
        cos = self._cached_cos[..., :seq_len, :]
        sin = self._cached_sin[..., :seq_len, :]
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)
        return q, k


class MultiHeadAttentionV2(nn.Module):
    def __init__(self, n_embd: int, n_head: int, n_kv_head: int | None = None,
                 dropout: float = 0.0,
                 base_seq_len: int = 512, target_seq_len: int = 2048):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError(f"n_embd={n_embd} must be divisible by n_head={n_head}")
        self.n_head = n_head
        self.n_kv_head = n_kv_head if n_kv_head is not None else n_head
        assert self.n_head % self.n_kv_head == 0, f"n_head={n_head} must be divisible by n_kv_head={self.n_kv_head}"
        self.head_dim = n_embd // n_head
        self.groups = self.n_head // self.n_kv_head

        self.q_proj = nn.Linear(n_embd, n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, base_seq_len=base_seq_len, target_seq_len=target_seq_len)
        self.dropout = dropout
        self._kv_cache: dict[str, torch.Tensor] | None = None
        self._layer_idx: int = 0

    def forward(self, x: torch.Tensor, *, attention_temperature: torch.Tensor | float | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        q, k = self.rope(q, k)

        if attention_temperature is not None:
            temperature = torch.as_tensor(attention_temperature, dtype=q.dtype, device=q.device).clamp_min(0.25)
            q = q / temperature

        if self._kv_cache is not None:
            cache_k = self._kv_cache.get("k")
            cache_v = self._kv_cache.get("v")
            if cache_k is not None and cache_v is not None:
                k = torch.cat([cache_k, k], dim=2)
                v = torch.cat([cache_v, v], dim=2)
            self._kv_cache["k"] = k.detach()
            self._kv_cache["v"] = v.detach()

        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        is_causal = not (self._kv_cache is not None and q.size(2) == 1)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.out_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, n_embd: int, hidden_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(n_embd, hidden_dim, bias=False)
        self.up_proj = nn.Linear(n_embd, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoDRouter(nn.Module):
    def __init__(self, d_model: int, capacity: float = 0.5):
        super().__init__()
        self.capacity = capacity
        self.gate = nn.Linear(d_model, 1, bias=False)
        nn.init.normal_(self.gate.weight, std=0.02)
        # AN: Small normal init avoids tied top-k routing during early training.

    def forward(self, x: torch.Tensor, ffn: nn.Module) -> torch.Tensor:
        B, n, d = x.shape
        k = max(1, int(n * self.capacity))
        scores = self.gate(x).squeeze(-1)
        topk_vals, topk_idx = scores.topk(k, dim=-1)
        routing_weights = torch.zeros_like(scores)
        routing_weights.scatter_(1, topk_idx, torch.nn.functional.softmax(topk_vals, dim=-1))
        ffn_out = ffn(x)
        return x + routing_weights.unsqueeze(-1) * ffn_out


class BlockV2(nn.Module):
    def __init__(self, n_embd: int, n_head: int, n_kv_head: int | None = None, *, eps: float = 1e-5, dropout: float = 0.0, base_seq_len: int = 512, target_seq_len: int = 2048):
        super().__init__()
        hidden_dim = int(8 / 3 * n_embd)
        hidden_dim = (hidden_dim + 63) // 64 * 64
        self.norm_1 = RMSNorm(n_embd, eps=eps)
        self.attn = MultiHeadAttentionV2(n_embd, n_head, n_kv_head=n_kv_head, dropout=dropout, base_seq_len=base_seq_len, target_seq_len=target_seq_len)
        self.norm_2 = RMSNorm(n_embd, eps=eps)
        self.mlp = SwiGLU(n_embd, hidden_dim)
        self._normed_mlp = nn.Sequential(*[self.norm_2, self.mlp])

    def forward(
        self,
        x: torch.Tensor,
        *,
        attention_temperature: torch.Tensor | float | None = None,
        mod_router: MoDRouter | None = None,
        disable_attention: bool = False,
    ) -> torch.Tensor:
        if not disable_attention:
            x = x + self.attn(self.norm_1(x), attention_temperature=attention_temperature)
        if mod_router is not None:
            x = mod_router(x, self._normed_mlp)
            return x
        x = x + self.mlp(self.norm_2(x))
        return x


@MODEL_REGISTRY.register("causal_transformer_v2")
class CausalTransformerV2(nn.Module):
    def __init__(self, vocab_size: int, n_embd: int, n_head: int, n_layer: int, block_size: int, *, n_kv_head: int | None = None, rms_norm_eps: float = 1e-5, dropout: float = 0.0, mod_layers=(), base_seq_len: int = 512, target_seq_len: int = 2048, pad_token_id: int = 0, use_layer_temperature_bias: bool = True, use_hal: bool = False, hal_module=None, use_hexcore: bool = False, hexcore_layers=(), hexcore_state_dim: int = 32, hexcore_num_ops: int = 8, hexcore_variant: str = "legacy", hexcore_num_heads: int = 4, hexcore_kraus_rank: int = 2, hexcore_isolate_lm_head: bool = False, hexcore_arct_mass_preserving: bool = True, hexcore_arct_allow_skip_slot: bool = False):
        super().__init__()
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError(f"pad_token_id={pad_token_id} must be within vocab_size={vocab_size}")
        self.vocab_size = vocab_size
        self.pad_token_id = int(pad_token_id)
        self.n_embd = n_embd
        self.d_model = n_embd
        self.n_head = n_head
        self.n_kv_head = n_kv_head if n_kv_head is not None else n_head
        self.n_layer = n_layer
        self.block_size = block_size
        self.mod_layers = tuple(sorted(mod_layers))
        self.base_seq_len = base_seq_len
        self.target_seq_len = target_seq_len
        self.use_layer_temperature_bias = bool(use_layer_temperature_bias)
        self.use_hal = bool(use_hal)
        self.use_hexcore = bool(use_hexcore)
        self.hexcore_layers = tuple(sorted(int(i) for i in hexcore_layers))
        self.hexcore_state_dim = int(hexcore_state_dim)
        self.hexcore_num_ops = int(hexcore_num_ops)
        self.hexcore_variant = str(hexcore_variant)
        self.hexcore_num_heads = max(1, int(hexcore_num_heads))
        self.hexcore_kraus_rank = max(1, int(hexcore_kraus_rank))
        self.hexcore_isolate_lm_head = bool(hexcore_isolate_lm_head)
        self.hexcore_arct_mass_preserving = bool(hexcore_arct_mass_preserving)
        self.hexcore_arct_allow_skip_slot = bool(hexcore_arct_allow_skip_slot)
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.token_embedding = self.token_embedding_table
        self.blocks = nn.ModuleList([BlockV2(n_embd, n_head, n_kv_head=self.n_kv_head, eps=rms_norm_eps, dropout=dropout, base_seq_len=base_seq_len, target_seq_len=target_seq_len) for _ in range(n_layer)])
        self.mod_routers = nn.ModuleDict({str(i): MoDRouter(n_embd) for i in mod_layers})
        self.norm_f = RMSNorm(n_embd, eps=rms_norm_eps)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding_table.weight
        self.use_gradient_checkpointing: bool = False
        self.apply(self._init_weights)
        if self.use_hexcore:
            from anra.core.hexcore_state import (
                ARCTStateBlock,
                DualFiberStateBlock,
                HexCoreStateBlock,
                PolarVectorStateBlock,
                StinespringCPTPStateBlock,
            )

            effective_layers = self.hexcore_layers or ((max(0, n_layer // 2),) if n_layer > 0 else ())
            self.hexcore_layers = tuple(effective_layers)
            head_dim = max(2, self.hexcore_state_dim // self.hexcore_num_heads)

            def _make_hexcore_block() -> nn.Module:
                if self.hexcore_variant == "legacy":
                    return HexCoreStateBlock(
                        n_embd,
                        state_dim=self.hexcore_state_dim,
                        num_ops=self.hexcore_num_ops,
                    )
                if self.hexcore_variant == "stinespring_cptp":
                    return StinespringCPTPStateBlock(
                        n_embd,
                        num_heads=self.hexcore_num_heads,
                        head_dim=head_dim,
                        kraus_rank=self.hexcore_kraus_rank,
                        num_ops=self.hexcore_num_ops,
                    )
                if self.hexcore_variant == "polar_vector":
                    return PolarVectorStateBlock(
                        n_embd,
                        num_heads=self.hexcore_num_heads,
                        head_dim=head_dim,
                        num_ops=self.hexcore_num_ops,
                    )
                if self.hexcore_variant == "dual_fiber":
                    return DualFiberStateBlock(
                        n_embd,
                        num_heads=self.hexcore_num_heads,
                        head_dim=head_dim,
                        num_ops=self.hexcore_num_ops,
                    )
                if self.hexcore_variant == "arct":
                    return ARCTStateBlock(
                        n_embd,
                        num_heads=self.hexcore_num_heads,
                        head_dim=head_dim,
                        num_ops=self.hexcore_num_ops,
                        mass_preserving=self.hexcore_arct_mass_preserving,
                        allow_skip_slot=self.hexcore_arct_allow_skip_slot,
                    )
                raise ValueError(
                    f"Unknown hexcore_variant={self.hexcore_variant!r}; "
                    "expected 'legacy', 'stinespring_cptp', 'polar_vector', 'dual_fiber', or 'arct'."
                )

            self.hexcore_blocks = nn.ModuleDict(
                {str(i): _make_hexcore_block() for i in self.hexcore_layers}
            )
        else:
            self.hexcore_blocks = nn.ModuleDict()
        self.esv_module = ESVModule(d_model=n_embd, d_esv=min(64, n_embd))
        if self.use_hal:
            if hal_module is not None:
                self.hal_module = hal_module
            elif HALModule is not None:
                # AN: HAL is optional so existing V2 checkpoints keep loading unchanged.
                self.hal_module = HALModule()
            else:
                self.use_hal = False
        if self.use_layer_temperature_bias:
            # AN: let each block learn how strongly shared ESV arousal should shape its attention.
            self.layer_temperature_bias = nn.Parameter(torch.ones(n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def model_config(self) -> dict[str, int | bool | str | tuple[int, ...]]:
        return {"vocab_size": self.vocab_size, "pad_token_id": self.pad_token_id, "n_embd": self.n_embd, "n_head": self.n_head, "n_layer": self.n_layer, "block_size": self.block_size, "n_kv_head": self.n_kv_head, "base_seq_len": self.base_seq_len, "target_seq_len": self.target_seq_len, "use_layer_temperature_bias": self.use_layer_temperature_bias, "use_hal": self.use_hal, "use_hexcore": self.use_hexcore, "hexcore_layers": self.hexcore_layers, "hexcore_state_dim": self.hexcore_state_dim, "hexcore_num_ops": self.hexcore_num_ops, "hexcore_variant": self.hexcore_variant, "hexcore_num_heads": self.hexcore_num_heads, "hexcore_kraus_rank": self.hexcore_kraus_rank, "hexcore_isolate_lm_head": self.hexcore_isolate_lm_head, "hexcore_arct_mass_preserving": self.hexcore_arct_mass_preserving, "hexcore_arct_allow_skip_slot": self.hexcore_arct_allow_skip_slot}

    def enable_kv_cache(self) -> None:
        """Call before inference. Never call during training."""
        for i, block in enumerate(self.blocks):
            block.attn._kv_cache = {}
            block.attn._layer_idx = i
        for hx in self.hexcore_blocks.values():
            hx.enable_state_cache()

    def disable_kv_cache(self) -> None:
        for block in self.blocks:
            block.attn._kv_cache = None
        for hx in self.hexcore_blocks.values():
            hx.disable_state_cache()

    def clear_kv_cache(self) -> None:
        """Call between independent generation calls."""
        for block in self.blocks:
            if block.attn._kv_cache is not None:
                block.attn._kv_cache.clear()
        for hx in self.hexcore_blocks.values():
            hx.clear_state_cache()

    def hexcore_aux_loss(self) -> torch.Tensor:
        """Combined endomorphic/conservation auxiliary loss across active HexCore layers."""
        device = self.token_embedding_table.weight.device
        dtype = self.token_embedding_table.weight.dtype
        if not self.use_hexcore or not self.hexcore_blocks:
            return torch.zeros((), device=device, dtype=dtype)
        losses = [hx.aux_loss() for hx in self.hexcore_blocks.values()]
        return torch.stack(losses).mean()

    @torch.no_grad()
    def canonicalize_hexcore_pgc(self) -> dict[str, dict[str, object]]:
        """Run zero-retraining Perron-Gauge Canonicalization on all HexCore blocks."""
        return {key: hx.canonicalize_pgc() for key, hx in self.hexcore_blocks.items()}

    def get_hidden_states(self, idx: torch.Tensor) -> list[torch.Tensor]:
        """Return the residual stream after each transformer block."""
        was_training = self.training
        self.eval()
        hidden_states: list[torch.Tensor] = []
        try:
            with torch.no_grad():
                tok_emb = self.embed(idx)
                x = tok_emb
                for i, block in enumerate(self.blocks):
                    esv_state = self.esv_module(x)
                    if self.use_hal and hasattr(self, "hal_module"):
                        attention_temperature = self.hal_module.attention_temperature_tensor(
                            device=x.device,
                            dtype=x.dtype,
                        )
                    else:
                        attention_temperature = self.esv_module.attention_temperature_tensor(
                            esv_state
                        )
                    if self.use_layer_temperature_bias:
                        attention_temperature = (
                            attention_temperature * self.layer_temperature_bias[i]
                        )
                    key = str(i)
                    mod_router = self.mod_routers[key] if key in self.mod_routers else None
                    x = block(
                        x,
                        attention_temperature=attention_temperature,
                        mod_router=mod_router,
                        disable_attention=bool(getattr(self, "disable_attention", False)),
                    )
                    if (
                        self.use_hexcore
                        and not bool(getattr(self, "disable_hexcore", False))
                        and key in self.hexcore_blocks
                    ):
                        if self.hexcore_variant == "arct":
                            x = self.hexcore_blocks[key](x, token_embed=tok_emb)
                        else:
                            x = self.hexcore_blocks[key](x)
                    hidden_states.append(x.detach().cpu())
        finally:
            self.train(was_training)
        return hidden_states

    def layer_norms(self) -> list[float]:
        """Return the mean L2 residual norm at each layer for a dummy input."""
        device = self.token_embedding_table.weight.device
        dummy = torch.zeros(1, min(8, self.block_size), dtype=torch.long, device=device)
        return [state.norm(dim=-1).mean().item() for state in self.get_hidden_states(dummy)]

    def gradient_checkpointing_enable(self) -> None:
        """Enable gradient checkpointing to trade compute for VRAM."""
        self.use_gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.use_gradient_checkpointing = False

    def embed(self, idx: torch.Tensor) -> torch.Tensor:
        """Expose canonical token embedding for milestone reasoning wrappers."""
        return self.token_embedding_table(idx)

    def run_all_layers(
        self,
        x: torch.Tensor,
        *,
        disable_attention: bool | None = None,
        disable_hexcore: bool | None = None,
        token_embed: torch.Tensor | None = None,
        apply_norm: bool = True,
    ) -> torch.Tensor:
        """Run residual stream with optional gradient checkpointing and C4-01 causal intervention switches."""
        eff_disable_attn = (
            bool(getattr(self, "disable_attention", False))
            if disable_attention is None
            else bool(disable_attention)
        )
        eff_disable_hex = (
            bool(getattr(self, "disable_hexcore", False))
            if disable_hexcore is None
            else bool(disable_hexcore)
        )
        for i, block in enumerate(self.blocks):
            key = str(i)
            mod_router = self.mod_routers[key] if key in self.mod_routers else None
            hexcore_blk = (
                self.hexcore_blocks[key]
                if (self.use_hexcore and not eff_disable_hex and key in self.hexcore_blocks)
                else None
            )

            if self.use_gradient_checkpointing and self.training:
                # Recompute temperature from the checkpointed residual stream during backward.
                use_hal = self.use_hal and hasattr(self, "hal_module")
                hal_mod = self.hal_module if use_hal else None
                esv_mod = self.esv_module
                bias_i = (
                    self.layer_temperature_bias[i]
                    if self.use_layer_temperature_bias
                    else None
                )
                is_arct = self.hexcore_variant == "arct"

                def _block_fn(
                    x_: torch.Tensor,
                    b_: BlockV2 = block,
                    esv_: ESVModule = esv_mod,
                    hal_: object = hal_mod,
                    bias_: torch.Tensor | None = bias_i,
                    mr_: MoDRouter | None = mod_router,
                    hx_: nn.Module | None = hexcore_blk,
                    da_: bool = eff_disable_attn,
                    te_: torch.Tensor | None = token_embed,
                    arct_: bool = is_arct,
                ) -> torch.Tensor:
                    esv_state_ = esv_(x_)
                    if hal_ is not None:
                        at_ = hal_.attention_temperature_tensor(
                            device=x_.device,
                            dtype=x_.dtype,
                        )
                    else:
                        at_ = esv_.attention_temperature_tensor(esv_state_)
                    if bias_ is not None:
                        at_ = at_ * bias_
                    out_ = b_(x_, attention_temperature=at_, mod_router=mr_, disable_attention=da_)
                    if hx_ is not None:
                        out_ = hx_(out_, token_embed=te_) if (arct_ and te_ is not None) else hx_(out_)
                    return out_

                x = _torch_checkpoint(_block_fn, x, use_reentrant=False)
            else:
                esv_state = self.esv_module(x)
                if self.use_hal and hasattr(self, "hal_module"):
                    attention_temperature = self.hal_module.attention_temperature_tensor(
                        device=x.device,
                        dtype=x.dtype,
                    )
                else:
                    attention_temperature = self.esv_module.attention_temperature_tensor(esv_state)
                if self.use_layer_temperature_bias:
                    attention_temperature = attention_temperature * self.layer_temperature_bias[i]
                x = block(
                    x,
                    attention_temperature=attention_temperature,
                    mod_router=mod_router,
                    disable_attention=eff_disable_attn,
                )
                if hexcore_blk is not None:
                    if self.hexcore_variant == "arct" and token_embed is not None:
                        x = hexcore_blk(x, token_embed=token_embed)
                    else:
                        x = hexcore_blk(x)

        if apply_norm:
            x = self.norm_f(x)
        return x

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        disable_attention: bool | None = None,
        disable_hexcore: bool | None = None,
    ):
        _, seq_len = idx.shape
        if seq_len > self.block_size:
            raise ValueError(f"sequence length {seq_len} exceeds block size {self.block_size}")
        tok_emb = self.embed(idx)
        isolate_lm = (
            self.use_hexcore
            and self.hexcore_isolate_lm_head
            and self.hexcore_variant == "arct"
            and bool(self.hexcore_blocks)
        )
        x = self.run_all_layers(
            tok_emb,
            disable_attention=disable_attention,
            disable_hexcore=disable_hexcore,
            token_embed=tok_emb,
            apply_norm=not isolate_lm,
        )
        if isolate_lm:
            first_blk = next(iter(self.hexcore_blocks.values()))
            lang_dim = int(getattr(first_blk, "lang_dim", self.n_embd))
            x = torch.cat([x[..., :lang_dim], torch.zeros_like(x[..., lang_dim:])], dim=-1)
            x = self.norm_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            bsz, time_steps, channels = logits.shape
            loss = F.cross_entropy(logits.view(bsz * time_steps, channels), targets.view(bsz * time_steps), ignore_index=self.pad_token_id)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively sample tokens from the model."""
        for _ in range(int(max_new_tokens)):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if temperature <= 0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / float(temperature)
                if top_k is not None:
                    k = min(int(top_k), logits.size(-1))
                    values, _ = torch.topk(logits, k)
                    logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx

CausalTransformer = CausalTransformerV2
