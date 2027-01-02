from __future__ import annotations
import math
from typing import TYPE_CHECKING
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

if TYPE_CHECKING:
    from config import Config


def _detect_sdpa_gqa() -> bool:
    try:
        t = torch.empty(1, 1, 1, 1, device="cpu")
        F.scaled_dot_product_attention(t, t, t, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_HAS_GQA = _detect_sdpa_gqa()

try:
    from torch.nn.attention.flex_attention import create_block_mask as _create_block_mask
    from torch.nn.attention.flex_attention import flex_attention as _flex_attention
    _HAS_FLEX_ATTENTION = True
except Exception:
    _create_block_mask = None
    _flex_attention = None
    _HAS_FLEX_ATTENTION = False


def build_flex_masks(input_ids: torch.Tensor, cfg: Config, eos_token_id: int | None = None):
    if not _HAS_FLEX_ATTENTION or not input_ids.is_cuda:
        return None
    if torch.cuda.get_device_capability(input_ids.device)[0] < 8:
        return None
    B, T = input_ids.shape
    if T <= 1:
        return None
    has_local = cfg.sliding_window > 0 and cfg.global_attention_every > 1
    window = cfg.sliding_window
    if eos_token_id is not None and (input_ids[:, :-1] == eos_token_id).any():
        doc_ids = F.pad((input_ids[:, :-1] == eos_token_id).cumsum(dim=1), (1, 0))
        def global_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
        global_bm = _create_block_mask(global_mod, B=B, H=None, Q_LEN=T, KV_LEN=T, device=input_ids.device, _compile=True)
        local_bm = None
        if has_local:
            def local_mod(b, h, q_idx, kv_idx):
                return (q_idx >= kv_idx) & ((q_idx - kv_idx) < window) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])
            local_bm = _create_block_mask(local_mod, B=B, H=None, Q_LEN=T, KV_LEN=T, device=input_ids.device, _compile=True)
        return (global_bm, local_bm)
    if has_local and T > window:
        def local_only_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & ((q_idx - kv_idx) < window)
        local_bm = _create_block_mask(local_only_mod, B=None, H=None, Q_LEN=T, KV_LEN=T, device=input_ids.device, _compile=True)
        return (None, local_bm)
    return None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype=x.dtype)


class RoPE(nn.Module):
    def __init__(self, dim: int, max_seq_len: int, theta: float = 100_000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = float(theta)
        self._needs_init = False
        self._build_cache(None)

    def _build_cache(self, device: torch.device | None) -> None:
        inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.dim, 2, dtype=torch.float32, device=device) / self.dim))
        positions = torch.arange(self.max_seq_len, dtype=torch.float32, device=inv_freq.device)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)
        self._needs_init = self.cos.device.type == "meta"

    def forward(self, x: torch.Tensor, pos_offset: int = 0, pos_ids: torch.Tensor | None = None) -> torch.Tensor:
        if self._needs_init and x.device.type != "meta":
            self._build_cache(x.device)
        if pos_ids is not None:
            cos = self.cos[pos_ids].to(dtype=x.dtype)
            sin = self.sin[pos_ids].to(dtype=x.dtype)
            if cos.ndim == 2:
                cos = cos.unsqueeze(1).unsqueeze(2)
                sin = sin.unsqueeze(1).unsqueeze(2)
            else:
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)
        else:
            T = x.shape[-2]
            if pos_offset + T > self.cos.shape[0]:
                raise ValueError(f"position range [{pos_offset}, {pos_offset + T}) exceeds max_seq_len {self.cos.shape[0]}")
            cos = self.cos[pos_offset : pos_offset + T].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
            sin = self.sin[pos_offset : pos_offset + T].to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
        half = x.shape[-1] // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * cos + rotated * sin


class Attention(nn.Module):
    def __init__(self, cfg: Config, *, local: bool = False, layer_idx: int = 0):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.window = cfg.sliding_window if local else 0
        self.layer_idx = layer_idx
        self.use_v_res = bool(getattr(cfg, "value_residual", False)) and layer_idx > 0
        self.use_gate = bool(getattr(cfg, "gated_attention", False))

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
        if self.use_gate:
            self.g_proj = nn.Linear(cfg.d_model, cfg.n_heads, bias=False)

        self.q_norm = RMSNorm(self.head_dim) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if cfg.qk_norm else nn.Identity()
        if self.use_v_res:
            self.v_lambda = nn.Parameter(torch.tensor(-2.0))

    def forward(
        self,
        x: torch.Tensor,
        rope: RoPE,
        *,
        pos_offset: int = 0,
        pos_ids: torch.Tensor | None = None,
        global_mask: torch.Tensor | None = None,
        local_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        block_mask=None,
        v0: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        capture_v0: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        should_capture_v0 = (self.layer_idx == 0 and v0 is None) if capture_v0 is None else bool(capture_v0)
        if should_capture_v0:
            v0 = v
        elif self.use_v_res and v0 is not None:
            lam = torch.sigmoid(self.v_lambda).to(dtype=v.dtype)
            v = (1.0 - lam) * v + lam * v0

        q = rope(self.q_norm(q), pos_offset=pos_offset, pos_ids=pos_ids)
        k = rope(self.k_norm(k), pos_offset=pos_offset, pos_ids=pos_ids)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        present_kv = (k, v) if use_cache else None

        drop_p = self.dropout if self.training else 0.0
        if block_mask is not None and _HAS_FLEX_ATTENTION and drop_p == 0.0:
            y = _flex_attention(q, k, v, block_mask=block_mask, enable_gqa=(self.n_rep > 1))
        else:
            k_attn, v_attn = k, v
            if self.window and T == 1 and k.shape[2] > self.window:
                k_attn = k[:, :, -self.window :]
                v_attn = v[:, :, -self.window :]
                attn_mask = key_padding_mask[:, None, None, -self.window :] if key_padding_mask is not None else None
                is_causal = False
            elif T == 1 and past_kv is not None:
                attn_mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
                is_causal = False
            else:
                attn_mask = local_mask if self.window else global_mask
                is_causal = attn_mask is None

            if self.n_rep > 1 and _SDPA_HAS_GQA:
                y = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, attn_mask=attn_mask, is_causal=is_causal, dropout_p=drop_p, enable_gqa=True
                )
            else:
                if self.n_rep > 1:
                    k_attn = k_attn.repeat_interleave(self.n_rep, dim=1)
                    v_attn = v_attn.repeat_interleave(self.n_rep, dim=1)
                y = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, attn_mask=attn_mask, is_causal=is_causal, dropout_p=drop_p
                )

        if self.use_gate:
            gate = torch.sigmoid(self.g_proj(x).transpose(1, 2).unsqueeze(-1))
            y = y * gate

        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(y), v0, present_kv


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class BlockAttnRes(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.key_norm = RMSNorm(dim)
        self.query = nn.Parameter(torch.zeros(dim))

    def forward(
        self,
        blocks: list[torch.Tensor],
        partial: torch.Tensor | None,
        source_log_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sources = blocks if partial is None else blocks + [partial]
        if len(sources) == 1:
            out = sources[0]
            if self.training:
                zero = (self.query.sum() + self.key_norm.weight.sum()).to(dtype=out.dtype) * 0.0
                return out + zero
            return out
        V = torch.stack(sources, dim=0)
        K = self.key_norm(V)
        logits = torch.einsum("d,mbtd->mbt", self.query.float(), K.float())
        if source_log_bias is not None:
            logits = logits + source_log_bias.float().view(-1, 1, 1)
        alpha = logits.softmax(dim=0)
        return torch.einsum("mbt,mbtd->btd", alpha, V.float()).to(dtype=V.dtype)


class Block(nn.Module):
    def __init__(self, cfg: Config, *, local: bool = False, layer_idx: int = 0, self_loop_max: int | None = None):
        super().__init__()
        self.local = local
        self.use_attn_res = int(getattr(cfg, "attn_res_blocks", 0)) > 0
        raw_sl = int(getattr(cfg, "self_loop_max", 1)) if self_loop_max is None else int(self_loop_max)
        self.self_loop_max = max(1, raw_sl)
        self.self_loop_gate_init = float(getattr(cfg, "self_loop_gate_init", 0.0))
        self.self_loop_gate_type = str(getattr(cfg, "self_loop_gate", "tanh")).lower()
        if self.self_loop_gate_type not in ("tanh", "sigmoid"):
            raise ValueError(f"self_loop_gate must be 'tanh' or 'sigmoid', got {self.self_loop_gate_type!r}")
        self._last_self_gate_mean: float | None = None
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg, local=local, layer_idx=layer_idx)
        sandwich = bool(getattr(cfg, "sandwich_norm", False))
        self.post_attn_norm = RMSNorm(cfg.d_model) if sandwich else nn.Identity()
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)
        self.post_mlp_norm = RMSNorm(cfg.d_model) if sandwich else nn.Identity()
        self.drop = nn.Dropout(cfg.dropout)
        if self.use_attn_res:
            self.attn_res_a = BlockAttnRes(cfg.d_model)
            self.attn_res_m = BlockAttnRes(cfg.d_model)
        if self.self_loop_max > 1:
            self.loop_emb = nn.Embedding(self.self_loop_max, cfg.d_model)
            self.self_loop_norm = RMSNorm(cfg.d_model)
            self.self_loop_gate = nn.Linear(cfg.d_model, self.self_loop_max - 1, bias=True)
            self._init_self_loop()

    def _init_self_loop(self) -> None:
        if self.self_loop_max > 1:
            if self.self_loop_gate_type == "sigmoid":
                nn.init.normal_(self.loop_emb.weight, mean=0.0, std=0.02)
            else:
                nn.init.zeros_(self.loop_emb.weight)
            nn.init.zeros_(self.self_loop_gate.weight)
            nn.init.constant_(self.self_loop_gate.bias, self.self_loop_gate_init)

    def _run_sublayers(
        self,
        x: torch.Tensor | None,
        rope: RoPE,
        *,
        pos_offset: int = 0,
        pos_ids: torch.Tensor | None = None,
        global_mask: torch.Tensor | None = None,
        local_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        block_mask=None,
        v0: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        blocks: list[torch.Tensor] | None = None,
        step_emb: torch.Tensor | None = None,
        delta_scale: torch.Tensor | None = None,
        attn_log_bias: torch.Tensor | None = None,
        mlp_log_bias: torch.Tensor | None = None,
        capture_v0: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
        if self.use_attn_res and blocks is not None:
            attn_in = self.attn_res_a(blocks, x, attn_log_bias)
            if step_emb is not None:
                attn_in = attn_in + step_emb.to(dtype=attn_in.dtype)
            attn_out, v0, present_kv = self.attn(
                self.attn_norm(attn_in),
                rope,
                pos_offset=pos_offset,
                pos_ids=pos_ids,
                global_mask=global_mask,
                local_mask=local_mask,
                key_padding_mask=key_padding_mask,
                block_mask=block_mask,
                v0=v0,
                past_kv=past_kv,
                use_cache=use_cache,
                capture_v0=capture_v0,
            )
            delta_a = self.drop(self.post_attn_norm(attn_out))
            if delta_scale is not None:
                delta_a = delta_a * delta_scale.to(dtype=delta_a.dtype)
            partial = delta_a if x is None else (x + delta_a)
            mlp_in = self.attn_res_m(blocks, partial, mlp_log_bias)
            if step_emb is not None:
                mlp_in = mlp_in + step_emb.to(dtype=mlp_in.dtype)
            delta_m = self.drop(self.post_mlp_norm(self.mlp(self.mlp_norm(mlp_in))))
            if delta_scale is not None:
                delta_m = delta_m * delta_scale.to(dtype=delta_m.dtype)
            partial = partial + delta_m
            return partial, v0, present_kv

        attn_in = x if step_emb is None else (x + step_emb.to(dtype=x.dtype))
        attn_out, v0, present_kv = self.attn(
            self.attn_norm(attn_in),
            rope,
            pos_offset=pos_offset,
            pos_ids=pos_ids,
            global_mask=global_mask,
            local_mask=local_mask,
            key_padding_mask=key_padding_mask,
            block_mask=block_mask,
            v0=v0,
            past_kv=past_kv,
            use_cache=use_cache,
            capture_v0=capture_v0,
        )
        delta_a = self.drop(self.post_attn_norm(attn_out))
        if delta_scale is not None:
            delta_a = delta_a * delta_scale.to(dtype=delta_a.dtype)
        x = x + delta_a
        mlp_in = x if step_emb is None else (x + step_emb.to(dtype=x.dtype))
        delta_m = self.drop(self.post_mlp_norm(self.mlp(self.mlp_norm(mlp_in))))
        if delta_scale is not None:
            delta_m = delta_m * delta_scale.to(dtype=delta_m.dtype)
        x = x + delta_m
        return x, v0, present_kv

    def forward(
        self,
        x: torch.Tensor | None,
        rope: RoPE,
        *,
        pos_offset: int = 0,
        pos_ids: torch.Tensor | None = None,
        global_mask: torch.Tensor | None = None,
        local_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        block_mask=None,
        v0: torch.Tensor | None = None,
        past_kv=None,
        use_cache: bool = False,
        blocks: list[torch.Tensor] | None = None,
        delta_scale: torch.Tensor | None = None,
        attn_log_bias: torch.Tensor | None = None,
        mlp_log_bias: torch.Tensor | None = None,
        capture_v0: bool | None = None,
        return_aux: bool = False,
    ):
        if self.self_loop_max <= 1:
            out, v0, present_kv = self._run_sublayers(
                x,
                rope,
                pos_offset=pos_offset,
                pos_ids=pos_ids,
                global_mask=global_mask,
                local_mask=local_mask,
                key_padding_mask=key_padding_mask,
                block_mask=block_mask,
                v0=v0,
                past_kv=past_kv,
                use_cache=use_cache,
                blocks=blocks,
                delta_scale=delta_scale,
                attn_log_bias=attn_log_bias,
                mlp_log_bias=mlp_log_bias,
                capture_v0=capture_v0,
            )
            if return_aux:
                return out, v0, present_kv, None
            return out, v0, present_kv

        past_list = past_kv if isinstance(past_kv, (list, tuple)) and len(past_kv) == self.self_loop_max and (len(past_kv) == 0 or not isinstance(past_kv[0], torch.Tensor)) else None
        present_kvs = [] if use_cache else None
        state, v0, kv0 = self._run_sublayers(
            x,
            rope,
            pos_offset=pos_offset,
            pos_ids=pos_ids,
            global_mask=global_mask,
            local_mask=local_mask,
            key_padding_mask=key_padding_mask,
            block_mask=block_mask,
            v0=v0,
            past_kv=past_list[0] if past_list is not None else None,
            use_cache=use_cache,
            blocks=blocks,
            step_emb=self.loop_emb.weight[0].view(1, 1, -1),
            delta_scale=delta_scale,
            attn_log_bias=attn_log_bias,
            mlp_log_bias=mlp_log_bias,
            capture_v0=capture_v0,
        )
        if use_cache:
            present_kvs.append(kv0)

        gate_aux = None
        is_compiling = getattr(torch.compiler, "is_compiling", lambda: False)()
        gate_mean_acc = 0.0
        for r in range(1, self.self_loop_max):
            gate_in = self.attn_res_a(blocks, state, mlp_log_bias) if (self.use_attn_res and blocks is not None) else state
            raw_g = self.self_loop_gate(self.self_loop_norm(gate_in))[..., r - 1 : r]
            g = torch.sigmoid(raw_g) if self.self_loop_gate_type == "sigmoid" else torch.tanh(raw_g)
            if not is_compiling:
                gate_mean_acc += float(g.detach().float().mean().item())
            scale_r = g if delta_scale is None else (delta_scale * g.to(dtype=delta_scale.dtype))
            state, v0, kvr = self._run_sublayers(
                state,
                rope,
                pos_offset=pos_offset,
                pos_ids=pos_ids,
                global_mask=global_mask,
                local_mask=local_mask,
                key_padding_mask=key_padding_mask,
                block_mask=block_mask,
                v0=v0,
                past_kv=past_list[r] if past_list is not None else None,
                use_cache=use_cache,
                blocks=blocks,
                step_emb=self.loop_emb.weight[r].view(1, 1, -1),
                delta_scale=scale_r,
                attn_log_bias=mlp_log_bias,
                mlp_log_bias=mlp_log_bias,
                capture_v0=False,
            )
            if use_cache:
                present_kvs.append(kvr)
            if return_aux:
                g_mean = g.float().abs().mean()
                gate_aux = g_mean if gate_aux is None else (gate_aux + g_mean)

        if not is_compiling:
            self._last_self_gate_mean = gate_mean_acc / float(self.self_loop_max - 1)
        if gate_aux is not None:
            gate_aux = gate_aux / float(self.self_loop_max - 1)
        if return_aux:
            return state, v0, present_kvs, gate_aux
        return state, v0, present_kvs


class Model(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads})")
        if cfg.n_heads % cfg.n_kv_heads != 0:
            raise ValueError(f"n_heads ({cfg.n_heads}) must be divisible by n_kv_heads ({cfg.n_kv_heads})")
        self.cfg = cfg
        head_dim = cfg.d_model // cfg.n_heads
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_drop = nn.Dropout(cfg.dropout)
        local_pattern = cfg.sliding_window > 0 and cfg.global_attention_every > 1
        self.rope_global = RoPE(head_dim, cfg.max_seq_len, theta=cfg.rope_theta)
        local_theta = float(getattr(cfg, "rope_local_theta", cfg.rope_theta))
        self.rope_local = (
            RoPE(head_dim, cfg.max_seq_len, theta=local_theta)
            if local_pattern and local_theta != cfg.rope_theta
            else self.rope_global
        )
        self.self_loop_max = max(1, int(getattr(cfg, "self_loop_max", 1)))
        self.self_loop_gate = str(getattr(cfg, "self_loop_gate", "tanh")).lower()
        if self.self_loop_gate not in ("tanh", "sigmoid"):
            raise ValueError(f"self_loop_gate must be 'tanh' or 'sigmoid', got {self.self_loop_gate!r}")
        sl_start = max(0, min(int(getattr(cfg, "self_loop_start", 0)), cfg.n_layers - 1))
        raw_sl_end = int(getattr(cfg, "self_loop_end", -1))
        sl_end = cfg.n_layers if (raw_sl_end <= 0 or raw_sl_end > cfg.n_layers) else raw_sl_end
        if sl_end <= sl_start:
            sl_start, sl_end = 0, cfg.n_layers
        self.self_loop_start = sl_start
        self.self_loop_end = sl_end
        self.layers = nn.ModuleList([
            Block(
                cfg,
                local=local_pattern and (i + 1) % cfg.global_attention_every != 0,
                layer_idx=i,
                self_loop_max=(self.self_loop_max if (self.self_loop_start <= i < self.self_loop_end) else 1),
            )
            for i in range(cfg.n_layers)
        ])
        self._p0_kv_offsets: list[int] = []
        off = 0
        for layer in self.layers:
            self._p0_kv_offsets.append(off)
            off += layer.self_loop_max
        self._p0_kv_total = off
        self.attn_res_blocks = max(0, int(getattr(cfg, "attn_res_blocks", 0)))
        self.final_attn_res = BlockAttnRes(cfg.d_model) if self.attn_res_blocks > 0 else None
        self.macro_loops = max(0, int(getattr(cfg, "macro_loops", 0)))
        self.macro_loop_mode = str(getattr(cfg, "macro_loop_mode", "fixed")).lower()
        if self.macro_loop_mode not in ("fixed", "routed", "recurrent", "recurrent_routed"):
            raise ValueError(
                f"macro_loop_mode must be 'fixed', 'routed', 'recurrent', or 'recurrent_routed', got {self.macro_loop_mode!r}"
            )
        self._is_recurrent_macro = self.macro_loop_mode in ("recurrent", "recurrent_routed")
        self._is_routed_macro = self.macro_loop_mode in ("routed", "recurrent_routed")
        start = max(0, min(int(getattr(cfg, "macro_loop_start", 0)), cfg.n_layers - 1))
        raw_end = int(getattr(cfg, "macro_loop_end", -1))
        end = cfg.n_layers if (raw_end <= 0 or raw_end > cfg.n_layers) else raw_end
        if end <= start:
            start, end = 0, cfg.n_layers
        self.core_start = start
        self.core_end = end
        self.core_len = end - start
        self._macro_kv_offsets: list[int] = []
        m_off = 0
        for j in range(self.core_start, self.core_end):
            self._macro_kv_offsets.append(m_off)
            m_off += self.layers[j].self_loop_max
        self._macro_kv_stride = m_off
        if self.macro_loops > 0:
            self.macro_pass_emb = nn.Embedding(self.macro_loops, cfg.d_model)
            if self._is_recurrent_macro:
                self.macro_state_norm = RMSNorm(cfg.d_model)
                self.macro_prelude_norm = RMSNorm(cfg.d_model)
                self.macro_adapter = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
                if self.attn_res_blocks > 0:
                    self.macro_prelude_res = BlockAttnRes(cfg.d_model)
                    self.macro_state_res = BlockAttnRes(cfg.d_model)
            else:
                self.macro_gate = nn.Parameter(torch.zeros(self.macro_loops))
            if self._is_routed_macro:
                self.jump_bias = nn.Parameter(torch.zeros(self.macro_loops, self.core_len))
                self.register_buffer(
                    "route_temp",
                    torch.tensor(float(getattr(cfg, "loop_route_temp", 1.0)), dtype=torch.float32),
                    persistent=True,
                )
        self.norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.last_aux_loss: torch.Tensor | None = None

        self._init_weights()
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    @property
    def num_kv_slots(self) -> int:
        return self._p0_kv_total + self.macro_loops * self._macro_kv_stride

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        residual_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for name, param in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(param, mean=0.0, std=residual_std)
        for layer in self.layers:
            layer._init_self_loop()
        if self.macro_loops > 0:
            if self._is_recurrent_macro:
                nn.init.normal_(self.macro_pass_emb.weight, mean=0.0, std=0.02)
                with torch.no_grad():
                    d = self.cfg.d_model
                    eye = 0.5 * torch.eye(d, dtype=self.macro_adapter.weight.dtype, device=self.macro_adapter.weight.device)
                    self.macro_adapter.weight.copy_(torch.cat([eye, eye], dim=1))
            else:
                nn.init.zeros_(self.macro_pass_emb.weight)
                nn.init.zeros_(self.macro_gate)
            if self._is_routed_macro:
                nn.init.zeros_(self.jump_bias)

    def _call_layer(
        self,
        layer: Block,
        x: torch.Tensor | None,
        rope: RoPE,
        *,
        pos_offset: int,
        pos_ids: torch.Tensor | None,
        global_mask: torch.Tensor | None,
        local_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        block_mask,
        v0: torch.Tensor | None,
        layer_past,
        use_cache: bool,
        blocks: list[torch.Tensor] | None,
        delta_scale: torch.Tensor | None,
        capture_v0: bool | None,
        need_aux: bool,
        attn_log_bias: torch.Tensor | None = None,
        mlp_log_bias: torch.Tensor | None = None,
    ):
        use_ckpt = self.training and not use_cache and bool(getattr(self.cfg, "grad_checkpoint", False))
        if use_ckpt:
            blk_tuple = tuple(blocks) if blocks is not None else ()
            n_blk = len(blk_tuple)
            def _ckpt_fn(x_in, v0_in, ds_in, alb_in, mlb_in, *blk_args):
                blk_list = list(blk_args) if n_blk > 0 else None
                out_c, v0_c, _, aux_c = layer(
                    x_in,
                    rope,
                    pos_offset=pos_offset,
                    pos_ids=pos_ids,
                    global_mask=global_mask,
                    local_mask=local_mask,
                    key_padding_mask=key_padding_mask,
                    block_mask=block_mask,
                    v0=v0_in,
                    past_kv=None,
                    use_cache=False,
                    blocks=blk_list,
                    delta_scale=ds_in,
                    attn_log_bias=alb_in,
                    mlp_log_bias=mlb_in,
                    capture_v0=capture_v0,
                    return_aux=True,
                )
                return out_c, v0_c, aux_c
            out_t, v0_t, aux_t = _grad_checkpoint(
                _ckpt_fn, x, v0, delta_scale, attn_log_bias, mlp_log_bias, *blk_tuple, use_reentrant=False
            )
            return out_t, v0_t, None, (aux_t if need_aux else None)
        return layer(
            x,
            rope,
            pos_offset=pos_offset,
            pos_ids=pos_ids,
            global_mask=global_mask,
            local_mask=local_mask,
            key_padding_mask=key_padding_mask,
            block_mask=block_mask,
            v0=v0,
            past_kv=layer_past,
            use_cache=use_cache,
            blocks=blocks,
            delta_scale=delta_scale,
            attn_log_bias=attn_log_bias,
            mlp_log_bias=mlp_log_bias,
            capture_v0=capture_v0,
            return_aux=True,
        )

    def _kv_slot_base(self, pass_idx: int, layer_idx: int) -> int:
        if pass_idx == 0:
            return self._p0_kv_offsets[layer_idx]
        return self._p0_kv_total + (pass_idx - 1) * self._macro_kv_stride + self._macro_kv_offsets[layer_idx - self.core_start]

    def _slice_past_kv(self, past_key_values, pass_idx: int, layer_idx: int):
        if past_key_values is None:
            return None
        base = self._kv_slot_base(pass_idx, layer_idx)
        n_slots = self.layers[layer_idx].self_loop_max
        if n_slots == 1:
            return past_key_values[base]
        return past_key_values[base : base + n_slots]

    def _store_kv(self, present_key_values: list, pass_idx: int, layer_idx: int, present_kv) -> None:
        base = self._kv_slot_base(pass_idx, layer_idx)
        n_slots = self.layers[layer_idx].self_loop_max
        if n_slots == 1:
            present_key_values[base] = present_kv
        else:
            for r in range(n_slots):
                present_key_values[base + r] = present_kv[r]

    def _run_macro_loops(
        self,
        h_base: torch.Tensor,
        v0: torch.Tensor | None,
        *,
        pos_offset: int,
        pos_ids: torch.Tensor | None,
        global_mask: torch.Tensor | None,
        local_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        global_bm,
        local_bm,
        past_key_values,
        present_key_values: list | None,
        use_cache: bool,
        loop_blocks: list[torch.Tensor] | None,
        aux_terms: list[torch.Tensor],
        need_aux: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        core_delta_total = torch.zeros_like(h_base)
        for t in range(self.macro_loops):
            h_core = h_base + core_delta_total
            h_loop = h_core + self.macro_pass_emb.weight[t].view(1, 1, -1).to(dtype=h_core.dtype)
            pass_gate = torch.tanh(self.macro_gate[t]).to(dtype=h_core.dtype)
            if self.macro_loop_mode == "routed":
                tau = self.route_temp.clamp(min=1e-3)
                probs = F.softmax(self.jump_bias[t].float() / tau, dim=-1).to(dtype=h_core.dtype)
                cum_active = probs.cumsum(dim=-1)
                if need_aux:
                    aux_terms.append(cum_active.float().mean())
                loop_state = torch.zeros_like(h_loop)
                for k, j in enumerate(range(self.core_start, self.core_end)):
                    layer = self.layers[j]
                    rope = self.rope_local if layer.local else self.rope_global
                    layer_past = self._slice_past_kv(past_key_values, t + 1, j)
                    layer_bm = local_bm if layer.local else global_bm
                    p_k = probs[k]
                    c_k = cum_active[k]
                    entry_state = (1.0 - p_k) * loop_state + p_k * h_loop
                    loop_state, v0, present_kv, aux_j = self._call_layer(
                        layer,
                        entry_state,
                        rope,
                        pos_offset=pos_offset,
                        pos_ids=pos_ids,
                        global_mask=global_mask,
                        local_mask=local_mask,
                        key_padding_mask=key_padding_mask,
                        block_mask=layer_bm,
                        v0=v0,
                        layer_past=layer_past,
                        use_cache=use_cache,
                        blocks=loop_blocks,
                        delta_scale=c_k,
                        capture_v0=False,
                        need_aux=need_aux,
                    )
                    if need_aux and aux_j is not None:
                        aux_terms.append(aux_j)
                    if use_cache:
                        self._store_kv(present_key_values, t + 1, j, present_kv)
            else:
                loop_state = h_loop
                for j in range(self.core_start, self.core_end):
                    layer = self.layers[j]
                    rope = self.rope_local if layer.local else self.rope_global
                    layer_past = self._slice_past_kv(past_key_values, t + 1, j)
                    layer_bm = local_bm if layer.local else global_bm
                    loop_state, v0, present_kv, aux_j = self._call_layer(
                        layer,
                        loop_state,
                        rope,
                        pos_offset=pos_offset,
                        pos_ids=pos_ids,
                        global_mask=global_mask,
                        local_mask=local_mask,
                        key_padding_mask=key_padding_mask,
                        block_mask=layer_bm,
                        v0=v0,
                        layer_past=layer_past,
                        use_cache=use_cache,
                        blocks=loop_blocks,
                        delta_scale=None,
                        capture_v0=False,
                        need_aux=need_aux,
                    )
                    if need_aux and aux_j is not None:
                        aux_terms.append(aux_j)
                    if use_cache:
                        self._store_kv(present_key_values, t + 1, j, present_kv)
            core_delta_total = core_delta_total + pass_gate * (loop_state - h_loop)
        return core_delta_total, v0

    def _run_recurrent_macro_loops_attnres(
        self,
        blocks: list[torch.Tensor],
        partial: torch.Tensor | None,
        prelude_blocks: list[torch.Tensor],
        prelude_partial: torch.Tensor | None,
        prelude_state: torch.Tensor,
        block_size: int,
        v0: torch.Tensor | None,
        *,
        pos_offset: int,
        pos_ids: torch.Tensor | None,
        global_mask: torch.Tensor | None,
        local_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        global_bm,
        local_bm,
        past_key_values,
        present_key_values: list | None,
        use_cache: bool,
        aux_terms: list[torch.Tensor],
        need_aux: bool,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None, list[torch.Tensor] | None, torch.Tensor | None, torch.Tensor | None]:
        cur_blocks = blocks
        cur_partial = partial
        cur_block_acts: list[torch.Tensor] | None = None
        cur_partial_act: torch.Tensor | None = None
        is_routed = self._is_routed_macro
        s_in = prelude_state
        for t in range(self.macro_loops):
            state_log_bias = None
            if cur_block_acts is not None:
                state_acts = cur_block_acts if cur_partial is None else (cur_block_acts + [cur_partial_act])
                state_log_bias = torch.stack(state_acts).clamp(min=1e-6).log()
            h_state = self.macro_state_res(cur_blocks, cur_partial, state_log_bias)
            s_in = self.macro_adapter(
                torch.cat((self.macro_state_norm(h_state), self.macro_prelude_norm(prelude_state)), dim=-1)
            )
            s_in = s_in + self.macro_pass_emb.weight[t].view(1, 1, -1).to(dtype=s_in.dtype)
            pass_blocks = [s_in]
            pass_partial = None
            if is_routed:
                tau = self.route_temp.clamp(min=1e-3)
                probs = F.softmax(self.jump_bias[t].float() / tau, dim=-1)
                cum_active = probs.cumsum(dim=-1)
                if need_aux:
                    aux_terms.append(cum_active.mean())
                one = s_in.new_ones((), dtype=torch.float32)
                pass_block_acts: list[torch.Tensor] = [one]
                prev_partial_act: torch.Tensor | None = None
                for k, j in enumerate(range(self.core_start, self.core_end)):
                    layer = self.layers[j]
                    rope = self.rope_local if layer.local else self.rope_global
                    layer_past = self._slice_past_kv(past_key_values, t + 1, j)
                    layer_bm = local_bm if layer.local else global_bm
                    c_k = cum_active[k]
                    attn_acts = pass_block_acts if pass_partial is None else (pass_block_acts + [prev_partial_act])
                    attn_log_bias = torch.stack(attn_acts).clamp(min=1e-6).log()
                    mlp_log_bias = torch.stack(pass_block_acts + [c_k]).clamp(min=1e-6).log()
                    pass_partial, v0, present_kv, aux_j = self._call_layer(
                        layer,
                        pass_partial,
                        rope,
                        pos_offset=pos_offset,
                        pos_ids=pos_ids,
                        global_mask=global_mask,
                        local_mask=local_mask,
                        key_padding_mask=key_padding_mask,
                        block_mask=layer_bm,
                        v0=v0,
                        layer_past=layer_past,
                        use_cache=use_cache,
                        blocks=pass_blocks,
                        delta_scale=c_k,
                        attn_log_bias=attn_log_bias,
                        mlp_log_bias=mlp_log_bias,
                        capture_v0=False,
                        need_aux=need_aux,
                    )
                    if need_aux and aux_j is not None:
                        aux_terms.append(aux_j)
                    if use_cache:
                        self._store_kv(present_key_values, t + 1, j, present_kv)
                    prev_partial_act = c_k
                    if (k + 1) % block_size == 0:
                        pass_blocks.append(pass_partial)
                        pass_block_acts.append(c_k)
                        pass_partial = None
                        prev_partial_act = None
                cur_block_acts = pass_block_acts
                cur_partial_act = prev_partial_act
            else:
                for k, j in enumerate(range(self.core_start, self.core_end)):
                    layer = self.layers[j]
                    rope = self.rope_local if layer.local else self.rope_global
                    layer_past = self._slice_past_kv(past_key_values, t + 1, j)
                    layer_bm = local_bm if layer.local else global_bm
                    pass_partial, v0, present_kv, aux_j = self._call_layer(
                        layer,
                        pass_partial,
                        rope,
                        pos_offset=pos_offset,
                        pos_ids=pos_ids,
                        global_mask=global_mask,
                        local_mask=local_mask,
                        key_padding_mask=key_padding_mask,
                        block_mask=layer_bm,
                        v0=v0,
                        layer_past=layer_past,
                        use_cache=use_cache,
                        blocks=pass_blocks,
                        delta_scale=None,
                        capture_v0=False,
                        need_aux=need_aux,
                    )
                    if need_aux and aux_j is not None:
                        aux_terms.append(aux_j)
                    if use_cache:
                        self._store_kv(present_key_values, t + 1, j, present_kv)
                    if (k + 1) % block_size == 0:
                        pass_blocks.append(pass_partial)
                        pass_partial = None
            cur_blocks = pass_blocks
            cur_partial = pass_partial
        prelude_prefix = prelude_blocks if prelude_partial is None else (prelude_blocks + [prelude_partial])
        out_block_acts: list[torch.Tensor] | None = None
        if is_routed:
            one = s_in.new_ones((), dtype=torch.float32)
            out_block_acts = [one] * len(prelude_prefix) + cur_block_acts
        return prelude_prefix + cur_blocks, cur_partial, out_block_acts, cur_partial_act, v0

    def _run_recurrent_macro_loops_plain(
        self,
        h_cur: torch.Tensor,
        prelude_state: torch.Tensor,
        v0: torch.Tensor | None,
        *,
        pos_offset: int,
        pos_ids: torch.Tensor | None,
        global_mask: torch.Tensor | None,
        local_mask: torch.Tensor | None,
        key_padding_mask: torch.Tensor | None,
        global_bm,
        local_bm,
        past_key_values,
        present_key_values: list | None,
        use_cache: bool,
        aux_terms: list[torch.Tensor],
        need_aux: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h_state = h_cur
        is_routed = self._is_routed_macro
        for t in range(self.macro_loops):
            s_in = self.macro_adapter(
                torch.cat((self.macro_state_norm(h_state), self.macro_prelude_norm(prelude_state)), dim=-1)
            )
            s_in = s_in + self.macro_pass_emb.weight[t].view(1, 1, -1).to(dtype=s_in.dtype)
            h_state = s_in
            cum_active = None
            if is_routed:
                tau = self.route_temp.clamp(min=1e-3)
                probs = F.softmax(self.jump_bias[t].float() / tau, dim=-1)
                cum_active = probs.cumsum(dim=-1)
                if need_aux:
                    aux_terms.append(cum_active.mean())
            for k, j in enumerate(range(self.core_start, self.core_end)):
                layer = self.layers[j]
                rope = self.rope_local if layer.local else self.rope_global
                layer_past = self._slice_past_kv(past_key_values, t + 1, j)
                layer_bm = local_bm if layer.local else global_bm
                delta_scale = cum_active[k] if cum_active is not None else None
                h_state, v0, present_kv, aux_j = self._call_layer(
                    layer,
                    h_state,
                    rope,
                    pos_offset=pos_offset,
                    pos_ids=pos_ids,
                    global_mask=global_mask,
                    local_mask=local_mask,
                    key_padding_mask=key_padding_mask,
                    block_mask=layer_bm,
                    v0=v0,
                    layer_past=layer_past,
                    use_cache=use_cache,
                    blocks=None,
                    delta_scale=delta_scale,
                    capture_v0=False,
                    need_aux=need_aux,
                )
                if need_aux and aux_j is not None:
                    aux_terms.append(aux_j)
                if use_cache:
                    self._store_kv(present_key_values, t + 1, j, present_kv)
        return h_state, v0

    @torch.no_grad()
    def loop_diagnostics(self) -> dict:
        info: dict = {
            "self_loop_max": self.self_loop_max,
            "macro_loops": self.macro_loops,
            "macro_loop_mode": self.macro_loop_mode,
            "core_range": [self.core_start, self.core_end],
        }
        if self.self_loop_max > 1:
            active = [(i, layer) for i, layer in enumerate(self.layers) if layer.self_loop_max > 1]
            gate_fn = torch.sigmoid if self.self_loop_gate == "sigmoid" else torch.tanh
            gates = [float(gate_fn(layer.self_loop_gate.bias.float()).abs().mean().item()) for _, layer in active]
            signed = [float(gate_fn(layer.self_loop_gate.bias.float()).mean().item()) for _, layer in active]
            info["self_loop_gate"] = self.self_loop_gate
            info["self_loop_range"] = [self.self_loop_start, self.self_loop_end]
            info["self_loop_gate_abs_mean"] = round(sum(gates) / len(gates), 4)
            info["self_loop_gate_per_layer"] = [round(g, 4) for g in signed]
            rt = [layer._last_self_gate_mean for _, layer in active]
            if rt and all(v is not None for v in rt):
                info["self_loop_runtime_mean"] = round(sum(rt) / len(rt), 4)
                info["self_loop_runtime_per_layer"] = [round(float(v), 3) for v in rt]
        if self.macro_loops > 0:
            if self._is_recurrent_macro:
                d = self.cfg.d_model
                w = self.macro_adapter.weight.float()
                info["adapter_state_norm"] = round(float(w[:, :d].norm().item()), 4)
                info["adapter_prelude_norm"] = round(float(w[:, d:].norm().item()), 4)
                info["pass_emb_norms"] = [
                    round(float(self.macro_pass_emb.weight[t].float().norm().item()), 4)
                    for t in range(self.macro_loops)
                ]
            else:
                info["macro_gates"] = [round(float(torch.tanh(g.float()).item()), 4) for g in self.macro_gate]
            if self._is_routed_macro:
                tau = float(self.route_temp.clamp(min=1e-3).item())
                info["route_temp"] = round(tau, 4)
                passes = []
                for t in range(self.macro_loops):
                    p = F.softmax(self.jump_bias[t].float() / tau, dim=-1)
                    c = p.cumsum(dim=-1)
                    top_k = int(p.argmax().item())
                    passes.append({
                        "top_layer": self.core_start + top_k,
                        "top_prob": round(float(p[top_k].item()), 4),
                        "expected_active_frac": round(float(c.mean().item()), 4),
                        "jump_probs": [round(float(v), 4) for v in p.tolist()],
                    })
                info["macro_passes"] = passes
        return info

    def forward(
        self,
        input_ids: torch.Tensor,
        pos_offset: int | None = None,
        *,
        pos_ids: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None,
        use_cache: bool = False,
        eos_token_id: int | None = None,
        block_masks: tuple | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        past_len = past_key_values[0][0].shape[2] if past_key_values else 0
        if pos_offset is None:
            pos_offset = past_len
        T = input_ids.shape[1]
        if pos_ids is None and pos_offset + T > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence end {pos_offset + T} exceeds max_seq_len {self.cfg.max_seq_len}"
            )
        x = self.embed_drop(self.tok_emb(input_ids))

        kv_len = past_len + T
        global_mask = None
        local_mask = None
        global_bm = block_masks[0] if block_masks is not None else None
        local_bm = block_masks[1] if block_masks is not None else None
        has_local = self.cfg.sliding_window > 0 and self.cfg.global_attention_every > 1
        if T > 1 and block_masks is None:
            if key_padding_mask is not None and not bool(key_padding_mask.all().item()):
                q_pos = torch.arange(past_len, kv_len, device=x.device)
                k_pos = torch.arange(kv_len, device=x.device)
                causal = k_pos[None, :] <= q_pos[:, None]
                k_valid = key_padding_mask[:, None, None, :]
                q_valid = key_padding_mask[:, past_len:kv_len]
                diag = k_pos[None, :] == q_pos[:, None]
                safe_self = (~q_valid[:, None, :, None]) & diag[None, None, :, :]
                global_mask = (causal[None, None, :, :] & k_valid) | safe_self
                if has_local:
                    win = k_pos[None, :] >= q_pos[:, None] - (self.cfg.sliding_window - 1)
                    local_mask = (causal[None, None, :, :] & win[None, None, :, :] & k_valid) | safe_self
            elif past_len > 0:
                q_pos = torch.arange(past_len, kv_len, device=x.device)
                k_pos = torch.arange(kv_len, device=x.device)
                global_mask = k_pos[None, :] <= q_pos[:, None]
                if has_local:
                    local_mask = global_mask & (k_pos[None, :] >= q_pos[:, None] - (self.cfg.sliding_window - 1))
            elif eos_token_id is not None and (input_ids[:, :-1] == eos_token_id).any():
                pos = torch.arange(T, device=x.device)
                causal = pos[None, :] <= pos[:, None]
                doc_ids = F.pad((input_ids[:, :-1] == eos_token_id).cumsum(dim=1), (1, 0))
                same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :]).unsqueeze(1)
                global_mask = causal.unsqueeze(0).unsqueeze(0) & same_doc
                if has_local:
                    win = pos[None, :] >= pos[:, None] - (self.cfg.sliding_window - 1)
                    local_mask = (causal & win).unsqueeze(0).unsqueeze(0) & same_doc
            elif has_local and T > self.cfg.sliding_window:
                pos = torch.arange(T, device=x.device)
                local_mask = (pos[None, :] <= pos[:, None]) & (
                    pos[None, :] >= pos[:, None] - (self.cfg.sliding_window - 1)
                )

        v0 = None
        present_key_values = ([None] * self.num_kv_slots) if use_cache else None
        aux_terms: list[torch.Tensor] = []
        ponder_coef = float(getattr(self.cfg, "loop_ponder_coef", 0.0))
        need_aux = (self.self_loop_max > 1 or self.macro_loops > 0) and ponder_coef > 0.0
        blocks: list[torch.Tensor] | None = None
        partial: torch.Tensor | None = None
        if self.attn_res_blocks > 0:
            block_size = max(1, math.ceil(self.cfg.n_layers / self.attn_res_blocks))
            blocks = [x]
            partial = None
            block_acts: list[torch.Tensor] | None = None
            partial_act: torch.Tensor | None = None
            prelude_blocks = None
            prelude_partial = None
            prelude_state = None
            one_act = x.new_ones((), dtype=torch.float32) if self._is_routed_macro else None
            for i, layer in enumerate(self.layers):
                if self.macro_loops > 0 and self._is_recurrent_macro and i == self.core_start:
                    prelude_blocks = list(blocks)
                    prelude_partial = partial
                    prelude_state = self.macro_prelude_res(prelude_blocks, prelude_partial)
                rope = self.rope_local if layer.local else self.rope_global
                layer_past = self._slice_past_kv(past_key_values, 0, i)
                layer_bm = local_bm if layer.local else global_bm
                attn_log_bias = None
                mlp_log_bias = None
                if block_acts is not None:
                    attn_acts = block_acts if partial is None else (block_acts + [partial_act])
                    attn_log_bias = torch.stack(attn_acts).clamp(min=1e-6).log()
                    mlp_log_bias = torch.stack(block_acts + [one_act]).clamp(min=1e-6).log()
                partial, v0, present_kv, aux_i = self._call_layer(
                    layer,
                    partial,
                    rope,
                    pos_offset=pos_offset,
                    pos_ids=pos_ids,
                    global_mask=global_mask,
                    local_mask=local_mask,
                    key_padding_mask=key_padding_mask,
                    block_mask=layer_bm,
                    v0=v0,
                    layer_past=layer_past,
                    use_cache=use_cache,
                    blocks=blocks,
                    delta_scale=None,
                    attn_log_bias=attn_log_bias,
                    mlp_log_bias=mlp_log_bias,
                    capture_v0=(i == 0),
                    need_aux=need_aux,
                )
                if need_aux and aux_i is not None:
                    aux_terms.append(aux_i)
                if use_cache:
                    self._store_kv(present_key_values, 0, i, present_kv)
                if block_acts is not None:
                    partial_act = one_act
                if (i + 1) % block_size == 0 and (i + 1) < self.cfg.n_layers:
                    blocks.append(partial)
                    partial = None
                    if block_acts is not None:
                        block_acts.append(one_act)
                        partial_act = None
                if self.macro_loops > 0 and (i + 1) == self.core_end:
                    if self._is_recurrent_macro:
                        blocks, partial, block_acts, partial_act, v0 = self._run_recurrent_macro_loops_attnres(
                            blocks,
                            partial,
                            prelude_blocks,
                            prelude_partial,
                            prelude_state,
                            block_size,
                            v0,
                            pos_offset=pos_offset,
                            pos_ids=pos_ids,
                            global_mask=global_mask,
                            local_mask=local_mask,
                            key_padding_mask=key_padding_mask,
                            global_bm=global_bm,
                            local_bm=local_bm,
                            past_key_values=past_key_values,
                            present_key_values=present_key_values,
                            use_cache=use_cache,
                            aux_terms=aux_terms,
                            need_aux=need_aux,
                        )
                    else:
                        core_base = self.final_attn_res(blocks, partial)
                        loop_blocks = blocks + ([partial] if partial is not None else [])
                        core_delta, v0 = self._run_macro_loops(
                            core_base,
                            v0,
                            pos_offset=pos_offset,
                            pos_ids=pos_ids,
                            global_mask=global_mask,
                            local_mask=local_mask,
                            key_padding_mask=key_padding_mask,
                            global_bm=global_bm,
                            local_bm=local_bm,
                            past_key_values=past_key_values,
                            present_key_values=present_key_values,
                            use_cache=use_cache,
                            loop_blocks=loop_blocks,
                            aux_terms=aux_terms,
                            need_aux=need_aux,
                        )
                        if partial is None:
                            blocks = list(blocks[:-1]) + [blocks[-1] + core_delta]
                        else:
                            partial = partial + core_delta
            final_log_bias = None
            if block_acts is not None:
                final_acts = block_acts if partial is None else (block_acts + [partial_act])
                final_log_bias = torch.stack(final_acts).clamp(min=1e-6).log()
            h_cur = self.final_attn_res(blocks, partial, final_log_bias)
        else:
            h_cur = x
            prelude_state = None
            for i, layer in enumerate(self.layers):
                if self.macro_loops > 0 and self._is_recurrent_macro and i == self.core_start:
                    prelude_state = h_cur
                rope = self.rope_local if layer.local else self.rope_global
                layer_past = self._slice_past_kv(past_key_values, 0, i)
                layer_bm = local_bm if layer.local else global_bm
                h_cur, v0, present_kv, aux_i = self._call_layer(
                    layer,
                    h_cur,
                    rope,
                    pos_offset=pos_offset,
                    pos_ids=pos_ids,
                    global_mask=global_mask,
                    local_mask=local_mask,
                    key_padding_mask=key_padding_mask,
                    block_mask=layer_bm,
                    v0=v0,
                    layer_past=layer_past,
                    use_cache=use_cache,
                    blocks=None,
                    delta_scale=None,
                    capture_v0=(i == 0),
                    need_aux=need_aux,
                )
                if need_aux and aux_i is not None:
                    aux_terms.append(aux_i)
                if use_cache:
                    self._store_kv(present_key_values, 0, i, present_kv)
                if self.macro_loops > 0 and (i + 1) == self.core_end:
                    if self._is_recurrent_macro:
                        h_cur, v0 = self._run_recurrent_macro_loops_plain(
                            h_cur,
                            prelude_state,
                            v0,
                            pos_offset=pos_offset,
                            pos_ids=pos_ids,
                            global_mask=global_mask,
                            local_mask=local_mask,
                            key_padding_mask=key_padding_mask,
                            global_bm=global_bm,
                            local_bm=local_bm,
                            past_key_values=past_key_values,
                            present_key_values=present_key_values,
                            use_cache=use_cache,
                            aux_terms=aux_terms,
                            need_aux=need_aux,
                        )
                    else:
                        core_delta, v0 = self._run_macro_loops(
                            h_cur,
                            v0,
                            pos_offset=pos_offset,
                            pos_ids=pos_ids,
                            global_mask=global_mask,
                            local_mask=local_mask,
                            key_padding_mask=key_padding_mask,
                            global_bm=global_bm,
                            local_bm=local_bm,
                            past_key_values=past_key_values,
                            present_key_values=present_key_values,
                            use_cache=use_cache,
                            loop_blocks=None,
                            aux_terms=aux_terms,
                            need_aux=need_aux,
                        )
                        h_cur = h_cur + core_delta

        self.last_aux_loss = (torch.stack(aux_terms).mean() if aux_terms else None)
        x = h_cur

        logits = self.lm_head(self.norm(x))
        cap = self.cfg.logit_softcap
        if cap > 0:
            logits = (torch.tanh(logits.float() / cap) * cap).to(logits.dtype)
        if use_cache:
            return logits, present_key_values
        return logits
