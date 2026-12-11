"""VAKV: a block-granular, utility-aware, three-tier KV cache for HuggingFace models.

``VAKVCache`` is a drop-in ``transformers.Cache``. Each layer's KV state is cut into
fixed-size token blocks. Each block lives in one of three physical tiers:

* hot  - GPU memory, fp16
* warm - pinned host DRAM, fp16
* cold - an append-only file on local storage, group-wise INT4 (or fp16)

Two decode modes are supported:

* ``lossless`` - every block is gathered back onto the GPU just in time for its
  layer's attention (warm blocks of layer i+1 are prefetched on a side CUDA stream
  while layer i computes). Outputs are identical to a plain ``DynamicCache``;
  only the *resident* KV footprint changes.
* ``sparse`` - for decode steps, attention is computed over a fixed token budget:
  sink blocks + the most recent blocks + the top-k remaining blocks ranked by a
  utility score whose attention term is a query-aware upper bound on the block's
  attention logit (computed from per-block channel-wise key min/max, as in Quest).

Block placement across tiers is periodically recomputed from a utility score that
combines an EMA of the attention term, recency of use, frequency of use and a
sink/prefix indicator.

Prefill is always exact (all blocks are gathered), and cold-tier demotion is
deferred until decoding starts, so lossy INT4 storage never affects prefill.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from .quant import Int4Tensor, quantize_int4, dequantize_int4

HOT, WARM, COLD = 0, 1, 2


@dataclass
class VAKVConfig:
    mode: str = "lossless"               # "lossless" | "sparse"
    block_size: int = 64
    hot_tokens: int = 1024               # per-layer GPU budget for full blocks
    warm_tokens: Optional[int] = None    # per-layer host budget (None = unlimited)
    cold_format: str = "int4"            # "int4" | "fp16"
    cold_dir: Optional[str] = None
    attn_budget_tokens: int = 2048       # sparse mode: tokens attended per decode step
    sink_blocks: int = 1
    recent_blocks: int = 4
    selection: str = "utility"           # "utility" | "attention" | "recency" | "window"
    w_attn: float = 0.45
    w_recency: float = 0.35
    w_freq: float = 0.10
    w_prefix: float = 0.10
    ema: float = 0.5
    rebalance_interval: int = 8
    prefetch: bool = True
    group_size: int = 32

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VAKVStats:
    hits_hot: int = 0
    hits_warm: int = 0
    hits_cold: int = 0
    h2d_bytes: int = 0
    disk_read_bytes: int = 0
    disk_write_bytes: int = 0
    promotions: int = 0
    demotions: int = 0
    rebalances: int = 0
    rebalance_time_s: float = 0.0
    gather_time_s: float = 0.0
    score_time_s: float = 0.0

    def hit_ratio(self) -> float:
        tot = self.hits_hot + self.hits_warm + self.hits_cold
        return self.hits_hot / tot if tot else 1.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hot_hit_ratio"] = self.hit_ratio()
        return d


class ColdStore:
    """Append-only file holding serialized cold blocks."""

    def __init__(self, directory: Optional[str] = None):
        directory = directory or os.path.join(tempfile.gettempdir(), "vakv_cold")
        os.makedirs(directory, exist_ok=True)
        self.path = os.path.join(directory, f"cold_{uuid.uuid4().hex}.bin")
        self.f = open(self.path, "w+b")
        self.size = 0
        self.live_bytes = 0

    def write(self, parts: List[torch.Tensor]) -> Tuple[int, List[Tuple[torch.dtype, tuple, int]]]:
        offset = self.size
        meta = []
        self.f.seek(offset)
        for t in parts:
            t = t.contiguous().cpu()
            raw = t.view(torch.uint8).numpy().tobytes()
            self.f.write(raw)
            meta.append((t.dtype, tuple(t.shape), len(raw)))
            self.size += len(raw)
        n = self.size - offset
        self.live_bytes += n
        return offset, meta

    def read(self, offset: int, meta) -> List[torch.Tensor]:
        total = sum(m[2] for m in meta)
        self.f.seek(offset)
        buf = bytearray(self.f.read(total))
        out, pos = [], 0
        for dtype, shape, n in meta:
            t = torch.frombuffer(buf, dtype=torch.uint8, count=n, offset=pos).view(dtype).reshape(shape)
            out.append(t)
            pos += n
        return out

    def release(self, nbytes: int):
        self.live_bytes -= nbytes

    def close(self):
        try:
            self.f.close()
            os.remove(self.path)
        except OSError:
            pass


class VAKVLayer(CacheLayerMixin):
    is_sliding = False
    is_compileable = False

    def __init__(self, cache: "VAKVCache", layer_idx: int):
        super().__init__()
        self.cache = cache
        self.cfg = cache.cfg
        self.layer_idx = layer_idx
        self.n_blocks = 0
        self.tier: List[int] = []
        self.has_warm: List[bool] = []
        self.hot: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.cold: Dict[int, Tuple[int, list, int]] = {}
        self.warm_k: Optional[torch.Tensor] = None  # pinned [cap_tokens, H, D]
        self.warm_v: Optional[torch.Tensor] = None
        self.tail_k: Optional[torch.Tensor] = None  # GPU [t, H, D]
        self.tail_v: Optional[torch.Tensor] = None
        self.kmax: Optional[torch.Tensor] = None    # GPU [cap_blocks, H, D]
        self.kmin: Optional[torch.Tensor] = None
        self.attn_ema = torch.zeros(0)
        self.last_used = torch.zeros(0)
        self.use_count = torch.zeros(0)
        self._stage = None
        self._stage_ev = None
        self.prefetched: Optional[Tuple[torch.Tensor, torch.Tensor, torch.cuda.Event, int]] = None

    # ----------------------------------------------------------------- basics
    def lazy_initialization(self, key_states, value_states):
        self.dtype, self.device = key_states.dtype, key_states.device
        _, self.H, _, self.D = key_states.shape
        self.gs = min(self.cfg.group_size, self.D)
        B = self.cfg.block_size
        self.tail_k = torch.empty((0, self.H, self.D), dtype=self.dtype, device=self.device)
        self.tail_v = torch.empty_like(self.tail_k)
        self.kmax = torch.empty((64, self.H, self.D), dtype=self.dtype, device=self.device)
        self.kmin = torch.empty_like(self.kmax)
        pin = self.device.type == "cuda"
        self.warm_k = torch.empty((64 * B, self.H, self.D), dtype=self.dtype, pin_memory=pin)
        self.warm_v = torch.empty_like(self.warm_k, pin_memory=pin)
        self.is_initialized = True

    @property
    def tail_len(self) -> int:
        return 0 if self.tail_k is None else self.tail_k.shape[0]

    def get_seq_length(self) -> int:
        return self.n_blocks * self.cfg.block_size + self.tail_len

    def get_max_length(self) -> int:
        return -1

    def budget_blocks(self) -> int:
        return max(1, self.cfg.attn_budget_tokens // self.cfg.block_size)

    def sparse_active(self, query_length: int) -> bool:
        return self.cfg.mode == "sparse" and query_length == 1 and self.n_blocks > self.budget_blocks()

    def get_mask_sizes(self, query_length: int) -> Tuple[int, int]:
        if self.sparse_active(query_length):
            return self.budget_blocks() * self.cfg.block_size + self.tail_len + query_length, 0
        return self.get_seq_length() + query_length, 0

    def offload(self):
        pass

    def prefetch(self):
        pass

    def block_bytes(self) -> int:
        return 2 * self.cfg.block_size * self.H * self.D * torch.tensor([], dtype=self.dtype).element_size()

    # ---------------------------------------------------------------- storage
    def _ensure_meta_capacity(self, n: int):
        if n > self.kmax.shape[0]:
            cap = max(n, 2 * self.kmax.shape[0])
            for name in ("kmax", "kmin"):
                old = getattr(self, name)
                new = torch.empty((cap, self.H, self.D), dtype=self.dtype, device=self.device)
                new[: old.shape[0]] = old
                setattr(self, name, new)
        if n > self.attn_ema.numel():
            pad = n - self.attn_ema.numel()
            self.attn_ema = torch.cat([self.attn_ema, torch.zeros(pad)])
            self.last_used = torch.cat([self.last_used, torch.full((pad,), float(self.cache.step))])
            self.use_count = torch.cat([self.use_count, torch.zeros(pad)])

    def _ensure_warm_capacity(self, n_blocks: int):
        need = n_blocks * self.cfg.block_size
        if need > self.warm_k.shape[0]:
            cap = max(need, 2 * self.warm_k.shape[0])
            pin = self.device.type == "cuda"
            for name in ("warm_k", "warm_v"):
                old = getattr(self, name)
                new = torch.empty((cap, self.H, self.D), dtype=self.dtype, pin_memory=pin)
                new[: old.shape[0]] = old
                setattr(self, name, new)

    def _form_blocks(self):
        B = self.cfg.block_size
        while self.tail_len >= B:
            k, v = self.tail_k[:B].clone(), self.tail_v[:B].clone()
            self.tail_k, self.tail_v = self.tail_k[B:], self.tail_v[B:]
            i = self.n_blocks
            self.n_blocks += 1
            self._ensure_meta_capacity(self.n_blocks)
            self.kmax[i] = k.amax(dim=0)
            self.kmin[i] = k.amin(dim=0)
            self.tier.append(HOT)
            self.has_warm.append(False)
            self.hot[i] = (k, v)
        if self.tail_len == 0 or self.tail_k.storage_offset() > 0:
            self.tail_k, self.tail_v = self.tail_k.clone(), self.tail_v.clone()

    def _block_range(self, i: int) -> slice:
        B = self.cfg.block_size
        return slice(i * B, (i + 1) * B)

    def _read_cold(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        offset, meta, nbytes = self.cold[i]
        parts = self.cache.cold_store.read(offset, meta)
        self.cache.stats.disk_read_bytes += nbytes
        if self.cfg.cold_format == "int4":
            shape = (self.cfg.block_size, self.H, self.D)
            kq = Int4Tensor(parts[0], parts[1], parts[2], shape, self.dtype, self.gs)
            vq = Int4Tensor(parts[3], parts[4], parts[5], shape, self.dtype, self.gs)
            return dequantize_int4(kq, self.device), dequantize_int4(vq, self.device)
        return parts[0].to(self.device), parts[1].to(self.device)

    def _write_cold(self, i: int, k: torch.Tensor, v: torch.Tensor):
        if self.cfg.cold_format == "int4":
            kq = quantize_int4(k.to(self.device), self.gs)
            vq = quantize_int4(v.to(self.device), self.gs)
            parts = [kq.packed, kq.scale, kq.minv, vq.packed, vq.scale, vq.minv]
        else:
            parts = [k, v]
        offset, meta = self.cache.cold_store.write(parts)
        nbytes = sum(m[2] for m in meta)
        self.cache.stats.disk_write_bytes += nbytes
        self.cold[i] = (offset, meta, nbytes)

    def move(self, i: int, target: int):
        """Change block i's residency tier.

        KV blocks are immutable once formed, so a copy written to a lower tier stays valid
        after the block is promoted. Demotion to a tier that already holds a copy is free;
        the cold tier is written at most once per block (write-once backing store).
        """
        src = self.tier[i]
        if src == target:
            return
        st = self.cache.stats
        r = self._block_range(i)

        def materialize():
            if src == HOT:
                return self.hot[i]
            if self.has_warm[i]:
                return self.warm_k[r], self.warm_v[r]
            return self._read_cold(i)

        if target == HOT:
            k, v = materialize()
            self.hot[i] = (k.to(self.device, non_blocking=True).clone(), v.to(self.device, non_blocking=True).clone())
            st.promotions += 1
        elif target == WARM:
            if not self.has_warm[i]:
                k, v = materialize()
                self._ensure_warm_capacity(i + 1)
                self.warm_k[r].copy_(k)
                self.warm_v[r].copy_(v)
                self.has_warm[i] = True
            self.hot.pop(i, None)
            if src == HOT:
                st.demotions += 1
            else:
                st.promotions += 1
        else:  # COLD
            if i not in self.cold:
                k, v = materialize()
                self._write_cold(i, k, v)
            self.hot.pop(i, None)
            self.has_warm[i] = False  # host copy released under the warm budget
            st.demotions += 1
        self.tier[i] = target

    # ---------------------------------------------------------------- scoring
    def attention_scores(self) -> Optional[torch.Tensor]:
        """Upper bound of q.k over each block, max over heads (Quest-style)."""
        q = self.cache.queries.get(self.layer_idx)
        if q is None or self.n_blocks == 0:
            return None
        t0 = time.perf_counter()
        Hq = q.shape[0]
        G = Hq // self.H
        qg = q.view(self.H, G, self.D).float()                     # [H, G, D]
        kmax = self.kmax[: self.n_blocks].float().unsqueeze(2)     # [n, H, 1, D]
        kmin = self.kmin[: self.n_blocks].float().unsqueeze(2)
        bound = torch.maximum(qg * kmax, qg * kmin).sum(-1)        # [n, H, G]
        s = bound.amax(dim=(1, 2)).cpu()
        self.cache.stats.score_time_s += time.perf_counter() - t0
        return s

    @staticmethod
    def _minmax(x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo + 1e-6)

    def utility(self, attn: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        n = self.n_blocks
        dt = (self.cache.step - self.last_used[:n]).clamp_min(0)
        rec = 1.0 / (1.0 + dt / max(1, cfg.rebalance_interval))
        cnt = self.use_count[:n]
        freq = torch.log1p(cnt) / math.log1p(max(1.0, float(cnt.max()) if n else 1.0))
        prefix = torch.zeros(n)
        prefix[: min(n, cfg.sink_blocks)] = 1.0
        return cfg.w_attn * attn + cfg.w_recency * rec + cfg.w_freq * freq + cfg.w_prefix * prefix

    def select_blocks(self, attn_now: Optional[torch.Tensor]) -> List[int]:
        cfg, n = self.cfg, self.n_blocks
        budget = self.budget_blocks()
        sink = list(range(min(cfg.sink_blocks, n)))
        recent = list(range(max(len(sink), n - cfg.recent_blocks), n))
        fixed = sorted(set(sink + recent))
        k = budget - len(fixed)
        if k <= 0:
            return fixed[-budget:]
        candidates = torch.ones(n, dtype=torch.bool)
        candidates[fixed] = False
        if cfg.selection == "window":
            # StreamingLLM-style: sink + the most recent blocks only
            extra = [i for i in range(n - 1, -1, -1) if candidates[i]][:k]
            return sorted(fixed + extra)
        a = self._minmax(attn_now) if attn_now is not None else torch.zeros(n)
        if cfg.selection == "attention":
            score = a
        elif cfg.selection == "recency":
            c = VAKVConfig(**{**cfg.to_dict(), "w_attn": 0.0})
            saved, self.cfg = self.cfg, c
            score = self.utility(torch.zeros(n))
            self.cfg = saved
        else:
            score = self.utility(a)
        score = score.masked_fill(~candidates, float("-inf"))
        top = torch.topk(score, k).indices.tolist()
        return sorted(fixed + top)

    # ----------------------------------------------------------------- gather
    def _gather_into(self, out_k, out_v, blocks: List[int], stream=None) -> None:
        """Copy the given blocks contiguously into out_k/out_v (token-major)."""
        B = self.cfg.block_size
        st = self.cache.stats
        pos = 0
        j = 0
        while j < len(blocks):
            i = blocks[j]
            t = self.tier[i]
            if t == WARM:
                # coalesce runs of consecutive warm blocks into one H2D copy
                e = j
                while e + 1 < len(blocks) and blocks[e + 1] == blocks[e] + 1 and self.tier[blocks[e + 1]] == WARM:
                    e += 1
                nblk = e - j + 1
                src = slice(i * B, (i + nblk) * B)
                out_k[pos: pos + nblk * B].copy_(self.warm_k[src], non_blocking=True)
                out_v[pos: pos + nblk * B].copy_(self.warm_v[src], non_blocking=True)
                st.hits_warm += nblk
                st.h2d_bytes += nblk * self.block_bytes()
                pos += nblk * B
                j = e + 1
                continue
            if t == HOT:
                e = j
                while e + 1 < len(blocks) and blocks[e + 1] == blocks[e] + 1 and self.tier[blocks[e + 1]] == HOT:
                    e += 1
                nblk = e - j + 1
                if nblk > 1:
                    torch.cat([self.hot[b][0] for b in blocks[j: e + 1]], dim=0, out=out_k[pos: pos + nblk * B])
                    torch.cat([self.hot[b][1] for b in blocks[j: e + 1]], dim=0, out=out_v[pos: pos + nblk * B])
                    st.hits_hot += nblk
                    pos += nblk * B
                    j = e + 1
                    continue
                k, v = self.hot[i]
                st.hits_hot += 1
            else:
                k, v = self._read_cold(i)
                st.hits_cold += 1
                # cache fill on miss: keep a host copy so the next access is a warm hit
                self._ensure_warm_capacity(i + 1)
                r = self._block_range(i)
                self.warm_k[r].copy_(k)
                self.warm_v[r].copy_(v)
                self.has_warm[i] = True
                self.tier[i] = WARM
                st.promotions += 1
            out_k[pos: pos + B].copy_(k, non_blocking=True)
            out_v[pos: pos + B].copy_(v, non_blocking=True)
            pos += B
            j += 1

    def _gather_sparse(self, out_k, out_v, blocks: List[int]) -> None:
        """Order-free gather for sparse decode (q_len = 1, all-ones mask): keys already carry RoPE
        positions, so attention is invariant to key order. Hot blocks are gathered with one cat,
        warm blocks with one host-side index_select into a pinned staging buffer + one H2D copy."""
        B, st = self.cfg.block_size, self.cache.stats
        hot = [i for i in blocks if self.tier[i] == HOT]
        cold = [i for i in blocks if self.tier[i] == COLD]
        pos = 0
        if hot:
            n = len(hot) * B
            torch.cat([self.hot[i][0] for i in hot], dim=0, out=out_k[pos: pos + n])
            torch.cat([self.hot[i][1] for i in hot], dim=0, out=out_v[pos: pos + n])
            st.hits_hot += len(hot)
            pos += n
        for i in cold:  # miss: read from storage, dequantize on GPU, fill the warm tier
            k, v = self._read_cold(i)
            st.hits_cold += 1
            out_k[pos: pos + B].copy_(k)
            out_v[pos: pos + B].copy_(v)
            pos += B
            self._ensure_warm_capacity(i + 1)
            r = self._block_range(i)
            self.warm_k[r].copy_(k)
            self.warm_v[r].copy_(v)
            self.has_warm[i] = True
            self.tier[i] = WARM
            st.promotions += 1
        warm = [i for i in blocks if self.tier[i] == WARM and i not in cold]
        if warm:
            nw = len(warm)
            need = nw * B
            if self._stage is None or self._stage[0].shape[0] < need:
                cap = max(need, self.budget_blocks() * B)
                pin = self.device.type == "cuda"
                self._stage = (torch.empty((cap, self.H, self.D), dtype=self.dtype, pin_memory=pin),
                               torch.empty((cap, self.H, self.D), dtype=self.dtype, pin_memory=pin))
            elif self._stage_ev is not None:
                self._stage_ev.synchronize()
            idx = torch.tensor(warm, dtype=torch.long)
            wk = self.warm_k.view(-1, B, self.H, self.D)
            wv = self.warm_v.view(-1, B, self.H, self.D)
            sk = self._stage[0][:need].view(nw, B, self.H, self.D)
            sv = self._stage[1][:need].view(nw, B, self.H, self.D)
            torch.index_select(wk, 0, idx, out=sk)
            torch.index_select(wv, 0, idx, out=sv)
            out_k[pos: pos + need].copy_(self._stage[0][:need], non_blocking=True)
            out_v[pos: pos + need].copy_(self._stage[1][:need], non_blocking=True)
            if self.device.type == "cuda":
                self._stage_ev = torch.cuda.Event()
                self._stage_ev.record()
            st.hits_warm += nw
            st.h2d_bytes += nw * self.block_bytes()

    def launch_prefetch(self):
        """Lossless mode: asynchronously gather all full blocks of this layer."""
        if not self.is_initialized or self.n_blocks == 0 or self.device.type != "cuda":
            self.prefetched = None
            return
        stream = self.cache.prefetch_stream
        n_tok = self.n_blocks * self.cfg.block_size
        cap = n_tok + self.cfg.block_size + 64
        with torch.cuda.stream(stream):
            out_k = torch.empty((cap, self.H, self.D), dtype=self.dtype, device=self.device)
            out_v = torch.empty_like(out_k)
            self._gather_into(out_k, out_v, list(range(self.n_blocks)))
            ev = torch.cuda.Event()
            ev.record(stream)
        self.prefetched = (out_k, out_v, ev, self.n_blocks)

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        assert key_states.shape[0] == 1, "VAKVCache supports batch size 1"
        q_len = key_states.shape[-2]
        sparse = self.sparse_active(q_len)
        new_k = key_states[0].transpose(0, 1)  # [q, H, D]
        new_v = value_states[0].transpose(0, 1)
        self.tail_k = torch.cat([self.tail_k, new_k], dim=0)
        self.tail_v = torch.cat([self.tail_v, new_v], dim=0)

        t0 = time.perf_counter()
        attn_now = None
        if self.cfg.mode == "sparse" or self.cache.step % self.cfg.rebalance_interval == 0:
            attn_now = self.attention_scores()
            if attn_now is not None:
                a = self._minmax(attn_now)
                self.attn_ema[: self.n_blocks] = self.cfg.ema * self.attn_ema[: self.n_blocks] + (1 - self.cfg.ema) * a

        B, tl = self.cfg.block_size, self.tail_len
        if sparse:
            blocks = self.select_blocks(attn_now)
        else:
            blocks = list(range(self.n_blocks))
        idx = torch.tensor(blocks, dtype=torch.long)
        if len(blocks):
            self.last_used[idx] = float(self.cache.step)
            self.use_count[idx] += 1

        n_tok = len(blocks) * B
        pf = self.prefetched
        self.prefetched = None
        if not sparse and pf is not None and pf[3] == self.n_blocks and pf[0].shape[0] >= n_tok + tl:
            out_k, out_v, ev, _ = pf
            torch.cuda.current_stream().wait_event(ev)
            out_k.record_stream(torch.cuda.current_stream())
            out_v.record_stream(torch.cuda.current_stream())
        else:
            out_k = torch.empty((n_tok + tl, self.H, self.D), dtype=self.dtype, device=self.device)
            out_v = torch.empty_like(out_k)
            if sparse:
                self._gather_sparse(out_k, out_v, blocks)
            else:
                self._gather_into(out_k, out_v, blocks)
        out_k[n_tok: n_tok + tl] = self.tail_k
        out_v[n_tok: n_tok + tl] = self.tail_v
        keys = out_k[: n_tok + tl].transpose(0, 1).unsqueeze(0)
        values = out_v[: n_tok + tl].transpose(0, 1).unsqueeze(0)
        self.cache.stats.gather_time_s += time.perf_counter() - t0

        self._form_blocks()
        self.cache.after_layer(self.layer_idx, q_len)
        return keys, values

    # -------------------------------------------------------------- placement
    def rebalance(self, allow_cold: bool):
        cfg, n = self.cfg, self.n_blocks
        if n == 0:
            return
        if cfg.mode == "lossless":
            # Every non-hot block crosses PCIe each step regardless of which blocks are hot, so the
            # hot set is chosen for contiguity (sink + most recent blocks): the warm remainder is then
            # one run, gathered with a single H2D copy per layer.
            sink = list(range(min(cfg.sink_blocks, n)))
            order = sink + [i for i in range(n - 1, -1, -1) if i >= len(sink)]
        else:
            util = self.utility(self.attn_ema[:n])
            order = torch.argsort(util, descending=True).tolist()
        hot_k = cfg.hot_tokens // cfg.block_size
        warm_k = n if (cfg.warm_tokens is None or not allow_cold) else cfg.warm_tokens // cfg.block_size
        target = {}
        for r, i in enumerate(order):
            if r < hot_k:
                target[i] = HOT
            elif r < hot_k + warm_k:
                target[i] = WARM
            else:
                target[i] = COLD
        # demote first (frees GPU), then promote
        for i in order[::-1]:
            if target[i] > self.tier[i]:
                self.move(i, target[i])
        for i in order:
            if target[i] < self.tier[i]:
                self.move(i, target[i])

    # -------------------------------------------------------------- accounting
    def tier_bytes(self) -> Dict[str, int]:
        if not self.is_initialized:
            return {"hot": 0, "warm": 0, "cold": 0, "meta": 0, "tail": 0}
        bb = self.block_bytes()
        # every physical copy that exists is counted (backing copies included)
        hot = len(self.hot) * bb
        warm = sum(self.has_warm) * bb
        cold = sum(c[2] for c in self.cold.values())
        es = self.tail_k.element_size()
        tail = 2 * self.tail_len * self.H * self.D * es
        meta = 2 * self.n_blocks * self.H * self.D * es
        return {"hot": hot, "warm": warm, "cold": cold, "meta": meta, "tail": tail}


class VAKVCache(Cache):
    def __init__(self, model, cfg: Optional[VAKVConfig] = None):
        self.cfg = cfg or VAKVConfig()
        text_cfg = model.config.get_text_config(decoder=True)
        self.num_layers = text_cfg.num_hidden_layers
        layers = [VAKVLayer(self, i) for i in range(self.num_layers)]
        super().__init__(layers=layers)
        self.step = 0
        self.last_q_len = 0
        self.decode_started = False
        self.queries: Dict[int, torch.Tensor] = {}
        self.stats = VAKVStats()
        self.cold_store = ColdStore(self.cfg.cold_dir)
        self.prefetch_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        self._hooks = []
        self._install_query_hooks(model)

    # query capture ---------------------------------------------------------
    def _install_query_hooks(self, model):
        for module in model.modules():
            if hasattr(module, "q_proj") and hasattr(module, "layer_idx") and hasattr(module, "head_dim"):
                rope = getattr(sys.modules[type(module).__module__], "apply_rotary_pos_emb", None)
                if rope is None:
                    continue
                self._hooks.append(module.register_forward_pre_hook(self._make_hook(module, rope), with_kwargs=True))

    def _make_hook(self, module, rope):
        cache = self

        def hook(mod, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            pe = kwargs.get("position_embeddings")
            if hs is None or pe is None:
                return None
            with torch.no_grad():
                h = hs[:, -1:, :]
                q = mod.q_proj(h).view(1, 1, -1, mod.head_dim).transpose(1, 2)
                cos, sin = pe
                q, _ = rope(q, q, cos[:, -1:], sin[:, -1:])
                cache.queries[mod.layer_idx] = q[0, :, 0, :]
            return None

        return hook

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    # Cache API ---------------------------------------------------------------
    def update(self, key_states, value_states, layer_idx: int, *args, **kwargs):
        return self.layers[layer_idx].update(key_states, value_states)

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0):
        return self.layers[layer_idx].get_mask_sizes(query_length)

    def after_layer(self, layer_idx: int, q_len: int):
        cfg = self.cfg
        if cfg.mode == "lossless" and cfg.prefetch and q_len == 1 and layer_idx + 1 < self.num_layers:
            self.layers[layer_idx + 1].launch_prefetch()
        if layer_idx == self.num_layers - 1:
            self._end_step(q_len)

    def _end_step(self, q_len: int):
        self.last_q_len = q_len
        is_decode = q_len == 1
        if is_decode:
            self.decode_started = True
        self.step += 1
        need = (not is_decode) or (self.step % self.cfg.rebalance_interval == 0)
        if need:
            t0 = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            allow_cold = self.decode_started
            for layer in self.layers:
                layer.prefetched = None
                layer.rebalance(allow_cold)
            self.stats.rebalances += 1
            self.stats.rebalance_time_s += time.perf_counter() - t0
        if self.cfg.mode == "lossless" and self.cfg.prefetch and torch.cuda.is_available():
            self.layers[0].launch_prefetch()

    # reporting ---------------------------------------------------------------
    def tier_bytes(self) -> Dict[str, int]:
        agg = {"hot": 0, "warm": 0, "cold": 0, "meta": 0, "tail": 0}
        for layer in self.layers:
            for k, v in layer.tier_bytes().items():
                agg[k] += v
        return agg

    def close(self):
        self.remove_hooks()
        self.cold_store.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
