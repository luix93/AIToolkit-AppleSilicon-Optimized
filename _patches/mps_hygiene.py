"""MPS runtime hygiene patches for upstream `ostris/ai-toolkit` CUDA assumptions.

Fixes concrete MPS bugs found in the upstream codebase without modifying files:
  1. `torch.cuda.synchronize` / `torch.cuda.ipc_collect` no-op/redirect on MPS
     so `BaseSDTrainProcess.py` profiler (`torch_profiler`) and OOM recovery
     don't crash when CUDA isn't compiled.
  2. `BaseCaptioner` defaults `device='mps'` on macOS (Issue #815) and forces
     `cuda_graph=False` on MPS.
  3. Optional `toolkit.basic.flush()` throttling (`AITK_MPS_FLUSH_MIN_INTERVAL_S`)
     to avoid redundant `torch.mps.empty_cache()` stalls inside tight loops.

Kill switch: `AITK_MPS_HYGIENE=0`.
"""

import os
import time
import torch

from ._hardware import is_mps_available

TAG = "[aitk-mps/hygiene]"
_installed = False


def _pyav_torchaudio_load(uri, *args, **kwargs):
    """Pure-PyAV replacement for torchaudio.load when torchcodec dylibs are missing on macOS."""
    import av
    import numpy as np

    frame_offset = int(kwargs.get("frame_offset", 0))
    num_frames = int(kwargs.get("num_frames", -1))
    channels_first = bool(kwargs.get("channels_first", True))

    with av.open(str(uri)) as container:
        if not container.streams.audio:
            raise RuntimeError(f"No audio stream found in {uri}")
        stream = container.streams.audio[0]
        sr = int(stream.rate)
        chunks = []
        for frame in container.decode(stream):
            arr = frame.to_ndarray()
            if arr.ndim == 1:
                arr = arr[None, :]
            elif frame.format.is_packed:
                # packed: [1, samples * channels] -> [channels, samples]
                n_ch = stream.channels
                arr = arr.reshape(-1, n_ch).T
            if arr.dtype.kind in ("i", "u"):
                info = np.iinfo(arr.dtype)
                arr = arr.astype(np.float32) / float(max(abs(info.min), info.max))
            else:
                arr = arr.astype(np.float32, copy=False)
            chunks.append(arr)
    if not chunks:
        wav = torch.zeros((1, 0), dtype=torch.float32)
    else:
        wav = torch.from_numpy(np.concatenate(chunks, axis=1))
    if frame_offset > 0:
        wav = wav[:, frame_offset:]
    if num_frames > 0:
        wav = wav[:, :num_frames]
    if not channels_first:
        wav = wav.transpose(0, 1)
    return wav, sr


def _patch_torchaudio_in_process() -> bool:
    try:
        import torchaudio
    except Exception:
        return False
    if getattr(torchaudio, "_aitk_pyav_patched", False):
        return True
    orig_load = torchaudio.load

    def _safe_load(uri, *args, **kwargs):
        try:
            return orig_load(uri, *args, **kwargs)
        except Exception as e:
            if "torchcodec" in repr(e).lower() or "libtorchcodec" in repr(e).lower():
                return _pyav_torchaudio_load(uri, *args, **kwargs)
            raise

    torchaudio.load = _safe_load
    torchaudio._aitk_pyav_patched = True
    return True


class _ChainedWorkerInit:
    """Picklable worker_init_fn wrapper for macOS spawn DataLoader workers."""

    def __init__(self, orig_fn):
        self.orig_fn = orig_fn

    def __call__(self, worker_id):
        _patch_torchaudio_in_process()
        if self.orig_fn is not None:
            return self.orig_fn(worker_id)
        return None


def install() -> bool:
    global _installed
    if _installed or not is_mps_available():
        return False
    if os.environ.get("AITK_MPS_HYGIENE", "1") == "0":
        return False
    _installed = True

    patched = []

    # 1. Safe CUDA utility shims when CUDA is unavailable (macOS PyTorch wheels).
    if not torch.cuda.is_available():
        if hasattr(torch.cuda, "synchronize"):
            torch.cuda.synchronize = lambda device=None: torch.mps.synchronize()
            patched.append("cuda.synchronize->mps")
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect = lambda: None
            patched.append("cuda.ipc_collect->noop")
        if hasattr(torch.cuda, "manual_seed"):
            _orig_ms = torch.cuda.manual_seed

            def _safe_manual_seed(seed):
                try:
                    torch.mps.manual_seed(seed)
                except Exception:
                    pass
                try:
                    _orig_ms(seed)
                except Exception:
                    pass

            torch.cuda.manual_seed = _safe_manual_seed
            patched.append("cuda.manual_seed->mps")

    # 2. Patch BaseCaptioner default device ('cuda' -> 'mps') when imported later or now.
    try:
        import extensions_built_in.captioner.BaseCaptioner as bc

        orig_init = bc.CaptionConfig.__init__

        def _mps_caption_config_init(self, **kwargs):
            if kwargs.get("device") in (None, "cuda", "cuda:0"):
                kwargs = dict(kwargs)
                kwargs["device"] = "mps"
            if "cuda_graph" in kwargs:
                kwargs = dict(kwargs)
                kwargs["cuda_graph"] = False
            return orig_init(self, **kwargs)

        bc.CaptionConfig.__init__ = _mps_caption_config_init
        patched.append("BaseCaptioner.device->mps")
    except Exception:
        pass

    # 3. Fix Diffusers LTX-2 / LTX-2.5 RoPE float64 crash on MPS:
    #    LTX2VideoRotaryPosEmbed and LTX2RotaryPosEmbed1d build `torch.linspace(..., dtype=float64, device=mps)`.
    #    Run the tiny freq calculation in true fp64 on CPU and move the fp32 (cos, sin) back to MPS.
    try:
        import diffusers.models.transformers.transformer_ltx2 as _ltx2_tr
        import diffusers.pipelines.ltx2.connectors as _ltx2_cn

        _orig_ltx_v_rope = _ltx2_tr.LTX2AudioVideoRotaryPosEmbed.forward
        _orig_ltx_1d_rope = _ltx2_cn.LTX2RotaryPosEmbed1d.forward

        def _mps_ltx_v_rope(self, coords, device=None):
            tgt = torch.device(device) if device is not None else coords.device
            if tgt.type == "mps" and getattr(self, "double_precision", False):
                c, s = _orig_ltx_v_rope(self, coords.detach().cpu(), device=torch.device("cpu"))
                return c.to(tgt), s.to(tgt)
            return _orig_ltx_v_rope(self, coords, device=device)

        def _mps_ltx_1d_rope(self, batch_size, pos, device):
            tgt = torch.device(device)
            if tgt.type == "mps" and getattr(self, "double_precision", False):
                c, s = _orig_ltx_1d_rope(self, batch_size, pos, device=torch.device("cpu"))
                return c.to(tgt), s.to(tgt)
            return _orig_ltx_1d_rope(self, batch_size, pos, device=device)

        _ltx2_tr.LTX2AudioVideoRotaryPosEmbed.forward = _mps_ltx_v_rope
        _ltx2_cn.LTX2RotaryPosEmbed1d.forward = _mps_ltx_1d_rope
        patched.append("LTX2.RoPE(fp64->cpu->mps)")
    except Exception:
        pass

    # 3b. Fix torchaudio.load (torchcodec missing Homebrew FFmpeg dylibs on macOS)
    #     via PyAV fallback in both main process and spawned DataLoader workers.
    if _patch_torchaudio_in_process():
        try:
            import torch.utils.data as tud

            _orig_dl_init = tud.DataLoader.__init__

            def _mps_dl_init(self, *args, **kwargs):
                if kwargs.get("num_workers", 0) > 0:
                    kwargs = dict(kwargs)
                    kwargs["worker_init_fn"] = _ChainedWorkerInit(kwargs.get("worker_init_fn", None))
                return _orig_dl_init(self, *args, **kwargs)

            tud.DataLoader.__init__ = _mps_dl_init
            patched.append("torchaudio.load->PyAV")
        except Exception:
            patched.append("torchaudio.load->PyAV(main)")

    # 4. Optional flush() throttle (default 0 = disabled, keeps exact behavior).
    min_interval = float(os.environ.get("AITK_MPS_FLUSH_MIN_INTERVAL_S", "0"))
    if min_interval > 0:
        try:
            import gc
            import toolkit.basic as tb

            last_flush = [0.0]

            def _throttled_flush(garbage_collect=False):
                now = time.monotonic()
                if not garbage_collect and (now - last_flush[0]) < min_interval:
                    return
                last_flush[0] = now
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                if garbage_collect:
                    gc.collect()

            tb.flush = _throttled_flush
            patched.append(f"flush_throttle({min_interval}s)")
        except Exception:
            pass

    if patched:
        print(f"{TAG} Installed: {', '.join(patched)}")
    return True
