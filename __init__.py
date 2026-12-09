"""AIToolkit-AppleSilicon-Optimized — native PyTorch MPS / Metal 4.1 acceleration pack.

Drop into `<ai-toolkit>/extensions/applesilicon_optimized/` (no upstream fork
needed). Auto-loaded by `toolkit/extension.py` and `toolkit/util/get_model.py`
before built-in trainers and diffusion models initialize.

Master kill switch: `AITK_MPS_OPT=0`.
"""

AI_TOOLKIT_EXTENSIONS = []
AI_TOOLKIT_MODELS = []

try:
    from ._patches import install_all

    install_all()
except Exception as _e:
    print(f"[aitk-mps] Startup initialization skipped due to error: {_e!r}")
