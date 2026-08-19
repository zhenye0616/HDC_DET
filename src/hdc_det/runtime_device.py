"""Runtime device selection shared by SAM2-only entry points."""


def pick_device(requested=None):
    if requested:
        return requested
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"
