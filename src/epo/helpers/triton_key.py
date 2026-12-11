"""Prime Triton's per-process cache key on a background thread."""

import threading

_THREAD = None


def prime_triton_key():
    """Compute ``triton.runtime.cache.triton_key()`` on a daemon thread.

    The first kernel lookup of a process hashes Triton's whole install
    (``libtriton.so`` plus its compiler / backend / language sources): 0.2 to
    0.4 s, measured with cProfile on the first VGGT-Omega and EPO-LM forwards.
    The result is ``functools.lru_cache``-d, so computing it once here, while
    the caller loads weights or builds modules, takes it off the first launch;
    ``hashlib`` and file reads release the GIL. Same key, same cache hits, so
    no output changes. A second call returns the first thread.

    Returns:
        The thread, or ``None`` when Triton is not installed.
    """
    global _THREAD
    if _THREAD is not None:
        return _THREAD
    try:
        from triton.runtime.cache import triton_key
    except ImportError:
        return None

    def run():
        try:
            triton_key()
        except Exception:  # noqa: BLE001 - the first launch computes it anyway
            pass

    _THREAD = threading.Thread(target=run, daemon=True)
    _THREAD.start()
    return _THREAD
