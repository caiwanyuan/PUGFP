"""Optional, explicit NumPy/CuPy compute backend for the phase pipeline.

CPU installations never import CuPy. ``auto`` may fall back only during backend
initialization; errors after a CUDA solve has started are propagated. A private
CuPy pool limits this pipeline's cached device allocations without changing the
process-wide default allocator. The cap does not include CUDA context/library
allocations or allocations made by unrelated programs.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import importlib
import warnings

import numpy as np


class ComputeBackend:
    """Array backend and lifetime of one pipeline's optional CUDA allocator."""

    def __init__(self, *, requested="cpu", xp=np, device_id=0,
                 memory_limit_mb=8192, ols_tile_size=8192, fallback_reason=None,
                 device_metadata=None):
        self.xp = xp
        self.name = "cpu" if xp is np else "cuda"
        self.requested = requested
        self.device_id = device_id
        self.memory_limit_mb = memory_limit_mb
        self.ols_tile_size = ols_tile_size
        self.fallback_reason = fallback_reason
        self._device_metadata = dict(device_metadata or {})
        self._pool = None
        if self.name == "cuda":
            with xp.cuda.Device(device_id):
                self._pool = xp.cuda.MemoryPool()
                self._pool.set_limit(size=memory_limit_mb * 1024 * 1024)

    @contextmanager
    def scope(self):
        """Select the device, private allocator and strict CUDA linalg errors.

        Nesting is supported. GPU arrays can remain live after exit, so unused
        cached blocks are released explicitly with ``release_unused()`` instead
        of invalidating allocations at a nested scope boundary.
        """
        if self.name == "cpu":
            yield self
            return
        cupyx = importlib.import_module("cupyx")
        with self.xp.cuda.Device(self.device_id):
            with self.xp.cuda.using_allocator(self._pool.malloc):
                with cupyx.errstate(linalg="raise"):
                    yield self

    def asarray(self, array, dtype=None):
        return self.xp.asarray(array, dtype=dtype)

    def to_host(self, value):
        """Transfer resident arrays, including dictionaries of result maps."""
        if isinstance(value, dict):
            return {key: self.to_host(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.to_host(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.to_host(item) for item in value)
        if self.name == "cuda" and isinstance(value, self.xp.ndarray):
            with self.xp.cuda.Device(self.device_id):
                return self.xp.asnumpy(value)
        return value

    def synchronize(self):
        if self.name == "cuda":
            with self.xp.cuda.Device(self.device_id):
                self.xp.cuda.get_current_stream().synchronize()

    def release_unused(self):
        """Release only this backend's unused pool blocks; live arrays survive."""
        if self.name == "cuda":
            with self.xp.cuda.Device(self.device_id):
                self.synchronize()
                self._pool.free_all_blocks()

    def metadata(self):
        result = {
            "requested_backend": self.requested,
            "effective_backend": self.name,
            "fallback_reason": self.fallback_reason,
            "float_dtype": "float64",
            "ols_tile_size": self.ols_tile_size,
            "numpy_version": np.__version__,
            "cupy_version": None,
            "device_id": None,
            "device_name": None,
            "device_total_memory_bytes": None,
            "device_free_memory_bytes_at_initialization": None,
            "memory_limit_mb": None,
            "pool_used_bytes": 0,
            "pool_reserved_bytes": 0,
        }
        if self.name == "cuda":
            result.update(self._device_metadata)
            result.update({
                "cupy_version": self.xp.__version__,
                "device_id": self.device_id,
                "memory_limit_mb": self.memory_limit_mb,
            })
            with self.xp.cuda.Device(self.device_id):
                result["pool_used_bytes"] = int(self._pool.used_bytes())
                result["pool_reserved_bytes"] = int(self._pool.total_bytes())
        return result


def _positive_integer(value, name, *, allow_zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(name + " must be an integer")
    if value < (0 if allow_zero else 1):
        raise ValueError(name + (" must be nonnegative" if allow_zero else " must be positive"))
    return int(value)


def validate_compute_config(config=None):
    """Return normalized settings without importing CuPy or touching a GPU."""
    if config is None:
        config = {}
    if not isinstance(config, Mapping):
        raise ValueError("compute configuration must be an object/dict")
    unknown = set(config) - {"backend", "device_id", "memory_limit_mb", "ols_tile_size"}
    if unknown:
        raise ValueError("Unknown compute configuration keys: " + ", ".join(sorted(map(str, unknown))))
    requested = config.get("backend", "cpu")
    if not isinstance(requested, str) or requested not in ("cpu", "cuda", "auto"):
        raise ValueError("compute.backend must be 'cpu', 'cuda', or 'auto'")
    device_id = _positive_integer(config.get("device_id", 0), "compute.device_id", allow_zero=True)
    memory_limit_mb = _positive_integer(config.get("memory_limit_mb", 8192), "compute.memory_limit_mb")
    tile = _positive_integer(config.get("ols_tile_size", 8192 if requested == "cpu" else 65536),
                             "compute.ols_tile_size")
    return dict(backend=requested, device_id=device_id,
                memory_limit_mb=memory_limit_mb, ols_tile_size=tile)


def resolve_backend(config=None):
    """Validate and initialize ``cpu``, strict ``cuda``, or startup-only ``auto``.

    The dedicated config block accepts backend, device_id, memory_limit_mb and
    ols_tile_size. GPU defaults target a 12 GiB device with an 8 GiB pool cap.
    No installation, environment changes or driver changes are performed.
    """
    config = validate_compute_config(config)
    requested, device_id = config["backend"], config["device_id"]
    common = dict(requested=requested, device_id=device_id,
                  memory_limit_mb=config["memory_limit_mb"],
                  ols_tile_size=config["ols_tile_size"])
    if requested == "cpu":
        return ComputeBackend(**common)
    try:
        cp = importlib.import_module("cupy")
        count = int(cp.cuda.runtime.getDeviceCount())
        if device_id >= count:
            raise RuntimeError("CUDA device_id %d is unavailable; detected %d device(s)" % (device_id, count))
        with cp.cuda.Device(device_id):
            properties = cp.cuda.runtime.getDeviceProperties(device_id)
            free, total = cp.cuda.runtime.memGetInfo()
            name = properties.get("name", "CUDA device")
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="replace")
            device_metadata = {
                "device_name": str(name),
                "device_total_memory_bytes": int(total),
                "device_free_memory_bytes_at_initialization": int(free),
                "cuda_runtime_version": int(cp.cuda.runtime.runtimeGetVersion()),
                "cuda_driver_version": int(cp.cuda.runtime.driverGetVersion()),
                "compute_capability": "%s.%s" % (properties.get("major", "?"),
                                                  properties.get("minor", "?")),
            }
            backend = ComputeBackend(xp=cp, device_metadata=device_metadata, **common)
            # Exercise runtime/JIT and the batched float64 linear algebra used
            # by OLS, so missing CUDA library components fail before a capture.
            # Startup detection alone is not a real-data performance benchmark.
            with backend.scope():
                probe = cp.asarray([1., 2.], dtype=cp.float64)
                if float(cp.sum(probe * probe).item()) != 5.:
                    raise RuntimeError("CUDA float64 startup probe failed")
                matrices = cp.broadcast_to(cp.eye(3, dtype=cp.float64), (2, 3, 3)).copy()
                inverse = cp.linalg.inv(matrices)
                eigenvalues = cp.linalg.eigvalsh(matrices)
                if not bool(cp.all(inverse == matrices).item()) or not bool(cp.all(eigenvalues == 1.).item()):
                    raise RuntimeError("CUDA batched float64 linear-algebra startup probe failed")
                backend.synchronize()
                del probe, matrices, inverse, eigenvalues
            backend.release_unused()
            return backend
    except Exception as exc:
        message = "%s: %s" % (type(exc).__name__, exc)
        if requested == "cuda":
            raise RuntimeError(
                "CUDA backend could not initialize (" + message + "). "
                "Check the NVIDIA driver and the CuPy CUDA package with check_gpu.py. "
                "Select compute.backend='cpu' explicitly to run without CUDA."
            ) from exc
        warnings.warn("CUDA auto initialization failed; using CPU. " + message,
                      RuntimeWarning, stacklevel=2)
        return ComputeBackend(fallback_reason=message, **common)


__all__ = ["ComputeBackend", "resolve_backend", "validate_compute_config"]
