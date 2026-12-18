"""Synchronized wall-clock stages, including transfers within the stage."""
from contextlib import contextmanager
from time import perf_counter


class ComputeTiming:
    def __init__(self, backend):
        self.backend = backend
        self.seconds = {}
        self.calls = {}

    @contextmanager
    def stage(self, name):
        self.backend.synchronize()
        start = perf_counter()
        try:
            yield
        finally:
            self.backend.synchronize()
            self.seconds[name] = self.seconds.get(name, 0.) + perf_counter() - start
            self.calls[name] = self.calls.get(name, 0) + 1

    def report(self):
        return {'clock': 'synchronized_wall_seconds',
                'includes_first_call_initialization': True,
                'stages': {name: {'seconds': value, 'calls': self.calls[name]}
                           for name, value in self.seconds.items()},
                'note': 'Stage times include host work and transfers inside each stage. '
                        'They are not CUDA kernel-only time or total experiment time.'}
