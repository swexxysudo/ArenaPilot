"""Use DirectML for fixed-size vision batches. Fall back per model on CPU."""

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import onnxruntime as ort

_device = ThreadPoolExecutor(max_workers=1, thread_name_prefix="directml")


@lru_cache(maxsize=5)
def _session(source, threads, batch, gpu):
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = 1 if gpu else threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    opts.enable_mem_pattern = not gpu
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    providers = ["CPUExecutionProvider"]
    if gpu:
        if batch:
            opts.add_free_dimension_override_by_name("n", batch)
        providers.insert(0, "DmlExecutionProvider")
    return ort.InferenceSession(source, sess_options=opts, providers=providers)


class VisionSession:
    def __init__(self, source, threads=1, batch=0, gpu_source=None):
        self.source = source
        self.threads = max(1, min(int(threads), 8))
        self.gpu = False
        if os.environ.get("ARENA_CPU") != "1" and "DmlExecutionProvider" in ort.get_available_providers():
            try:
                try:
                    self.net = _device.submit(_session, gpu_source or source, self.threads, batch, True).result()
                except Exception:
                    if gpu_source is None:
                        raise
                    self.net = _device.submit(_session, source, self.threads, batch, True).result()
                self.gpu = self.net.get_providers()[0] == "DmlExecutionProvider"
                if self.gpu:
                    return
            except Exception:
                pass
        self.net = _session(source, self.threads, 0, False)

    def get_inputs(self):
        return self.net.get_inputs()

    def run(self, outputs, inputs):
        try:
            if self.gpu:
                # DirectML sessions share an underlying device and allocator.
                return _device.submit(self.net.run, outputs, inputs).result()
            return self.net.run(outputs, inputs)
        except Exception:
            if not self.gpu:
                raise
            self.gpu = False
            self.net = _session(self.source, self.threads, 0, False)
            return self.net.run(outputs, inputs)
