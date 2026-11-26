"""
Spuštění TensorRT enginu (.engine) na Jetsonu.

Na Jetsonu není pycuda, GPU paměť pro vstupy/výstupy proto alokuje PyTorch
(stejný princip používá torch2trt). Engine se staví z ONNX přes trtexec – viz models.py.
"""
import numpy as np


class TrtRunner:
    def __init__(self, engine_path):
        import tensorrt as trt
        import torch
        self.torch = torch
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("engine se nepodařilo načíst (jiná verze TensorRT?)")
        self.context = self.engine.create_execution_context()
        dtypes = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32}
        self.inputs, self.outputs, self.bindings = {}, {}, []
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            shape = tuple(self.engine.get_binding_shape(i))
            buf = torch.empty(shape, dtype=dtypes[self.engine.get_binding_dtype(i)], device="cuda")
            (self.inputs if self.engine.binding_is_input(i) else self.outputs)[name] = buf
            self.bindings.append(int(buf.data_ptr()))

    def input_shape(self, name):
        return tuple(self.inputs[name].shape)

    def __call__(self, **inputs):
        """Vstupy jako numpy pole (podle jména) → dict výstupů jako numpy pole."""
        torch = self.torch
        for name, arr in inputs.items():
            buf = self.inputs[name]
            buf.copy_(torch.from_numpy(np.ascontiguousarray(arr)).to(buf.dtype))
        if not self.context.execute_v2(self.bindings):
            raise RuntimeError("TensorRT inference selhala")
        torch.cuda.synchronize()
        return {name: buf.float().cpu().numpy() for name, buf in self.outputs.items()}
