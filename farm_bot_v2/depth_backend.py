"""CPU ONNX inference for the Depth Anything V2 Small quantised checkpoint."""
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from .perception import model_size


class DepthAnything:
    def __init__(self, path, edge=280, threads=2):
        path = Path(path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f'{path} missing. Run scripts/download_model.sh first.')
        if not 56 <= edge <= 518 or not 1 <= threads <= 8:
            raise ValueError('Use inference_edge 56..518 and inference_threads 1..8')
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Avoid excess thread spinning on the WSL CPU during Gazebo rendering.
        opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
        opts.add_session_config_entry('session.inter_op.allow_spinning', '0')
        self.session = ort.InferenceSession(str(path), sess_options=opts,
                                            providers=['CPUExecutionProvider'])
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or len(inputs[0].shape) != 4:
            raise ValueError('Expected one NCHW RGB tensor')
        self.input = inputs[0]
        if self.input.type != 'tensor(float)':
            raise ValueError('Expected float32 image input')
        if isinstance(self.input.shape[1], int) and self.input.shape[1] != 3:
            raise ValueError('Unexpected number of input channels')
        self.output = self.session.get_outputs()[0].name
        self.edge = edge
        self.mean = np.array([.485, .456, .406], dtype=np.float32)
        self.std = np.array([.229, .224, .225], dtype=np.float32)

    def infer(self, rgb):
        h, w = rgb.shape[:2]
        nh, nw = model_size(h, w, self.edge)
        # Some exports have fixed sizes. Read the graph's shape directly.
        for dim, name in ((2, 'h'), (3, 'w')):
            size = self.input.shape[dim]
            if isinstance(size, int) and size > 0:
                if name == 'h':
                    nh = size
                else:
                    nw = size
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
        normalized = (resized.astype(np.float32) / 255.0 - self.mean) / self.std
        tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None, ...])
        raw = self.session.run([self.output], {self.input.name: tensor})[0]
        result = np.squeeze(raw)
        if result.ndim != 2 or not np.isfinite(result).all():
            raise ValueError(f'Unexpected depth output shape: {raw.shape}')
        return cv2.resize(result.astype(np.float32), (w, h),
                          interpolation=cv2.INTER_LINEAR)
