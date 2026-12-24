"""Compare the two published Pin2 weight formats on synthetic RGB inputs."""
from pathlib import Path
import hashlib

import cv2
import numpy as np
from safetensors.torch import load_file
import torch

from net import Pin, decode
from vision import Engine, accepted


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    weights = Path(__file__).resolve().with_name("pin2.safetensors")
    if hashlib.sha256(weights.read_bytes()).hexdigest() != (
        "76d292dd9dc49595a61d097d1f184ce5a07e5eaebcf0b7d76efa463bdf697093"
    ):
        raise ValueError("unexpected PyTorch weights")
    model = Pin().eval()
    model.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
    engine = Engine()
    frames = np.random.default_rng(781).integers(0, 256, (4, 480, 640, 3), dtype=np.uint8)
    frames[1, 80:320, 120:340] = 180
    x = np.stack([cv2.resize(f, (320, 240), interpolation=cv2.INTER_AREA) for f in frames])
    x = x.astype("f").transpose(0, 3, 1, 2) / 127.5 - 1
    heat = model(torch.from_numpy(x))
    engine.net.setInput(np.ascontiguousarray(x))
    onnx_heat = engine.net.forward()
    np.testing.assert_allclose(heat.numpy(), onnx_heat, atol=0.002, rtol=0.0001)
    a = decode(heat).numpy()
    b = engine.predict(frames)
    np.testing.assert_array_equal(accepted(a), accepted(b))
    np.testing.assert_allclose(a, b, atol=0.25, rtol=0)
    print("OK", sum(t.numel() for t in model.parameters()), "parameters, max heat difference",
          float(np.max(np.abs(heat.numpy() - onnx_heat))))


if __name__ == "__main__":
    main()
