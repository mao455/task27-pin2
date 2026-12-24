"""Inference for Task 27 unannotated overhead RGB. Does not import the training project."""
from pathlib import Path
import hashlib
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
WEIGHTS_SHA = "007dcf0d0e11c305d2a27a48c2a1e297a1250296fdb6f567ce9b7871ba165a68"
VERSION = "1.0.0"
NAMES = ("ball", "box")
GRID = np.stack(np.meshgrid(np.arange(80),np.arange(60)), -1).reshape(-1,2).astype("f")
def peak(z):
    """B x 2 x 60 x 80 -> B x 2 x (x, y, peak logit, gap to next spatial mode)."""
    z = np.asarray(z, dtype="f").reshape(len(z),2,-1)
    i = z.argmax(-1)
    near = GRID[i]
    d2 = ((GRID[:,0] - near[...,0,None])**2 + (GRID[:,1] - near[...,1,None])**2)
    m = z.max(-1)
    a = np.exp(np.where(d2 <= 9, z - m[...,None], -100.))
    a /= a.sum(-1,keepdims=True)
    xy = ((a @ GRID) + .5)*8
    margin = m - np.where(d2 >= 36, z, -100.).max(-1)
    return np.concatenate([xy,m[...,None],margin[...,None]], -1)

def accepted(z):
    return np.isfinite(z).all(-1) & (z[...,2] >= 0.0) & (z[...,3] >= .65)

def clean_rgb(a):
    a = np.asarray(a)
    if a.ndim != 4 or a.shape[1:] != (480,640,3) or a.dtype != np.uint8 or len(a) < 1:
        raise ValueError("provide uint8 top RGB [T,480,640,3]")
    return a

def jpeg_rgb(b):
    v = cv2.imdecode(np.frombuffer(b,dtype=np.uint8),cv2.IMREAD_COLOR)
    if v is None or v.shape != (480,640,3):
        raise ValueError("unreadable image or wrong resolution")
    return cv2.cvtColor(v,cv2.COLOR_BGR2RGB)

class Engine:
    """One instance per thread. Logical RGB, never consumes time, q, u, metadata or later frames."""
    def __init__(self,threads=2):
        model = BASE / "pin2.onnx"
        if hashlib.sha256(model.read_bytes()).hexdigest() != WEIGHTS_SHA:
            raise ValueError("wrong weights")
        cv2.setNumThreads(int(threads))
        self.net = cv2.dnn.readNetFromONNX(str(model))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    def predict(self, rgb):
        a = clean_rgb(rgb)
        out = []
        for first in range(0,len(a),16):
            batch = a[first:first+16]
            small = np.stack([cv2.resize(im,(320,240),interpolation=cv2.INTER_AREA) for im in batch])
            x = small.astype("f").transpose(0,3,1,2)/127.5-1.
            self.net.setInput(np.ascontiguousarray(x))
            z = peak(self.net.forward())
            flat = small.max((1,2,3)).astype(int)-small.min((1,2,3)).astype(int)<16
            z[flat,:,2:] = -100.
            out.append(z)
        return np.concatenate(out)
    def locate(self,rgb):
        return [describe(a) for a in self.predict(rgb)]

def describe(z):
    out = {"status":"ok" if accepted(z).all() else "unknown"}
    for name, a, ok in zip(NAMES,z,accepted(z)):
        out[name] = {"xy_px": np.round(a[:2].astype(float),2).tolist() if ok else None,
                     "peak":round(float(a[2]),4),"margin":round(float(a[3]),4),
                     "status":"ok" if ok else "unknown"}
    return out
