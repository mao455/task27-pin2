"""Frozen local evidence format and index builder. Images are original JPEG bytes."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import os
import re
import time

import numpy as np
from vision import BASE, Engine, VERSION, WEIGHTS_SHA, jpeg_rgb

ROOT = BASE/"history"
INDEX = ROOT/"index.npz"

def read_catalog(root=ROOT):
    rows = json.loads((Path(root)/"catalog.json").read_bytes())
    result = {}
    for row in rows:
        k = row["id"]
        if not re.fullmatch("[0-9a-f]{16}",k) or k in result or set(row)!={"id","family","n"}:
            raise ValueError("bad evidence catalog")
        result[k] = row
    return result

def get_file(root,k,ext):
    if not re.fullmatch("[0-9a-f]{16}", k):
        raise ValueError("unknown episode identifier")
    p = Path(root)/"data"/(k+ext)
    if p.is_symlink() or p.resolve().parent != (Path(root).resolve()/"data"):
        raise ValueError("invalid evidence path")
    return p

class Record:
    def __init__(self,k,root=ROOT):
        self.id=k
        self.file=get_file(root,k,".rgb")
        with np.load(get_file(root,k,".npz"), allow_pickle=False) as r:
            if set(r.files) != {"t","offsets","q","u","sha"}:
                raise ValueError("invalid evidence fields")
            self.t, self.offsets = r["t"], r["offsets"]
            self.q, self.u, self.digest = r["q"], r["u"], r["sha"].tobytes()
        if not (np.array_equal(self.t,np.arange(0,len(self.q),5)) and
                self.q.shape==self.u.shape==(len(self.q),52) and
                np.isfinite(self.q).all() and np.isfinite(self.u).all() and
                self.offsets.shape==(len(self.t),3) and self.offsets[0,0]==0 and
                (np.diff(self.offsets,axis=1)>0).all() and
                np.array_equal(self.offsets[1:,0],self.offsets[:-1,2]) and
                self.offsets[-1,-1]==self.file.stat().st_size):
            raise ValueError("inconsistent evidence")
    def read(self,times,view="top"):
        if view not in ("top","left"):
            raise ValueError("available views: top, left")
        c=int(view=="left")
        with self.file.open("rb") as f:
            for t in times:
                if t<0 or t>=len(self.q) or t%5!=0:
                    raise ValueError("image tick must be a recorded multiple of 5")
                x,y=self.offsets[t//5,c:c+2]
                f.seek(int(x))
                yield f.read(int(y-x))
    def verify(self):
        h=hashlib.sha256()
        with self.file.open("rb") as f:
            for chunk in iter(lambda:f.read(4<<20),b""):
                h.update(chunk)
        if h.digest()!=self.digest:
            raise ValueError("evidence checksum mismatch "+self.id)

def _fingerprint(job):
    root,k=job
    rec=Record(k,root)
    return np.asarray([hashlib.sha256(jpeg_rgb(buf).tobytes()).digest()[:16] for buf in rec.read(rec.t)],dtype="|V16")

def fingerprints(destination,root=ROOT,workers=3):
    dest=Path(destination)
    if dest.exists():
        raise ValueError("choose a new .npy output file")
    keys=sorted(read_catalog(root))
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        digests=np.concatenate(list(pool.map(_fingerprint,[(root,k) for k in keys])))
    with dest.open("xb") as f:
        np.save(f,digests,allow_pickle=False)
    return {"frames":len(digests)}

def matching_families(S,x,root=ROOT):
    a=np.load(Path(root)/"fingerprints.npy",allow_pickle=False)
    if len(a)!=sum(len(v) for v in S.index.values()):
        raise ValueError("index and fingerprints differ")
    known={hashlib.sha256(frame.tobytes()).digest()[:16] for frame in x}
    matches=np.zeros(len(a),dtype=bool)
    for key in known:
        matches|=a==np.void(key)
    groups=set()
    offset=0
    for k in sorted(S.index):
        n=len(S.index[k])
        if matches[offset:offset+n].any():
            groups.add(S.catalog[k]["family"])
        offset+=n
    return groups

def _load():
    global _engine
    _engine=Engine(1)
def _predict(args):
    root,k=args
    rec=Record(k,root)
    rec.verify()
    raw=np.stack([jpeg_rgb(s) for s in rec.read(rec.t)])
    p=_engine.predict(raw)
    return k,p

def build(destination,root=ROOT,workers=3):
    """Rebuild under a new name. Requires only the release directory."""
    dest=Path(destination)
    if dest.exists() or dest.suffix!=".npz":
        raise ValueError("choose a new .npz output file")
    if not 1<=workers<=8:
        raise ValueError("workers must be 1..8")
    t0=time.monotonic()
    catalog=read_catalog(root)
    jobs=[(root,k) for k in sorted(catalog)]
    offsets=[0]
    pts=[]
    with concurrent.futures.ProcessPoolExecutor(workers,initializer=_load) as pool:
        for i,(k,p) in enumerate(pool.map(_predict,jobs)):
            assert k==jobs[i][1] and len(p)==(catalog[k]["n"]+4)//5
            pts.append(p)
            offsets.append(offsets[-1]+len(p))
            if i%50==49:
                print(json.dumps({"episodes":i+1,"frames":offsets[-1],"seconds":round(time.monotonic()-t0,2)}),flush=True)
    with dest.open("xb") as f:
        np.savez(f,version=np.array(VERSION),weights=np.array(WEIGHTS_SHA),ids=np.array([k for _,k in jobs]),offsets=np.array(offsets),points=np.concatenate(pts))
    return {"episodes":len(jobs),"frames":offsets[-1],"seconds":round(time.monotonic()-t0,3),"workers":workers}

def read_index(path=INDEX,root=ROOT):
    cat=read_catalog(root)
    with np.load(path,allow_pickle=False) as r:
        if str(r["version"])!=VERSION or str(r["weights"])!=WEIGHTS_SHA:
            raise ValueError("index and engine differ")
        keys=r["ids"].tolist()
        ptr=r["offsets"]
        points=r["points"]
    if (keys!=sorted(cat) or len(ptr)!=len(keys)+1 or ptr[0]!=0 or ptr[-1]!=len(points)
        or points.shape[1:]!=(2,4) or not np.isfinite(points).all()
        or not np.array_equal(np.diff(ptr),[(cat[k]["n"]+4)//5 for k in keys])):
        raise ValueError("bad index")
    return cat,{k:points[ptr[i]:ptr[i+1]] for i,k in enumerate(keys)}

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description="Rebuild the history index from the supplied JPEG records.")
    p.add_argument("destination")
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--fingerprints",action="store_true")
    args=p.parse_args()
    fn=fingerprints if args.fingerprints else build
    print(json.dumps(fn(args.destination,workers=args.workers)))
