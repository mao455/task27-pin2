"""Local entry point. All caller inputs are explicit, and the only supported task is retrospective."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import zipfile
import numpy as np
import cv2
from vision import Engine, VERSION, clean_rgb, jpeg_rgb, describe, accepted
from history import ROOT, INDEX, Record, read_catalog, read_index, matching_families
from motion import Search, KEYS, VEC, inspect

def _range(a,b,n):
    if not (type(a)==type(b)==int and 0<=a<=b<n and a%5==b%5==0 and b-a<=240):
        raise ValueError("use aligned image ticks in this episode, 0..240 ticks apart")
    return list(range(a,b+1,5))

def load_clip(path):
    p=Path(path)
    if p.suffix!=".npz" or not p.is_file() or p.stat().st_size>300_000_000:
        raise ValueError("use an .npz file of at most 300 MB")
    with zipfile.ZipFile(p) as z:
        if (sorted(z.namelist())!=["rgb.npy","ticks.npy","view.npy"]
                or sum(x.file_size for x in z.infolist())>300_000_000):
            raise ValueError("only rgb, ticks, view are supported")
    with np.load(p,allow_pickle=False) as f:
        if f["view"].shape!=() or str(f["view"])!="top":
            raise ValueError("only Task 27 top RGB is supported")
        a=clean_rgb(f["rgb"])
        t=f["ticks"]
        if (len(a)>241 or t.shape!=(len(a),) or not np.issubdtype(t.dtype,np.integer)
                or np.any(t<0) or np.any(t>10**9) or np.any(np.diff(t.astype(np.int64))<=0)):
            raise ValueError("use 1..241 frames in increasing nonnegative control tick order")
    return a,t.astype(np.int64)

def _nearest(S,z,t,limit,family=None):
    if len(t)<2 or not np.all(np.diff(t)==5):
        raise ValueError("reference must use every fifth control tick")
    check=inspect(z,t)
    if check["status"]!="ok":
        return {"status":"unknown","reason":"reference has missing measurements","hits":[]}
    return S.find(int(t[-1]-t[0]),limit=limit,reference=check["metrics"],exclude_family=family)

def reference_from_record(S,k,start,stop,limit=3):
    if k not in S.catalog:
        raise ValueError("unknown episode")
    t=_range(start,stop,S.catalog[k]["n"])
    z=S.index[k][np.asarray(t)//5]
    return _nearest(S,z,t,limit,S.catalog[k]["family"])

def analyze_rgb(rgb,ticks,engine=None):
    a=clean_rgb(rgb)
    t=np.asarray(ticks)
    if (t.shape!=(len(a),) or len(t)>241 or not np.issubdtype(t.dtype,np.integer)
            or np.any(t<0) or np.any(t>10**9) or np.any(np.diff(t.astype(np.int64))<=0)):
        raise ValueError("invalid ticks")
    p=(engine if engine is not None else Engine()).predict(a)
    if len(t)==1:
        return dict(version=VERSION,tick=int(t[0]),**describe(p[0]))
    return inspect(p,t)

def searcher():
    return Search(*read_index())

def record_summary(k,start,stop,root=ROOT,index=INDEX):
    cat,pts=read_index(index,root)
    if k not in cat:
        raise ValueError("unknown episode")
    t=_range(start,stop,cat[k]["n"])
    p=pts[k][np.asarray(t)//5]
    if len(t)==1:
        r=dict(version=VERSION,tick=t[0],**describe(p[0]))
    else:
        r=inspect(p,t)
    r.update(id=k,family=cat[k]["family"])
    return r

def save_evidence(k,start,stop,out):
    dest=Path(out)
    if dest.exists():
        raise ValueError("choose a new evidence directory")
    r=record_summary(k,start,stop)
    rec=Record(k)
    times=_range(start,stop,len(rec.q))
    xx=list(rec.read(times))
    yy=list(rec.read(times,"left"))
    top=[jpeg_rgb(b) for b in xx]
    left=[jpeg_rgb(b) for b in yy]
    dest.mkdir(mode=0o700,parents=True)
    r["evidence"]=[]
    for t,raw,side in zip(times,xx,yy):
        row={"tick":t}
        for v,img in [("top",raw),("left",side)]:
            name="%s_%04d.jpg"%(v,t)
            (dest/name).write_bytes(img)
            row[v]={"file":name,"sha256":hashlib.sha256(img).hexdigest()}
        r["evidence"].append(row)
    np.savez(dest/"clip.npz",rgb=np.stack(top),ticks=np.array(times),view=np.array("top"))
    np.savez(dest/"joints.npz",ticks=np.arange(start,stop+1),q=rec.q[start:stop+1],u=rec.u[start:stop+1])
    (dest/"axes.json").write_bytes((ROOT/"axes.json").read_bytes())
    sheets=[]
    for i in np.unique(np.rint(np.linspace(0,len(times)-1,min(7,len(times)))).astype(int)):
        row=np.hstack([cv2.resize(v,(400,300),interpolation=cv2.INTER_AREA) for v in (top[i],left[i])])
        hdr=np.full((30,800,3),25,dtype="u1")
        cv2.putText(hdr,"top   t=%d"%times[i],(15,22),0,.64,(220,235,245),1,cv2.LINE_AA)
        cv2.putText(hdr,"left   t=%d"%times[i],(415,22),0,.64,(220,235,245),1,cv2.LINE_AA)
        sheets.extend([hdr,row])
    cv2.imwrite(str(dest/"views.jpg"),np.vstack(sheets)[:,:,::-1],[1,95])
    (dest/"measurements.json").write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    return {"status":r["status"],"id":k,"start":start,"stop":stop,"images":len(times)*2,
            "directory":str(dest),"metrics":r.get("metrics")}

def _test():
    if not (ROOT/"catalog.json").exists():
        model = Engine()
        arr = np.random.default_rng(7).integers(0, 256, size=(2,480,640,3), dtype=np.uint8)
        pred = model.predict(arr)
        if pred.shape != (2,2,4) or not np.isfinite(pred).all():
            raise ValueError("invalid network output")
        change = float(np.abs(pred - Engine().predict(arr[::-1])[::-1]).max())
        if change > .25 or accepted(model.predict(np.zeros_like(arr))).any():
            raise ValueError("reload or rejection check failed")
        return dict(status="ok",version=VERSION,mode="synthetic",history=False,
                    reload_max_delta=round(change,6),blank_rejected=True)
    S=searcher()
    keys=sorted(S.index)
    rec=Record(keys[0])
    rec.verify()
    a=np.stack([jpeg_rgb(b) for b in rec.read(rec.t[:3])])
    t=time.perf_counter()
    m=Engine()
    z=m.predict(a)
    d=float(np.max(np.abs(z-S.index[keys[0]][:3])))
    if not d<.25 or accepted(m.predict(np.zeros_like(a))).any():
        raise ValueError("engine verification failed")
    if not np.array_equal(accepted(z),accepted(S.index[keys[0]][:3])):
        raise ValueError("engine gate mismatch")
    return {"status":"ok","version":VERSION,"episodes":len(keys),
            "families":len({v["family"] for v in S.catalog.values()}),
            "indexed_frames":sum(len(v) for v in S.index.values()),"reload_max_delta":round(d,6),
            "engine_ms":round((time.perf_counter()-t)*1000,2)}

def main():
    p=argparse.ArgumentParser(description="Measure historical or supplied Task 27 overhead RGB. Local use only.")
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("selftest")
    sub.add_parser("fields")
    c=sub.add_parser("list")
    c.add_argument("--limit",type=int,default=5)
    for name in ["record","evidence","similar"]:
        c=sub.add_parser(name)
        c.add_argument("id");c.add_argument("start",type=int);c.add_argument("stop",type=int)
        if name=="evidence":c.add_argument("--out",required=True)
        if name=="similar":c.add_argument("--limit",type=int,default=3)
    c=sub.add_parser("analyze")
    c.add_argument("clip")
    c.add_argument("--nearest",type=int)
    c=sub.add_parser("find")
    c.add_argument("--ticks",type=int,required=True)
    c.add_argument("--sort",choices=KEYS,required=True)
    c.add_argument("--ascending",action="store_true")
    c.add_argument("--where",default="{}")
    c.add_argument("--limit",type=int,default=3)
    a=p.parse_args()
    if a.cmd=="selftest":return _test()
    if a.cmd=="fields":return {"status":"ok","metrics":KEYS,"similarity":VEC,"version":VERSION}
    if a.cmd in {"list","record","find","similar","evidence"} or (
        a.cmd=="analyze" and a.nearest is not None
    ):
        if not (ROOT/"catalog.json").exists():
            raise ValueError("no local gallery installed; use analyze without --nearest")
    if a.cmd=="list":
        if not 1<=a.limit<=1000:raise ValueError("choose 1..1000 records")
        return {"status":"ok","episodes":list(read_catalog().values())[:a.limit]}
    if a.cmd=="record":return record_summary(a.id,a.start,a.stop)
    if a.cmd=="similar":return reference_from_record(searcher(),a.id,a.start,a.stop,a.limit)
    if a.cmd=="evidence":return save_evidence(a.id,a.start,a.stop,a.out)
    if a.cmd=="analyze":
        x,t=load_clip(a.clip)
        m=Engine()
        z=m.predict(x)
        r=inspect(z,t) if len(t)>1 else dict(version=VERSION,tick=int(t[0]),**describe(z[0]))
        if a.nearest is not None:
            s=searcher()
            omit=matching_families(s,x)
            r["nearest"]=_nearest(s,z,t,a.nearest,omit)
            r["nearest"]["excluded_exact_families"]=sorted(omit)
            r["nearest"]["overlap_check"]="exact RGB frames only"
        return r
    if a.cmd=="find":return searcher().find(a.ticks,json.loads(a.where),a.sort,a.limit,ascending=a.ascending)

if __name__=="__main__":
    try:
        print(json.dumps(main(),ensure_ascii=False,allow_nan=False,separators=(",",":")))
    except (KeyError,ValueError,OSError,zipfile.BadZipFile,TypeError,OverflowError,cv2.error) as exc:
        print(json.dumps({"status":"unsupported","reason":str(exc)},ensure_ascii=False))
        sys.exit(2)
