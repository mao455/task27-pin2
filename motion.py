"""Geometric queries about two observed centres over an explicit, closed time interval."""
import numpy as np
from vision import accepted,describe,VERSION

KEYS=("ball_move","box_move","relative_move","closing","gap0","gap1",
      "ball_dx","ball_dy","box_dx","box_dy","ball_part","box_part",
      "shared_move","path_ball","path_box","min_gap","max_gap")
VEC=("ball_dx","ball_dy","box_dx","box_dy","gap0","gap1","min_gap","max_gap")
def _length(v):
    return np.sqrt(np.sum(v*v,axis=-1))
def metrics(coords):
    """coords[...,time,2,xy]. Endpoint distances and signed decomposition in pixels."""
    b=coords[...,0,:]
    c=coords[...,1,:]
    b0,b1=b[...,0,:],b[...,-1,:]
    c0,c1=c[...,0,:],c[...,-1,:]
    db=b1-b0
    dc=c1-c0
    gap=_length(b-c)
    g0,g1=gap[...,0],gap[...,-1]
    # Average the two orders of replacing endpoint coordinates.
    ball_part=((g0-_length(b1-c0))+(_length(b0-c1)-g1))*.5
    box_part=(g0-g1)-ball_part
    rb,rc=_length(db),_length(dc)
    rv=_length(db-dc)
    values=(rb,rc,rv,g0-g1,g0,g1,db[...,0],db[...,1],dc[...,0],dc[...,1],
            ball_part,box_part,np.minimum(rb,rc)-rv,
            _length(np.diff(b,axis=-2)).sum(-1),_length(np.diff(c,axis=-2)).sum(-1),
            gap.min(-1),gap.max(-1))
    return dict(zip(KEYS,values))
def rounded(m):
    return {k:round(float(v),2) for k,v in m.items()}

def inspect(points,ticks):
    z=np.asarray(points)
    ts=np.asarray(ticks)
    if z.shape!=(len(ts),2,4) or len(ts)<2 or ts.ndim!=1 or not np.issubdtype(ts.dtype,np.integer):
        raise ValueError("at least two measurements with integer ticks are required")
    if ts[0]<0 or (ts[1:]<=ts[:-1]).any() or not np.isfinite(z).all():
        raise ValueError("non-finite coordinates or invalid tick order")
    good=accepted(z).all(-1)
    r={"version":VERSION,"status":"ok" if good.all() else "unknown",
       "ticks":ts.astype(int).tolist(),"units":"top RGB px, 640x480, x right y down",
       "valid":int(good.sum()),"missing":ts[~good].tolist(),
       "observations":[describe(a) for a in z],"metrics":None}
    if good.all():
        r["metrics"]=rounded(metrics(z[:,:,:2]))
    else:
        r["reason"]="missing or ambiguous centre in this interval"
    return r

def checked(where):
    if not isinstance(where,dict) or set(where)-set(KEYS):
        raise ValueError("unsupported field, see motion.KEYS")
    for key,bounds in where.items():
        if not isinstance(bounds,(tuple,list)) or len(bounds)!=2:
            raise ValueError("each range is [min,max] with null for either open end")
        for v in bounds:
            if v is not None and (isinstance(v,bool) or not isinstance(v,(float,int)) or not np.isfinite(v)):
                raise ValueError("finite numeric bounds only")
        if None not in bounds and bounds[0]>bounds[1]:
            raise ValueError("invalid bounds")
    return where

class Search:
    """No labels, filenames, timestamps or version text enter similarity."""
    def __init__(self,cat,index):
        self.catalog=cat
        self.index=index
        self.cache={}
    def windows(self,ticks):
        if type(ticks)!=int or ticks<5 or ticks>240 or ticks%5:
            raise ValueError("duration must be 5..240 control ticks in steps of 5")
        if ticks in self.cache:
            return self.cache[ticks]
        ids=[]
        starts=[]
        metrics_all=[]
        total=0
        n=ticks//5+1
        for k in sorted(self.index):
            a=self.index[k]
            if len(a)<n:
                continue
            ok=accepted(a).all(-1)
            valid=np.lib.stride_tricks.sliding_window_view(ok,n).all(-1)
            total+=len(valid)
            js=np.flatnonzero(valid)
            if len(js):
                w=a[js[:,None]+np.arange(n),:,:2]
                metrics_all.append(np.stack(list(metrics(w).values()),axis=-1))
                starts.append(js*5)
                ids.extend([k]*len(js))
        if not metrics_all:
            return [],np.array([],dtype=int),{k:np.array([]) for k in KEYS},total
        m=np.vstack(metrics_all)
        result=(np.asarray(ids),np.concatenate(starts),dict(zip(KEYS,m.T)),total)
        if len(self.cache)>=3:
            self.cache.pop(next(iter(self.cache)))
        self.cache[ticks]=result
        return result
    def find(self,ticks,where=None,sort=None,limit=3,reference=None,exclude_family=None,ascending=False):
        if type(limit)!=int or not 1<=limit<=30:
            raise ValueError("limit must be 1..30")
        where=checked({} if where is None else where)
        if reference is not None:
            if sort is not None or ascending:
                raise ValueError("similarity already defines order")
            if not isinstance(reference,dict) or any(k not in reference for k in VEC):
                raise ValueError("provide a complete measured reference")
            if not np.isfinite([float(reference[k]) for k in VEC]).all():
                raise ValueError("non-finite reference")
        elif sort not in KEYS:
            raise ValueError("select a metric to sort by")
        ids,start,m,total=self.windows(ticks)
        keep=np.ones(len(start),dtype=bool)
        for key,(lo,hi) in where.items():
            if lo is not None:keep&=m[key]>=lo
            if hi is not None:keep&=m[key]<=hi
        if reference is None:
            score=m[sort]
        else:
            score=np.sqrt(np.mean([(m[k]-float(reference[k]))**2 for k in VEC],axis=0))
            ascending=True
        cand=np.flatnonzero(keep)
        rank=cand[np.argsort(score[cand] if ascending else -score[cand],kind="stable")]
        hits=[]
        groups=set()
        for i in rank:
            k=str(ids[i])
            group=self.catalog[k]["family"]
            if group==exclude_family or group in groups or (isinstance(exclude_family,(set,tuple,list)) and group in exclude_family):
                continue
            groups.add(group)
            if len(hits)<limit:
                t=int(start[i])
                hits.append({"id":k,"family":group,"start":t,"stop":t+ticks,
                   "score":round(float(score[i]),3),"metrics":rounded({q:p[i] for q,p in m.items()}),
                   "review_args":["evidence",k,str(t),str(t+ticks)]})
        return {"version":VERSION,"status":"ok" if hits else "unknown",
                "reason":None if hits else "no eligible evidence",
                "sort":"reference_rms_px" if reference is not None else sort,"ascending":ascending,
                "duration_ticks":ticks,"where":where,"total_windows":total,"valid_windows":len(start),
                "matched_windows_before_exclusion":len(rank),"matched_families":len(groups),"hits":hits}
