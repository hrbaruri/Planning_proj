"""Recompute the evidence in all three splits without overwriting the shipped runs."""
import argparse, csv, gzip, json, subprocess, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from analyze import analyze, decode
from study import HERE, write_csv
from model import DT, GRID, VMAX, BAND, TRACTOR, PED_RADIUS, episode

SETS = (('', 49300, 16), ('Replication', 60100, 32), ('FinalCheck', 83100, 32))

def occupancy(ep, rows):
    """Independently count entries at the original 201 time points per move.
    Test rectangle overlap with projections of the four crossing corners.
    Work on entry instants only, including the final command interval.
    """
    t=np.linspace(0,DT,201)
    corners=np.array([[x,y] for x in BAND[:,0] for y in BAND[:,1]])
    for r in rows.values():
        idx=np.asarray(r['states'])
        p=np.array([decode(i)[0] for i in idx])*GRID
        v=idx%2*VMAX
        direction=np.diff(p,axis=0)
        length=np.linalg.norm(direction,axis=1)
        direction/=np.where(length>0,length,1)[:,None]
        dist=v[:-1,None]*t+np.diff(v)[:,None]*t*t/(2*DT)
        xy=p[:-1,None]+direction[:,None,:]*dist[:,:,None]
        inside=((xy>=BAND[0]) & (xy<=BAND[1])).all(axis=-1)
        i,j=np.where(inside[:,1:] & ~inside[:,:-1])
        assert len(i)==r['crossing_entries']
        count=0
        if len(i):
            c,angle=ep.trace_clock(i*DT+t[j+1])
            for center,theta in zip(c[:,0],angle[:,0],strict=True):
                if ep.kind=='pedestrian':
                    count+=int(np.linalg.norm(center-np.clip(center,*BAND))<=PED_RADIUS)
                else:
                    u=np.array([np.cos(theta),np.sin(theta)])
                    v=np.array([-u[1],u[0]])
                    vertices=np.array([center+x*TRACTOR[0]*u+y*TRACTOR[1]*v for x in (-1,1) for y in (-1,1)])
                    def overlap(axis):
                        a,b=corners@axis, vertices@axis
                        return min(a.max(),b.max())>=max(a.min(),b.min())
                    count+=int(all(overlap(a) for a in ([1.,0.],[0.,1.],u,v)))
        assert count==r['occupied_entries'], (ep.seed,r,count)

def load(path):
    with gzip.open(path/'Raw.json.gz','rt') as f:
        return json.load(f)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rerun',action='store_true',help='Regenerate each split in temporary storage')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    known=set(range(41000,41004))|set(range(43000,43012))
    runs=0
    frozen=None
    for name,start,n in SETS:
        folder=HERE/'Data'/name
        payload=load(folder)
        assert payload['split']==dict(validation=41000,train=43000,test=start)
        assert payload['counts']==dict(validation=64,train=192,test=16*n)
        config={k:payload[k] for k in ('margin','confidence','coverage','validation','methods','policy','decisions')}
        if frozen is None:frozen=config
        assert frozen==config
        seeds={case['seed'] for case,_ in payload['cases']}
        assert seeds==set(range(start,start+n)) and not (seeds&known)
        known.update(seeds)
        with TemporaryDirectory() as temp:
            path=Path(temp)
            write_csv(path/'Trials.csv',payload['cases'])
            with (path/'Trials.csv').open(newline='') as a,(folder/'Trials.csv').open(newline='') as b:
                assert list(csv.reader(a))==list(csv.reader(b))
            if args.rerun:
                subprocess.run([sys.executable,str(HERE/'Code/study.py'),'--workers',str(args.workers),
                                '--test-start',str(start),'--test-seeds',str(n),'--out',str(path)],check=True,
                                stdout=subprocess.DEVNULL)
                assert load(path)==payload
        for c,r in payload['cases']:
            ep=episode(*(c[k] for k in ('layout','kind','level','seed','motion')))
            occupancy(ep,r)
        result,_=analyze(payload)
        assert result==json.loads((folder/'Summary.json').read_text())
        runs+=result['audit']['runs']
        print(name or 'Original',result['audit'],flush=True)
    print('Verified',runs,'trajectories.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O to retain validation checks.')
    main()
