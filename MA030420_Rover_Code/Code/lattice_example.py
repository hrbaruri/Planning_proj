"""Reproduce the reachable cells in the presentation for the state at t = 17 s."""
import gzip
import json
from planner import Lattice, INF
from model import HORIZON
from study import HERE

def example():
    with gzip.open(HERE/'Data/Raw.json.gz','rt') as stream:
        benchmark=json.load(stream)
    trial=next(rows['envelope_2d'] for case,rows in benchmark['cases']
               if (case['layout'],case['kind'],case['level'],case['seed'],case['motion'])
               ==('blocked_center','pedestrian','standard',49300,'continues'))
    graph=Lattice('blocked_center')
    start=trial['states'][17]
    frontier={start}
    positions={}
    for step in range(HORIZON+1):
        for state in sorted(frontier):
            positions.setdefault(tuple(graph.xy[state]),step)
        if step<HORIZON:
            frontier={int(n) for node in frontier for n in graph.destinations[node]
                      if n>=0 and graph.distance[n]<INF}
    return {'origin':graph.xy[start].tolist(),
            'route':graph.xy[trial['states'][17:18+HORIZON]].tolist(),
            'cells':[[x,y,step] for (x,y),step in positions.items()]}

if __name__=='__main__':
    data=example()
    (HERE/'Data/Lattice_Example.json').write_text(json.dumps(data,indent=2)+'\n')
    print(len(data['cells']),'distinct positions including the current position.')
