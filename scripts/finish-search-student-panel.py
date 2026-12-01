"""Finish unstarted F60 schedule cells, preserving native crashes as unresolved."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib
import json
import time

match=importlib.import_module('run-search-student')
root=match.RUN
save=match.schedule_lib.save


def interrupted(f,arm,side,folder):
    errors=[s for s in match.SIDES if 'pyo3_runtime.PanicException: Invalid PokemonMoveIndex: 4' in (folder/(s+'.stderr')).read_text()]
    assert len(errors)==1
    raw=(folder/'events.jsonl').read_bytes()
    frame=[e['frame'] for e in map(json.loads,raw.splitlines()) if 'frame' in e][-1]
    assert frame['outcome'] is None
    error=errors[0]
    row=dict(family=f['episode'],candidate=side,arm=arm,outcome=None,score=None,
             events_sha256=sha256(raw).hexdigest(),interruption=dict(side=error,turn=frame['seats'][error]['turn'],
             error='pyo3_runtime.PanicException: Invalid PokemonMoveIndex: 4',
             stderr_sha256=sha256((folder/(error+'.stderr')).read_bytes()).hexdigest()))
    save(folder/'result.json',row)
    return row


def run(job):
    f,arm,s=job
    folder=root/arm/f"{f['episode']:02d}-{s}"
    if (folder/'result.json').is_file():
        row=json.loads((folder/'result.json').read_bytes())
        assert (row['family'],row['arm'],row['candidate'])==(f['episode'],arm,s)
        return row
    if not folder.exists():
        try: return match.play(job)
        except RuntimeError:
            return interrupted(f,arm,s,folder)
    return interrupted(f,arm,s,folder)


def main():
    p=root/'plan.json'; plan=json.loads(p.read_bytes())
    for name,h in plan['hashes'].items(): assert sha256((match.ROOT/name).read_bytes()).hexdigest()==h
    jobs=[(f,arm,s) for f in plan['families'] for s in match.SIDES for arm in plan['arms']]
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows=[]
        for row in pool.map(run,jobs):
            rows.append(row)
            if len(rows)%128==0: print(len(rows),'of',len(jobs),'accounted for',flush=True)
    save(root/'report.json',dict(games=rows,seconds=time.time()-p.stat().st_mtime,
          time_basis='Elapsed wall time from plan write through completion including interruption handling.'))


if __name__=='__main__':main()
