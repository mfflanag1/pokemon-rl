"""F42 fixed evaluation coordinates and read-only F41 checkpoint admission."""
import json
from pathlib import Path
import time

from pokemon_full.learner import parameter_hash
from pokemon_full_train.learning import derived_seed
from pokemon_full_train.storage import ROOT, canonical, digest, runtime
from pokemon_structured_policy.checkpoint import load
from pokemon_structured_policy.common import state_hash

HERE = ROOT / 'artifacts/reviews/f42-sampling-diagnostic'
RUN = ROOT / 'artifacts/runs/f42-sampling-diagnostic-v1'
CONTRACT = ROOT / 'contracts/sampling-diagnostic-v1/plan.json'
F41_ADMISSION = ROOT / 'artifacts/reviews/f41-teacher-revival/admission'
F41_RECEIPT = ROOT / 'artifacts/reports/f41-teacher-revival.json'
ADMISSION_SHA = 'd302552df1a0838362a2ce5460264006848cafb8f4a97d317a3d757149ccfba2'
RECEIPT_SHA = '42efa4f93626e68bed12bea796ea9e3a28b703565ac9cb685b8f35eb05d22918'
SEEDS = (7103, 8209, 9311)
CELLS = ('control_stochastic', 'assisted_stochastic', 'control_greedy', 'assisted_greedy')


def read(path):
    return json.loads(Path(path).read_text())


def exclusive(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as out:
        out.write(canonical(value) + b'\n')


def check_time(deadline):
    if time.time() >= deadline:
        raise TimeoutError('F42 execution cap reached; no new work admitted')


def specs(plan, seed, opponent, first, pairs, engineering=False):
    namespace = 'f42-engineering' if engineering else 'f42-evaluation'
    return [dict(seed=derived_seed(namespace + '-teams-v1', seed, opponent),
        episode=i, max_turns=plan['max_turns'], split='development', swap=swap,
        opponent=opponent, learner_side='p2' if swap else 'p1',
        actor_seed=derived_seed(namespace + '-actor-v1', seed, opponent))
        for i in range(first, first + pairs) for swap in (False, True)]


def verify_predecessor():
    if digest(F41_RECEIPT) != RECEIPT_SHA or digest(F41_ADMISSION / 'manifest.json') != ADMISSION_SHA:
        raise ValueError('F41 sealed receipt/admission changed')
    if F41_RECEIPT.read_bytes() != (F41_ADMISSION.parent / 'f41-teacher-revival-receipt.json').read_bytes():
        raise ValueError('F41 archived receipt differs')
    admission = read(F41_ADMISSION / 'manifest.json')
    if runtime() != admission['runtime']:
        raise ValueError('Qualified F41 CPU runtime changed')
    for rel, expected in admission['source_files'].items():
        if digest(ROOT / rel) != expected or digest(F41_ADMISSION / 'source' / rel) != expected:
            raise ValueError('Inherited admitted source/evidence changed: ' + rel)
    return admission


def load_cell(seed, cell):
    if seed not in SEEDS or cell not in CELLS:
        raise ValueError('Unknown seed/cell')
    arm, mode = cell.split('_')
    receipt = read(F41_RECEIPT)
    run = ROOT / 'artifacts/runs/f41-teacher-revival-v1'
    folder = run / str(seed) / arm / 'checkpoints/256'
    pointer = read(folder / 'latest.json')
    paths = [folder / 'latest.json', folder / pointer['file'], run / 'report.json']
    for path in paths:
        if receipt['evidence_files'].get(str(path.relative_to(ROOT))) != digest(path):
            raise ValueError('F41 checkpoint/report not bound by sealed receipt')
    parameters, optimizer, metadata = load(folder, {'input_hash': ADMISSION_SHA,
        'seed': seed, 'arm': arm, 'cohorts': 256})
    report = read(run / 'report.json')
    if (int(optimizer[2]) != 2048 or metadata['selected_rows'] != 262144
            or parameter_hash(parameters) != report['seeds'][str(seed)]['arms'][arm]['final_parameter_hash']):
        raise ValueError('F41 final checkpoint mismatch')
    return parameters, optimizer, {'checkpoint': str(folder.relative_to(ROOT)),
        'files_sha256': {str(p.relative_to(ROOT)): digest(p) for p in paths},
        'parameter_hash': parameter_hash(parameters), 'state_hash': state_hash(parameters, optimizer),
        'metadata': metadata, 'mode': mode}


def verify_inputs():
    inherited = verify_predecessor()
    admitted = read(HERE / 'admission/manifest.json')
    if admitted['plan'] != read(CONTRACT) or admitted['runtime'] != runtime():
        raise ValueError('F42 plan/runtime drift')
    for rel, h in admitted['files_sha256'].items():
        if digest(ROOT / rel) != h or digest(HERE / 'admission/source' / rel) != h:
            raise ValueError('F42 source/evidence drift: ' + rel)
    if admitted['inherited_admission_sha256'] != ADMISSION_SHA:
        raise ValueError('F42 inherited admission linkage')
    return admitted, inherited
