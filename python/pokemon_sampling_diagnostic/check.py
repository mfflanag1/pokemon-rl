"""Read-only F42 output, source, checkpoint, count and statistical verification."""
import argparse
import hashlib
from pathlib import Path

from pokemon_full_train.storage import ROOT, canonical, digest
from pokemon_structured_policy.common import state_hash
from .common import HERE, RUN, SEEDS, CELLS, read, exclusive, verify_inputs, load_cell
from .campaign import load_panels, schedule_map, check_games
from .statistics import analyze


def check():
    admitted, inherited = verify_inputs()
    receipt_path = ROOT / 'artifacts/reports/f42-sampling-diagnostic.json'
    receipt = read(receipt_path)
    claimed = receipt.pop('content_hash')
    if hashlib.sha256(canonical(receipt)).hexdigest() != claimed:
        raise ValueError('F42 receipt content hash')
    if receipt_path.read_bytes() != (HERE / 'f42-sampling-diagnostic-receipt.json').read_bytes():
        raise ValueError('F42 archived receipt bytes')
    completion, driver, workflow = [read(HERE / p) for p in
        ('completion.json', 'driver-exit.json', 'workflow-exit.json')]
    if (driver['exit_code'] != 0 or workflow['exit_code'] != 0 or driver['cleanup']['status'] != 'passed'
            or driver['cleanup'].get('live_descendants_at_cleanup')
            or completion['receipt_sha256'] != digest(receipt_path)
            or completion['input_hash'] != digest(HERE / 'admission/manifest.json')):
        raise ValueError('F42 exit/cleanup/completion linkage')
    for rel, h in receipt['evidence_files'].items():
        if digest(ROOT / rel) != h:
            raise ValueError('F42 evidence changed: ' + rel)
    current = {str(p.relative_to(ROOT)) for base in (RUN, HERE / 'sampled-verification')
               for p in base.rglob('*') if p.is_file()}
    expected = {p for p in receipt['evidence_files'] if p.startswith(str(RUN.relative_to(ROOT)) + '/')
                or p.startswith(str((HERE/'sampled-verification').relative_to(ROOT)) + '/')}
    if current != expected:
        raise ValueError('F42 output inventory changed')
    report = read(RUN / 'report.json')
    panels, schedules = load_panels(admitted['plan']), schedule_map()
    for seed in SEEDS:
        for cell in CELLS:
            p, o, identity = load_cell(seed, cell)
            if identity != read(RUN / str(seed) / cell / 'checkpoint-identity.json'):
                raise ValueError('F42 checkpoint identity changed')
            for opponent, games in panels[str(seed)][cell].items():
                from .common import specs
                check_games([([], g) for g in games], specs(admitted['plan'], seed, opponent, 0, len(games)//2),
                    schedules, seed, set(inherited['plan']['quarantined_team_keys']))
                replay = read(HERE / 'sampled-verification' / str(seed) / cell / (opponent + '.json'))
                if canonical(replay['games']) != canonical(games[:2]) or replay['status'] != 'passed':
                    raise ValueError('F42 sampled replay linkage')
    recomputed = analyze(panels, admitted['plan']['statistics'])
    if recomputed != report['analysis'] or report['status'] != 'passed':
        raise ValueError('F42 statistics differ from saved games')
    if recomputed['counts']['evaluation_games'] != 9216 or recomputed['counts']['total_contrasts'] != 60:
        raise ValueError('F42 full count inventory')
    return {'status': 'passed', 'receipt_sha256': digest(receipt_path), 'content_hash': claimed,
        'inherited_live_frozen_files_checked': len(inherited['source_files']),
        'new_live_frozen_files_checked': len(admitted['files_sha256']),
        'evidence_files_checked': len(receipt['evidence_files']),
        'complete_inventory': True, 'checkpoint_states': 6, 'contrasts_recomputed': 60,
        'evaluation_games': 9216, 'sampled_replay_games': 96, 'clean_exit': True,
        'no_new_games_or_updates': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(HERE.resolve()) or args.output.exists():
        raise ValueError('Postcheck output must be exclusive and outside sealed review')
    result = check()
    exclusive(args.output, result)
    print(result, flush=True)
