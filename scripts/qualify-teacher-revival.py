#!/usr/bin/env python3
"""One exclusive, deadline-bounded F41 preserved-boundary engineering check."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from pokemon_teacher_revival.qualification import qualify_boundary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--deadline-epoch', required=True, type=float)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    allowed = ROOT / 'artifacts/reviews/f41-teacher-revival-preparation'
    if not output.is_relative_to(allowed) or not output.name.startswith('teacher-'):
        raise ValueError('F41 engineering output must be a new teacher-* preparation directory')
    if time.time() >= args.deadline_epoch:
        raise TimeoutError('F41 readiness deadline reached before qualification')
    result = qualify_boundary(output, deadline_epoch=args.deadline_epoch)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
