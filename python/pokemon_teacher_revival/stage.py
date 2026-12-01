"""Enter one explicitly admitted F41 stage without changing historical globals."""
import runpy
import sys

STAGES = tuple('pokemon_teacher_revival.' + x for x in
    ('schedules', 'demonstrations', 'campaign', 'verification', 'reporting'))

def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == '--':
        arguments.pop(0)
    if not arguments or arguments[0] not in STAGES:
        raise ValueError('Unrecognized F41 stage')
    from .common import before_deadline
    before_deadline()
    old = sys.argv
    sys.argv = arguments
    try:
        runpy.run_module(arguments[0], run_name='__main__', alter_sys=True)
    finally:
        sys.argv = old
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
