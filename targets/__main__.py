"""Run one step of a target recipe.

  python -m targets                      list targets
  python -m targets l483                 list its steps in order
  python -m targets l483 tone            run one step
  python -m targets l483 all --from tone

Finished data are read from the target folder. New files go to --work, which defaults
to ~/scratch/<target>.
"""

import argparse
import importlib
import pkgutil
from dataclasses import dataclass
from pathlib import Path

import config


@dataclass(frozen=True)
class Paths:
    data: Path  # Observations and finished layers. Steps never write here.
    work: Path  # Everything a step writes.


def names():
    folder = Path(__file__).parent
    return [m.name for m in pkgutil.iter_modules([str(folder)]) if not m.name.startswith("_")]


def first_line(step):
    return (step.__doc__ or "").strip().split("\n")[0]


def main():
    ap = argparse.ArgumentParser(
        prog="python -m targets", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("target", nargs="?", choices=names())
    ap.add_argument("step", nargs="?")
    ap.add_argument("--data", type=Path, help="target folder, found from the target by default")
    ap.add_argument("--work", type=Path, help="output folder")
    ap.add_argument("--from", dest="start", help="first step for `all`")
    args, extra = ap.parse_known_args()
    if not args.target:
        for name in names():
            print(f"{name:10s}{importlib.import_module(f'targets.{name}').__doc__.splitlines()[0]}")
        return
    target = importlib.import_module(f"targets.{args.target}")
    steps = {step.__name__: step for step in target.STEPS}
    if not args.step:
        for name, step in steps.items():
            print(f"{name:12s}{first_line(step)}")
        return
    order = list(steps)
    if args.step == "all":
        run = order[order.index(args.start) if args.start else 0 :]
    elif args.step in steps:
        run = [args.step]
    else:
        ap.error(f"{args.target} has no step {args.step}. Choose from {', '.join(order)}")
    if extra and len(run) > 1:
        ap.error("Pass step options to one step at a time")
    paths = Paths(
        args.data or config.target_folder(target.FOLDER),
        args.work or Path.home() / "scratch" / args.target,
    )
    for name in run:
        print(f"== {args.target} {name}", flush=True)
        steps[name](paths, *extra)


if __name__ == "__main__":
    main()
