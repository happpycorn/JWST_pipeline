"""Run one step of a Hubble target recipe, inside the HST environment.

  hst_env/bin/python -m telescopes.hst ic2163                     list its steps in order
  hst_env/bin/python -m telescopes.hst ic2163 sky                 run one step
  hst_env/bin/python -m telescopes.hst ic2163 all --from sky

Finished data are read from the target folder. New files go to --work, which defaults
to ~/scratch/<target>/hst. A step takes files missing there from --saved, the output
folder of an earlier run.

Lone exposures need astroscrappy, which is not in the environment:

  uv pip install --target DIR --no-deps astroscrappy==1.3.0

Pass that folder with --packages. Without it, the folder of the --saved run is used.
"""

import argparse
import importlib
import os
import sys
from pathlib import Path

# One BLAS thread keeps the fits reproducible. Set before NumPy loads. `config` raises
# the counts later, which no longer has an effect.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"

import cv2

import config
from telescopes.hst.folder import Work


def main():
    ap = argparse.ArgumentParser(
        prog="python -m telescopes.hst", description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("target")
    ap.add_argument("step", nargs="?")
    ap.add_argument("only", nargs="*", help="groups or filters, for steps that take them")
    ap.add_argument("--data", type=Path, help="target folder, found from the target by default")
    ap.add_argument("--work", type=Path, help="output folder")
    ap.add_argument("--saved", type=Path, help="output folder of an earlier run")
    ap.add_argument("--packages", type=Path, help="folder with astroscrappy")
    ap.add_argument("--from", dest="start", help="first step for `all`")
    args = ap.parse_args()
    target = importlib.import_module(f"targets._{args.target}_hst")
    steps = {step.__name__: step for step in target.STEPS}
    if not args.step:
        for name, step in steps.items():
            print(f"{name:12s}{(step.__doc__ or '').strip().splitlines()[0]}")
        return
    order = list(steps)
    if args.step == "all":
        run = order[order.index(args.start) if args.start else 0 :]
    elif args.step in steps:
        run = [args.step]
    else:
        ap.error(f"{args.target} has no step {args.step}. Choose from {', '.join(order)}")
    work = Work(
        args.data or config.target_folder(target.FOLDER),
        (args.work or Path.home() / "scratch" / args.target / "hst").resolve(),
        args.saved and args.saved.resolve(),
        target.SAVED,
    )
    packages = args.packages or work.at("packages").places[-1]
    sys.path.insert(0, str(packages.resolve()))
    cv2.setNumThreads(3)
    for name in run:
        print(f"== {args.target} {name}", flush=True)
        steps[name](work, *args.only)


if __name__ == "__main__":
    main()
