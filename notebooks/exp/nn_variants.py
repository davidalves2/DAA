"""Scaffold for the three NN follow-ups. Run the fixed base first:

  conda run -n daa python notebooks/exp/nn_modern.py   # -> exp_nn_modern.json/npz

then implement + run one variant at a time (same 5 folds, §15 gate):

  conda run -n daa python notebooks/exp/nn_variants.py ordinal
  conda run -n daa python notebooks/exp/nn_variants.py proto
  conda run -n daa python notebooks/exp/nn_variants.py distill
"""
import sys

# Reuse backbone + fold-safe helpers from the fixed base (import-safe: main()
# only runs under __main__). Import is heavy (loads 339+20 CSV) by design —
# same base, same folds, no divergence.
from nn_modern import BLOCKS, DEVICE, DROP, H, Net, robust_apply, robust_fit  # noqa: F401


def run_ordinal():
    # TODO: 15 cumulative heads (Frank & Hall) on the Net trunk; BCE loss;
    # predict first k<=15 with p<0.5; same FAIXA_MINIMA floor at report.
    raise NotImplementedError


def run_proto():
    # TODO: 16 learned prototypes on the trunk embedding; classify by
    # negative squared distance; CE + label smoothing 0.1 (ModernNCA-lite).
    raise NotImplementedError


def run_distill():
    # TODO: same Net, soft targets from sub13 OOF
    # (exp_ordinal_tabpfn_top12 proba); KL/CE mix; fixed 0.5 blend after.
    raise NotImplementedError


if __name__ == '__main__':
    {'ordinal': run_ordinal, 'proto': run_proto,
     'distill': run_distill}[sys.argv[1]]()
