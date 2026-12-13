#!/usr/bin/env python3
"""Fast check that the repository is wired correctly (no data download, about 10 s on CPU).
Builds the network and checks the parameter count (846,845), runs a forward pass on the documented input
shape (batch x 52 x 48) and checks that the 5 fold state dicts of the shipped checkpoint load.
Exit code 0 means all checks passed.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reproduce_hlagroove_mcnn_v5_2 import (  # noqa: E402
    AA_TO_IDX,
    EMBED_49,
    HLAGrooveMCNNv5,
    encode_flank_bundle_v5,
    encode_joint_tensors,
    fit_flank_logodds_table,
)

N_PARAMETERS = 846845
CHECKPOINT = os.path.join(HERE, "..", "weights", "weights_v5_2_hlagroove_mcnn_gate_uniform_5fold.pt")
HLA_A0201_GROOVE = "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFV"


def build_model():
    return HLAGrooveMCNNv5(kernels=(2, 6, 12, 24, 32), use_se=True, use_contact=True, use_flank_gate=True, groove_drop_p=0.10)


def example_inputs():
    """Four example peptides on HLA-A02:01, encoded as the model expects."""
    df = pd.DataFrame({
        "pep": ["SLYNTVATL", "KTWGQYWQV", "GILGFVFTL", "NLVPMVATV"],
        "mhc_clean": ["HLA-A02:01"] * 4,
        "left": ["AAAAA"] * 4,
        "right": ["GGGGG"] * 4,
        "label": [1, 0, 1, 0],
    })
    groove = {"HLA-A02:01": EMBED_49[np.array([AA_TO_IDX.get(c, 20) for c in HLA_A0201_GROOVE], dtype=np.int32)]}
    x, pf = encode_joint_tensors(df, groove, False)
    flank = encode_flank_bundle_v5(df, fit_flank_logodds_table(df))
    return x, pf, flank


def main():
    model = build_model().eval()
    n_parameters = sum(p.numel() for p in model.parameters())
    assert n_parameters == N_PARAMETERS, f"parameter count {n_parameters} != {N_PARAMETERS}"

    x, pf, flank = example_inputs()
    assert x.shape == (4, 52, 48) and flank.shape == (4, 302)
    with torch.no_grad():
        out = model(torch.from_numpy(x), torch.from_numpy(pf), torch.from_numpy(flank))
    assert out.shape[0] == 4 and torch.isfinite(out).all()

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    states = checkpoint["fold_states"] if isinstance(checkpoint, dict) else checkpoint
    assert len(states) == 5
    for state in states:
        build_model().load_state_dict(state)
    print("smoke test passed: 846,845 parameters, forward pass finite, 5 fold states load")


if __name__ == "__main__":
    main()
