"""Fast check that the repository is wired correctly (no data download needed, about 10 s on CPU).

Builds the network, checks the parameter count (846,845), runs a forward pass on random input of the
documented shape (batch x 52 x 48), loads the shipped checkpoint (5 fold state dicts) and checks that
every state dict loads. Exit code 0 means all checks passed.
"""
import os, sys
import numpy as np
import torch

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from reproduce_hlagroove_mcnn_v5_2 import HLAGrooveMCNNv5  # noqa: E402


def build():
    return HLAGrooveMCNNv5(kernels=(2, 6, 12, 24, 32), use_se=True, use_contact=True, use_flank_gate=True, groove_drop_p=0.10)


def main():
    m = build().eval()
    n = sum(p.numel() for p in m.parameters())
    assert n == 846845, f"parameter count {n} != 846845"
    import pandas as pd
    from reproduce_hlagroove_mcnn_v5_2 import (EMBED_49, AA_TO_IDX, encode_joint_tensors,
                                               encode_flank_bundle_v5, fit_flank_logodds_table)
    df = pd.DataFrame({"pep": ["SLYNTVATL", "KTWGQYWQV", "GILGFVFTL", "NLVPMVATV"], "mhc_clean": ["HLA-A02:01"] * 4,
                       "left": ["AAAAA"] * 4, "right": ["GGGGG"] * 4, "label": [1, 0, 1, 0]})
    grv = {"HLA-A02:01": EMBED_49[np.array([AA_TO_IDX.get(c, 20) for c in "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFV"], dtype=np.int32)]}
    x, pf = encode_joint_tensors(df, grv, False)
    fl = encode_flank_bundle_v5(df, fit_flank_logodds_table(df))
    assert x.shape == (4, 52, 48) and fl.shape == (4, 302)
    with torch.no_grad():
        out = m(torch.from_numpy(x), torch.from_numpy(pf), torch.from_numpy(fl))
    assert out.shape[0] == 4 and torch.isfinite(out).all()
    ck = torch.load(os.path.join(here, "..", "weights", "weights_v5_2_hlagroove_mcnn_gate_uniform_5fold.pt"), map_location="cpu", weights_only=False)
    states = ck["fold_states"] if isinstance(ck, dict) else ck
    assert len(states) == 5
    for s in states:
        build().load_state_dict(s)
    print("smoke test passed: 846,845 parameters, forward pass finite, 5 fold states load")


if __name__ == "__main__":
    main()
