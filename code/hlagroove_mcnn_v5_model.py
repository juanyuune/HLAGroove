#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HLAGroove-MCNN v5.2: model definition.

The input is a 52-channel, 48-position tensor (12 peptide slots, 2 separators and the 34 groove
contact residues). The network has multi-window convolutions with squeeze-and-excitation, a
pocket-peptide contact module, and a gate that adds a score computed from the flanking residues of
the peptide. It is trained with unweighted binary cross-entropy (BCEWithLogitsLoss).

Authors: Yu-Yen Ou*, Juan Peter Timothy Yuune, Van The Le, Dinh-Quy Nguyen, Duc-Loc Nguyen
Department of Computer Science and Engineering & Graduate Program in Biomedical Informatics,
Yuan Ze University, Chung-Li, 32003, Taiwan.
Corresponding author: yien@saturn.yzu.edu.tw
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AA_LIST = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_LIST)}

# 34 polymorphic IPD-IMGT/HLA groove contact positions (mature heavy chain numbering)
GROOVE_34_POS = [
    7, 9, 24, 45, 59, 62, 63, 66, 67, 69, 70, 73, 74, 76, 77, 80, 81, 84,
    95, 97, 99, 114, 116, 118, 143, 147, 150, 152, 156, 158, 159, 163, 167, 171
]

# Pocket residue indices inside GROOVE_34_POS (0..33), taken from the original implementation; their derivation (e.g. a structural distance cutoff) is not documented here and was not re-checked
POCKET_A_IDX  = [0, 4, 5, 6, 7, 30, 31, 32, 33]          # P1 (slot 0)
POCKET_B_IDX  = [0, 1, 2, 3, 6, 7, 8, 10, 20]            # P2 primary anchor (slot 1)
POCKET_D_IDX  = [20, 21, 28, 30]                         # P3 secondary anchor (slot 2)
POCKET_CE_IDX = [1, 10, 11, 12, 19, 21, 25, 26, 27, 28]  # Central residues (slots 3..8 in the contact module; slot 9 is not assigned to a pocket)
POCKET_F_IDX  = [12, 14, 15, 16, 17, 18, 22, 23, 24, 25] # P_{Omega-1}, P_Omega primary anchor (slots 10, 11)


class SamePadConv1d(nn.Module):
    """Exact length-preserving 1D convolution supporting both odd and even kernel widths."""
    def __init__(self, in_ch: int, out_ch: int, k: int):
        super().__init__()
        self.pad_left = (k - 1) // 2
        self.pad_right = (k - 1) - self.pad_left
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_left > 0 or self.pad_right > 0:
            x = F.pad(x, (self.pad_left, self.pad_right))
        return self.conv(x)


class HLAGrooveMCNNv5(nn.Module):
    """
    HLAGroove-MCNN+Gate Architecture (846,845 parameters):
      - Input x: (B, 52, 48) [12 canonical peptide slots + 2 boundary separators + 34 groove contact positions]
      - Input pf9: (B, 9) peptide physicochemical & continuous polymer loop-bulge length basis
      - Optional fl_pack: (B, 302) strictly peptide-free 5+5 N/C flanking sequence + fold-local log-odds
      - Trained end-to-end with standard unweighted binary cross-entropy loss (F.binary_cross_entropy_with_logits).
    """
    def __init__(
        self,
        kernels=(2, 6, 12, 24, 32),
        filters_per_window: int = 64,
        use_se: bool = True,
        use_contact: bool = True,
        use_flank_gate: bool = True,
        groove_drop_p: float = 0.10,
    ):
        super().__init__()
        self.use_se = use_se
        self.use_contact = use_contact
        self.use_flank_gate = use_flank_gate
        self.groove_drop_p = groove_drop_p

        self.branches = nn.ModuleList([SamePadConv1d(52, filters_per_window, k) for k in kernels])
        tot_ch = filters_per_window * len(kernels)
        self.bn1 = nn.BatchNorm1d(tot_ch)
        self.proj_res = nn.Conv1d(tot_ch, 128, kernel_size=1)
        self.conv2 = SamePadConv1d(tot_ch, 128, 5)
        self.bn2 = nn.BatchNorm1d(128)
        if use_se:
            self.se1 = nn.Linear(128, 32)
            self.se2 = nn.Linear(32, 128)

        self.pep_pos_proj = nn.Conv1d(128, 24, kernel_size=1)
        self.grv_pos_proj = nn.Conv1d(128, 8, kernel_size=1)

        contact_dim = 0
        if use_contact:
            self.q_pep = nn.Conv1d(49 + 128, 32, kernel_size=1)
            self.k_grv = nn.Conv1d(49 + 128, 32, kernel_size=1)
            self.v_grv = nn.Conv1d(49 + 128, 16, kernel_size=1)
            contact_dim = 5 * 32 + 12 * 16

        head_in = 128 * 3 + (24 * 12) + (8 * 34) + contact_dim + 9
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(0.20),
            nn.Linear(head_in, 224),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(224, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        if use_flank_gate:
            self.fl_conv = nn.Sequential(
                nn.Conv1d(29, 32, kernel_size=3, padding=1),
                nn.BatchNorm1d(32),
                nn.GELU(),
                nn.Conv1d(32, 16, kernel_size=3, padding=1),
                nn.GELU(),
            )
            self.fl_head = nn.Sequential(
                nn.LayerNorm(16 * 10 + 12),
                nn.Dropout(0.15),
                nn.Linear(16 * 10 + 12, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            self.alpha_raw = nn.Parameter(torch.tensor(-0.5))

    def forward(self, x: torch.Tensor, pf9: torch.Tensor, fl_pack: torch.Tensor = None) -> torch.Tensor:
        if self.training and self.groove_drop_p > 0.0:
            keep = (torch.rand((x.size(0), 1, 34), device=x.device) >= self.groove_drop_p).to(x.dtype)
            x = x.clone()
            x[:, :49, 14:48] = x[:, :49, 14:48] * keep

        h1 = self.bn1(torch.cat([F.gelu(b(x)) for b in self.branches], dim=1))
        h = self.bn2(F.gelu(self.conv2(h1)) + self.proj_res(h1))
        if self.use_se:
            w = torch.sigmoid(self.se2(F.gelu(self.se1(h.mean(dim=-1))))).unsqueeze(-1)
            h = h * w

        p_pos = F.gelu(self.pep_pos_proj(h[:, :, :12])).flatten(1)
        g_pos = F.gelu(self.grv_pos_proj(h[:, :, 14:48])).flatten(1)

        parts = [
            h[:, :, :12].mean(dim=-1),
            h[:, :, :12].amax(dim=-1),
            h[:, :, 14:48].mean(dim=-1),
            p_pos,
            g_pos,
        ]
        if self.use_contact:
            pep_cat = torch.cat([x[:, :49, :12], h[:, :, :12]], dim=1)
            grv_cat = torch.cat([x[:, :49, 14:48], h[:, :, 14:48]], dim=1)
            qp = F.normalize(self.q_pep(pep_cat), dim=1)
            kg = F.normalize(self.k_grv(grv_cat), dim=1)
            vg = self.v_grv(grv_cat)

            c_pa  = qp[:, :, 0] * kg[:, :, POCKET_A_IDX].mean(dim=-1)
            c_pb  = qp[:, :, 1] * kg[:, :, POCKET_B_IDX].mean(dim=-1)
            c_pd  = qp[:, :, 2] * kg[:, :, POCKET_D_IDX].mean(dim=-1)
            c_pce = qp[:, :, 3:9].mean(dim=-1) * kg[:, :, POCKET_CE_IDX].mean(dim=-1)
            c_pf  = qp[:, :, 10:12].mean(dim=-1) * kg[:, :, POCKET_F_IDX].mean(dim=-1)

            attn = torch.softmax(torch.einsum("bci,bcj->bij", qp, kg) * 4.0, dim=-1)
            attended_v = torch.einsum("bij,bcj->bic", attn, vg).flatten(1)
            parts.extend([c_pa, c_pb, c_pd, c_pce, c_pf, attended_v])

        parts.append(pf9)
        s_groove = self.head(torch.cat(parts, dim=-1)).squeeze(-1)

        if self.use_flank_gate and fl_pack is not None:
            fl_seq = fl_pack[:, :290].view(-1, 29, 10)
            fl_lo = fl_pack[:, 290:]
            hf = self.fl_conv(fl_seq).flatten(1)
            s_flank = self.fl_head(torch.cat([hf, fl_lo], dim=-1)).squeeze(-1)
            return s_groove + F.softplus(self.alpha_raw) * s_flank
        return s_groove
