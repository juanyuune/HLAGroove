#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HLAGroove-MCNN v5.2 model: peptide-groove input, multi-window convolutions, contact module, flank gate.

Authors: Juan Peter Timothy Yuune, Van The Le, Dinh-Quy Nguyen, Duc-Loc Nguyen, Yu-Yen Ou* (Yuan Ze University, Taiwan)
*Corresponding author: yien@saturn.yzu.edu.tw
"""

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

# Pocket residue indices inside GROOVE_34_POS (0..33), taken from the original implementation.
# How they were derived (e.g. a structural distance cutoff) is not documented here and was not re-checked.
POCKET_A_IDX  = [0, 4, 5, 6, 7, 30, 31, 32, 33]          # P1 (slot 0)
POCKET_B_IDX  = [0, 1, 2, 3, 6, 7, 8, 10, 20]            # P2 primary anchor (slot 1)
POCKET_D_IDX  = [20, 21, 28, 30]                         # P3 secondary anchor (slot 2)
POCKET_CE_IDX = [1, 10, 11, 12, 19, 21, 25, 26, 27, 28]  # Central residues (slots 3..8 in the contact module; slot 9 is not assigned to a pocket)
POCKET_F_IDX  = [12, 14, 15, 16, 17, 18, 22, 23, 24, 25] # P_{Omega-1}, P_Omega primary anchor (slots 10, 11)

# Layout of the input tensor x of shape (batch, 52, 48)
N_CHANNELS = 52      # 49 embedding channels followed by 3 region channels
N_EMBED = 49         # channels that hold residue embeddings
N_PEPTIDE = 12       # peptide slots; positions 12 and 13 are separators
N_GROOVE = 34        # groove contact residues
PEPTIDE = slice(0, N_PEPTIDE)
GROOVE = slice(14, 14 + N_GROOVE)


class SamePadConv1d(nn.Module):
    """Length-preserving 1D convolution that accepts odd and even kernel widths."""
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
    """HLAGroove-MCNN+Gate (846,845 parameters with the default settings).

    Inputs:
      x        (B, 52, 48)  12 peptide slots, 2 separators, 34 groove positions
      pf9      (B, 9)       peptide-level features (physicochemical and length-related)
      fl_pack  (B, 302)     optional: 29 x 10 flank tensor (5 residues on each side of the peptide, 290 values)
                            followed by 12 log-odds values fitted on the training folds
    Output: one logit per peptide-allele pair. Trained with unweighted binary cross-entropy.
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

        # Multi-window convolutions, then a residual convolution and squeeze-and-excitation
        self.branches = nn.ModuleList([SamePadConv1d(N_CHANNELS, filters_per_window, k) for k in kernels])
        tot_ch = filters_per_window * len(kernels)
        self.bn1 = nn.BatchNorm1d(tot_ch)
        self.proj_res = nn.Conv1d(tot_ch, 128, kernel_size=1)
        self.conv2 = SamePadConv1d(tot_ch, 128, 5)
        self.bn2 = nn.BatchNorm1d(128)
        if use_se:
            self.se1 = nn.Linear(128, 32)
            self.se2 = nn.Linear(32, 128)

        # Per-position projections of the peptide and groove parts
        self.pep_pos_proj = nn.Conv1d(128, 24, kernel_size=1)
        self.grv_pos_proj = nn.Conv1d(128, 8, kernel_size=1)

        # Contact module: peptide queries against groove keys and values
        contact_dim = 0
        if use_contact:
            self.q_pep = nn.Conv1d(N_EMBED + 128, 32, kernel_size=1)
            self.k_grv = nn.Conv1d(N_EMBED + 128, 32, kernel_size=1)
            self.v_grv = nn.Conv1d(N_EMBED + 128, 16, kernel_size=1)
            contact_dim = 5 * 32 + N_PEPTIDE * 16

        # Read-out: pooled features, per-position features, contact features and pf9
        head_in = 128 * 3 + (24 * N_PEPTIDE) + (8 * N_GROOVE) + contact_dim + 9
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

        # Flank gate: a second score from the flanking residues, added with a learned weight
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

    def _contact_features(self, x: torch.Tensor, h: torch.Tensor) -> list:
        """Peptide-groove contact features: one product per pocket, plus attended groove values."""
        pep_cat = torch.cat([x[:, :N_EMBED, PEPTIDE], h[:, :, PEPTIDE]], dim=1)
        grv_cat = torch.cat([x[:, :N_EMBED, GROOVE], h[:, :, GROOVE]], dim=1)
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
        return [c_pa, c_pb, c_pd, c_pce, c_pf, attended_v]

    def _flank_score(self, fl_pack: torch.Tensor) -> torch.Tensor:
        fl_seq = fl_pack[:, :290].view(-1, 29, 10)
        fl_lo = fl_pack[:, 290:]
        hf = self.fl_conv(fl_seq).flatten(1)
        return self.fl_head(torch.cat([hf, fl_lo], dim=-1)).squeeze(-1)

    def forward(self, x: torch.Tensor, pf9: torch.Tensor, fl_pack: torch.Tensor = None) -> torch.Tensor:
        # Training only: randomly blank whole groove positions
        if self.training and self.groove_drop_p > 0.0:
            keep = (torch.rand((x.size(0), 1, N_GROOVE), device=x.device) >= self.groove_drop_p).to(x.dtype)
            x = x.clone()
            x[:, :N_EMBED, GROOVE] = x[:, :N_EMBED, GROOVE] * keep

        h1 = self.bn1(torch.cat([F.gelu(b(x)) for b in self.branches], dim=1))
        h = self.bn2(F.gelu(self.conv2(h1)) + self.proj_res(h1))
        if self.use_se:
            w = torch.sigmoid(self.se2(F.gelu(self.se1(h.mean(dim=-1))))).unsqueeze(-1)
            h = h * w

        p_pos = F.gelu(self.pep_pos_proj(h[:, :, PEPTIDE])).flatten(1)
        g_pos = F.gelu(self.grv_pos_proj(h[:, :, GROOVE])).flatten(1)

        parts = [
            h[:, :, PEPTIDE].mean(dim=-1),
            h[:, :, PEPTIDE].amax(dim=-1),
            h[:, :, GROOVE].mean(dim=-1),
            p_pos,
            g_pos,
        ]
        if self.use_contact:
            parts.extend(self._contact_features(x, h))
        parts.append(pf9)
        s_groove = self.head(torch.cat(parts, dim=-1)).squeeze(-1)

        if self.use_flank_gate and fl_pack is not None:
            return s_groove + F.softplus(self.alpha_raw) * self._flank_score(fl_pack)
        return s_groove
