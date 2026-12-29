"""LogReg-1306 and the concatenation and late-fusion controls from Table IV."""

from __future__ import annotations
import argparse, copy, json, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as fn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import engine as core
from models import FeatMLP, ReverseLayerF
from pathway_mechanism import PathwayMechanismExpert


class IntermediateFusionGAT(nn.Module):
    def __init__(self, pmat_t: torch.Tensor, pw_dim: int = 49):
        super().__init__()
        self.register_buffer("pmat_t", pmat_t.clone())
        self.proj = nn.Sequential(
            nn.Linear(64 + pw_dim, 64), nn.SELU(), nn.Dropout(0.2)
        )
        self.gat = core.DenseGAT(128, 1, [64, 32, 16], 9, 0.2)

    def forward(
        self,
        z: torch.Tensor,
        nodes: torch.Tensor,
        adj: torch.Tensor,
        x_raw: torch.Tensor,
    ):
        pw = core.pw_scores_row_std(x_raw, self.pmat_t)
        return self.gat(self.proj(torch.cat([z, pw], dim=1)), nodes, adj)


class FusionWrapper(nn.Module):
    def __init__(
        self,
        encoder: FeatMLP,
        mode: str,
        pmat_t: torch.Tensor,
        bank_data: dict | None = None,
        beta: float = 0.05,
    ):
        super().__init__()
        self.encoder = encoder
        self.mode = mode
        if mode == "intermediate":
            self.head = IntermediateFusionGAT(pmat_t, pw_dim=pmat_t.shape[1])
            self.pathway_expert = None
        elif mode == "late":
            self.head = core.DenseGAT(128, 1, [64, 32, 16], 9, 0.2)
            self.pathway_expert = PathwayMechanismExpert(
                bank_data, len(core.DRUGS), beta
            )
        else:
            raise ValueError(mode)
        self.domain_classifier = nn.Sequential(
            nn.Linear(64, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def predict_logits(self, x: torch.Tensor, nodes: torch.Tensor, adj: torch.Tensor):
        z = self.encoder(x)
        if self.mode == "intermediate":
            return self.head(z, nodes, adj, x), z
        return self.head(
            z, nodes, adj
        ) + self.pathway_expert.beta * self.pathway_expert(x), z

    def forward_adv(
        self, x: torch.Tensor, alpha: float, nodes: torch.Tensor, adj: torch.Tensor
    ):
        logits, z = self.predict_logits(x, nodes, adj)
        dom = self.domain_classifier(ReverseLayerF.apply(z, alpha))
        return dom, logits, z


def build_top10_bank_strict(
    raw_tr: pd.DataFrame, lab: pd.DataFrame, pmat_np: np.ndarray
) -> dict:
    scores = raw_tr.values.astype(np.float32) @ pmat_np.astype(np.float32)
    diffs = []
    for d in core.DRUGS:
        pos = (lab[d] == 1).values
        neg = (lab[d] == 0).values
        diffs.append(scores[pos].mean(axis=0) - scores[neg].mean(axis=0))
    diff = np.stack(diffs, axis=0)
    idx = np.argsort(-np.abs(diff), axis=1)[:, :10]
    sigs = np.take_along_axis(diff, idx, axis=1)
    return dict(
        gene_mean=torch.zeros(raw_tr.shape[1], dtype=torch.float32),
        gene_std=torch.ones(raw_tr.shape[1], dtype=torch.float32),
        pathway_mat=torch.tensor(pmat_np, dtype=torch.float32),
        topk_indices=torch.tensor(idx, dtype=torch.long),
        topk_signatures=torch.tensor(sigs, dtype=torch.float32),
    )


def run_logreg(ctx: dict, out_dir: Path) -> None:
    warnings.filterwarnings("ignore")
    xe = core.load_eval_expression_only(
        ctx["data_dir"],
        ctx["eval_ids"],
        torch.device("cpu"),
        ctx["mu_ad"],
        ctx["sd_ad"],
    ).numpy()
    c_grid = [0.001, 0.01, 0.1, 1.0]
    fold_preds = {
        c: np.zeros((5, len(ctx["eval_ids"]), 9), dtype=np.float64) for c in c_grid
    }
    val_aucs = {c: np.zeros((5, 9), dtype=np.float64) for c in c_grid}
    for f in range(5):
        tr, va = ctx["folds"][f]
        lab, val = ctx["y"].iloc[tr], ctx["y"].iloc[va]
        tr_raw, va_raw = (
            ctx["lines_raw"].loc[lab.index],
            ctx["lines_raw"].loc[val.index],
        )
        _, _, [tr_sc, va_sc] = core.fit_apply_zscore(
            tr_raw, [tr_raw, va_raw], ctx["gene_cols"]
        )
        xtr_all = tr_sc.drop(columns="Tissue").values.astype(np.float64)
        xva_all = va_sc.drop(columns="Tissue").values.astype(np.float64)
        for j, d in enumerate(core.DRUGS):
            m_tr, m_va = lab[d].notna().values, val[d].notna().values
            for c_val in c_grid:
                clf = LogisticRegression(
                    C=c_val, solver="liblinear", max_iter=2000, random_state=2024
                )
                clf.fit(xtr_all[m_tr], lab[d].values[m_tr].astype(int))
                val_aucs[c_val][f, j] = roc_auc_score(
                    val[d].values[m_va].astype(int),
                    clf.decision_function(xva_all[m_va]),
                )
                fold_preds[c_val][f, :, j] = clf.decision_function(xe)
    sel_preds = np.zeros((5, len(ctx["eval_ids"]), 9), dtype=np.float64)
    sel_c = {}
    for j, d in enumerate(core.DRUGS):
        best_c = max(c_grid, key=lambda c: float(val_aucs[c][:, j].mean()))
        sel_c[d] = best_c
        sel_preds[:, :, j] = fold_preds[best_c][:, :, j]
    np.savez_compressed(
        out_dir / "logreg_1306_strict.npz",
        preds=sel_preds,
        patients=ctx["eval_ids"],
        drugs=np.array(core.DRUGS),
    )
    (out_dir / "logreg_1306_selected_C.json").write_text(json.dumps(sel_c, indent=2))


def train_fusion_arm(
    ctx: dict,
    enc0: FeatMLP,
    seed: int,
    fold: int,
    mode: str,
    beta: float,
    ep2: int,
    ep3: int,
):
    dev = ctx["device"]
    b = seed * 10 + fold
    tr, va = ctx["folds"][fold]
    lab, val = ctx["y"].iloc[tr], ctx["y"].iloc[va]
    tr_raw, va_raw = ctx["lines_raw"].loc[lab.index], ctx["lines_raw"].loc[val.index]
    _, _, [tr_sc, va_sc] = core.fit_apply_zscore(
        tr_raw, [tr_raw, va_raw], ctx["gene_cols"]
    )
    raw_tr = tr_sc.drop(columns="Tissue")
    xval = torch.tensor(
        va_sc.drop(columns="Tissue").values.astype(np.float32), device=dev
    )
    nodes, adj = core.drug_graph_rdk64(lab, ctx["smiles_csv"])
    nodes, adj = nodes.to(dev), adj.to(dev)
    source_batches = list(
        zip(
            *[
                z.split(64)
                for z in [
                    torch.tensor(raw_tr.values.astype(np.float32), device=dev),
                    torch.tensor(lab.fillna(0).values.astype(np.float32), device=dev),
                    torch.tensor(lab.notna().values, dtype=torch.bool, device=dev),
                ]
            ]
        )
    )
    sign = torch.tensor(val.values.astype(np.float32), device=dev)
    pairs = ((sign[:, None, :] == 1) & (sign[None, :, :] == 0)).double()
    pairs /= pairs.sum((0, 1)).clamp_min(1.0)
    with torch.no_grad():
        ps, available = core.prototypes(enc0, *ctx["ds"][0], len(ctx["km"]))
        pt, _ = core.prototypes(enc0, *ctx["ds"][2], len(ctx["km"]))
    eye = torch.eye(len(ctx["km"]), device=dev)
    positive = fn.normalize(eye * available.to(dev), p=1, dim=1) @ ps
    bank_data = (
        build_top10_bank_strict(raw_tr, lab, ctx["pmat_t"].cpu().numpy())
        if mode == "late"
        else None
    )

    core.seed_everything(100000 + b)
    net = FusionWrapper(copy.deepcopy(enc0), mode, ctx["pmat_t"], bank_data, beta).to(
        dev
    )
    s2_params = (
        list(net.encoder.parameters())
        + list(net.head.parameters())
        + (list(net.pathway_expert.parameters()) if net.pathway_expert else [])
    )
    opt2 = torch.optim.AdamW(s2_params, lr=1e-4)
    best2, best_h = -1.0, copy.deepcopy(net.head.state_dict())
    best_pe = (
        copy.deepcopy(net.pathway_expert.state_dict()) if net.pathway_expert else None
    )
    for _ in range(ep2):
        net.train()
        for xb, lb, mb in source_batches:
            opt2.zero_grad(set_to_none=True)
            pred, _ = net.predict_logits(xb, nodes, adj)
            loss = (
                fn.binary_cross_entropy_with_logits(pred, lb.double(), reduction="none")
                * mb
            ).sum() / mb.sum()
            if net.pathway_expert is not None:
                loss = loss + 1e-3 * net.pathway_expert.l1_penalty()
            loss.backward()
            opt2.step()
        net.eval()
        with torch.no_grad():
            pv, _ = net.predict_logits(xval, nodes, adj)
            validation_score = float(
                (((pv[:, None, :] - pv[None, :, :]).sign() + 1) * 0.5 * pairs).sum() / 9
            )
        if validation_score > best2:
            best2 = validation_score
            best_h = copy.deepcopy(net.head.state_dict())
            if net.pathway_expert:
                best_pe = copy.deepcopy(net.pathway_expert.state_dict())
    net.head.load_state_dict(best_h, strict=True)
    if net.pathway_expert and best_pe:
        net.pathway_expert.load_state_dict(best_pe, strict=True)

    core.seed_everything(200000 + b)
    ema_net = copy.deepcopy(net)
    opt3 = torch.optim.AdamW(net.parameters(), lr=1e-4)
    n_src = len(source_batches)
    for ep in range(ep3):
        net.train()
        for i, (xt, ct) in enumerate(ctx["target_batches"]):
            opt3.zero_grad(set_to_none=True)
            xb, lb, mb = source_batches[i % n_src]
            alpha = float(np.tanh(5.0 * (ep * n_src + i) / (max(ep3, 1) * n_src)))
            dom_s, p, _ = net.forward_adv(xb, alpha, nodes, adj)
            dom_t, _, zt = net.forward_adv(xt, alpha, nodes, adj)
            adv = (fn.softplus(dom_s).sum() + fn.softplus(-dom_t).sum()) / (
                len(xb) + len(xt)
            )
            bce = (
                fn.binary_cross_entropy_with_logits(p, lb.double(), reduction="none")
                * mb
            ).sum() / mb.sum()

            def local(v):
                keep = v != 0
                return (
                    -torch.log(torch.sigmoid(v) + 1e-8) * keep
                ).sum() / keep.sum().clamp_min(1)

            loss = (
                0.6 * bce
                + 0.2 * adv
                + 0.15
                * (local((zt * positive[ct]).sum(1)) + local(-(zt * pt[ct]).sum(1)))
            )
            if net.pathway_expert is not None:
                loss = loss + 0.6 * 1e-3 * net.pathway_expert.l1_penalty()
            loss.backward()
            opt3.step()
            with torch.no_grad():
                for ep_p, p_p in zip(ema_net.parameters(), net.parameters()):
                    ep_p.mul_(0.99).add_(p_p, alpha=0.01)
                for ep_b, p_b in zip(ema_net.buffers(), net.buffers()):
                    ep_b.copy_(p_b)
    return dict(ema_net=ema_net.eval(), nodes=nodes, adj=adj, best2=best2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REPO / "outputs/fusion")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ctx = core.load_blind_data(device=dev, strict_inductive=True)
    run_logreg(ctx, args.out_dir)

    seeds = [4101] if args.smoke else core.SEEDS
    folds = [0] if args.smoke else list(range(5))
    ep1, ep2, ep3 = (2, 3, 2) if args.smoke else (100, 400, 300)
    arms = [
        ("Intermediate_Fusion", "intermediate", 0.0),
        ("Late_Fusion_Beta_005", "late", 0.05),
        ("Late_Fusion_Beta_200", "late", 2.0),
    ]
    trained = {}
    for s in seeds:
        enc0 = core.get_or_train_stage1_encoder(
            ctx, s, args.out_dir / "pretrain", epochs=ep1
        )
        for f in folds:
            trained[(s, f)] = {
                arm: train_fusion_arm(ctx, enc0, s, f, mode, beta, ep2, ep3)
                for arm, mode, beta in arms
            }
    xe = core.load_eval_expression_only(
        ctx["data_dir"], ctx["eval_ids"], dev, ctx["mu_ad"], ctx["sd_ad"]
    )
    for (s, f), adict in trained.items():
        bd = args.out_dir / f"s{s}_f{f}"
        bd.mkdir(parents=True, exist_ok=True)
        preds = {}
        with torch.no_grad():
            for arm, res in adict.items():
                pr, _ = res["ema_net"].predict_logits(xe, res["nodes"], res["adj"])
                preds[arm] = pr.cpu().numpy().astype(np.float32)
        np.savez_compressed(bd / "pred.npz", **preds)
    print(f"FUSION_PASS smoke={args.smoke} out={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
