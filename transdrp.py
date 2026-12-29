"""Strict hard-prototype TransDRP comparison."""

from __future__ import annotations
import argparse
import copy
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as fn
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import engine as core
from models import FeatMLP, AdversarialNetwork


def run_stage_loop(
    net, epochs: int, step_fn, checkpoint, dev: torch.device, flip: bool = False
):
    use_cuda = dev.type == "cuda"
    opt = torch.optim.AdamW(
        net.parameters(), lr=1e-4, fused=use_cuda, capturable=use_cuda
    )
    best = -float("inf")
    best_ep = 1
    state = copy.deepcopy(checkpoint.state_dict())
    offset = torch.zeros((), device=dev)

    def execute():
        net.train()
        opt.zero_grad(set_to_none=False)
        return step_fn(opt, offset)

    g_cg = None
    for ep in range(epochs):
        offset.fill_(ep)
        if not use_cuda or ep == 0:
            score = execute()
        else:
            if ep == 1:
                g_cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_cg):
                    score = execute()
            g_cg.replay()
        val = float(score.item()) * (-1.0 if flip else 1.0)
        assert np.isfinite(val), f"Non-finite objective at epoch {ep + 1}"
        if val > best:
            best = val
            state = copy.deepcopy(checkpoint.state_dict())
            best_ep = ep + 1
    if g_cg is not None:
        del g_cg
    checkpoint.load_state_dict(state, strict=True)
    net.eval()
    return best_ep, best


def train_transdrp_block(
    ctx_base: dict,
    enc0: FeatMLP,
    seed: int,
    fold: int,
    b_idx: int,
    s2_epochs: int = 600,
    s3_epochs: int = 300,
) -> dict:
    dev = ctx_base["device"]
    tr, va = ctx_base["folds"][fold]
    lab, val = ctx_base["y"].iloc[tr], ctx_base["y"].iloc[va]
    # Strict inductive fold-train ddof=0 standardization
    lines_tr_raw = ctx_base["lines_raw"].loc[lab.index]
    lines_va_raw = ctx_base["lines_raw"].loc[val.index]
    _, _, [lines_tr_sc, lines_va_sc] = core.fit_apply_zscore(
        lines_tr_raw, [lines_tr_raw, lines_va_raw], ctx_base["gene_cols"]
    )
    raw_tr = lines_tr_sc.drop(columns="Tissue")
    xval = torch.tensor(
        lines_va_sc.drop(columns="Tissue").values.astype(np.float32), device=dev
    )

    nodes, adj = core.drug_graph_rdk64(lab, ctx_base["smiles_csv"])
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
    assert (pairs.sum((0, 1)) > 0).all()
    pairs /= pairs.sum((0, 1))

    with torch.no_grad():
        ps, available = core.prototypes(enc0, *ctx_base["ds"][0], len(ctx_base["km"]))
        pt, _ = core.prototypes(enc0, *ctx_base["ds"][2], len(ctx_base["km"]))
    available = available.to(dev)
    eye = torch.eye(len(ctx_base["km"]), device=dev)
    positive = fn.normalize(eye * available, p=1, dim=1) @ ps

    # Stage 2: ConnectNetwork trained with binary cross-entropy
    core.seed_everything(100000 + b_idx)
    head = core.DenseGAT(128, 1, [64, 32, 16], 9, 0.2)
    model = core.ConnectNetwork(copy.deepcopy(enc0), head).to(dev)

    def bce_loss(p, l, m):
        return (
            fn.binary_cross_entropy_with_logits(p, l.float(), reduction="none") * m
        ).sum() / m.sum()

    def s2_step(opt, offset):
        for x, l, m in source_batches:
            v = bce_loss(model(x, nodes, adj), l, m)
            v.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(xval, nodes, adj)
            return (
                ((pred[:, None, :] - pred[None, :, :]).sign() + 1.0) * 0.5 * pairs
            ).sum() / 9.0

    e1, validation_score = run_stage_loop(model, s2_epochs, s2_step, head, dev, flip=False)

    # Stage 3: hard-prototype AdversarialNetwork
    core.seed_everything(200000 + b_idx)
    net = AdversarialNetwork(model.encoder, head, fix_source=False).to(dev)
    target_batches = ctx_base["target_batches"]
    n_src = len(source_batches)

    def s3_step(opt, offset):
        vals = []
        for i, (x_t, c) in enumerate(target_batches):
            x, l, m = source_batches[i % n_src]
            alpha = torch.tanh(
                5.0 * (offset * n_src + i) / (float(max(s3_epochs, 1)) * n_src)
            )
            dom_s, p, _ = net(x, alpha, nodes, adj)
            dom_t, _, z = net(x_t, alpha, nodes, adj)
            adv = (fn.softplus(dom_s).sum() + fn.softplus(-dom_t).sum()) / (
                len(x) + len(x_t)
            )

            def local(v):
                keep = v != 0
                return (
                    -torch.log(torch.sigmoid(v) + 1e-8) * keep
                ).sum() / keep.sum().clamp_min(1)

            pos = local((z * positive[c]).sum(1))
            neg = local(-(z * pt[c]).sum(1))
            value = 0.6 * bce_loss(p, l, m) + 0.2 * adv + 0.15 * (pos + neg)
            value.backward()
            opt.step()
            vals.append(value.detach())
        return torch.stack(vals).sum()

    e2, adaptation_loss = run_stage_loop(net, s3_epochs, s3_step, net, dev, flip=True)
    net.eval()
    with torch.no_grad():
        val_pred = net(xval, 0, nodes, adj)[1].cpu().numpy()
    gdsc_val_auc = float(
        np.mean(
            [
                roc_auc_score(val.loc[val[d].notna(), d], val_pred[val[d].notna(), j])
                for j, d in enumerate(core.DRUGS)
            ]
        )
    )
    return dict(
        state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()},
        nodes=nodes.detach().cpu(),
        adj=adj.detach().cpu(),
        val_pred=val_pred,
        meta=dict(
            s2_epoch=e1,
            s2_val=validation_score,
            s3_epoch=e2,
            s3_loss=-adaptation_loss,
            gdsc_val_auc=gdsc_val_auc,
            epochs=[100, s2_epochs, s3_epochs],
            strict_inductive_ddof0=True,
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("start", nargs="?", type=int, default=0)
    ap.add_argument("end", nargs="?", type=int, default=25)
    ap.add_argument("--data-dir", type=str, default=None)
    ap.add_argument("--gmt", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=str(REPO / "outputs/transdrp"))
    ap.add_argument("--pretrain-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    ctx_base = core.load_blind_data(
        args.data_dir, args.gmt, device=dev, strict_inductive=True
    )

    s1_ep = 2 if args.smoke else 100
    s2_ep = 2 if args.smoke else 600
    s3_ep = 2 if args.smoke else 300
    all_blocks = [
        (si * 5 + f, s, f) for si, s in enumerate(core.SEEDS) for f in range(core.FOLDS)
    ]
    blocks = all_blocks[:1] if args.smoke else all_blocks[args.start : args.end]

    enc_cache = {}
    for seed in sorted({s for _, s, _ in blocks}):
        enc_cache[seed] = core.get_or_train_stage1_encoder(
            ctx_base, seed, out_dir, epochs=s1_ep
        )
    if args.pretrain_only:
        print(
            f"TRANSDRP_PRETRAIN_PASS seeds={sorted(enc_cache)} out={out_dir}",
            flush=True,
        )
        return

    # Phase A: train all assigned blocks with ZERO evaluation patient access
    for b_idx, seed, fold in blocks:
        blk_dir = out_dir / f"s{seed}_f{fold}"
        blk_dir.mkdir(parents=True, exist_ok=True)
        ckpt_p = blk_dir / "TransDRP.pt"
        if ckpt_p.exists() and (blk_dir / "meta.json").exists():
            continue
        tic = time.monotonic()
        res = train_transdrp_block(
            ctx_base,
            enc_cache[seed],
            seed,
            fold,
            b_idx,
            s2_epochs=s2_ep,
            s3_epochs=s3_ep,
        )
        res["meta"]["elapsed_s"] = round(time.monotonic() - tic, 2)
        res["meta"]["gpu"] = (
            torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
        )
        torch.save(
            dict(
                net=res["state_dict"],
                nodes=res["nodes"],
                adj=res["adj"],
                seed=seed,
                fold=fold,
                strict_inductive_ddof0=True,
            ),
            ckpt_p,
        )
        np.savez_compressed(
            blk_dir / "val_pred.npz", TransDRP=res["val_pred"]
        )
        (blk_dir / "meta.json").write_text(json.dumps(res["meta"], indent=2))
        print(
            f"[TransDRP] s{seed}_f{fold} gdsc_val={res['meta']['gdsc_val_auc']:.4f} "
            f"e1={res['meta']['s2_epoch']} e2={res['meta']['s3_epoch']} t={res['meta']['elapsed_s']}s",
            flush=True,
        )

    # Phase B: ONLY AFTER training freezes, transform eval patients with frozen (mu_ad, sd_ad)
    xe = core.load_eval_expression_only(
        ctx_base["data_dir"],
        ctx_base["eval_ids"],
        dev,
        mu_ad=ctx_base["mu_ad"],
        sd_ad=ctx_base["sd_ad"],
    )
    in_dim = len(ctx_base["gene_cols"])
    for _, seed, fold in blocks:
        blk_dir = out_dir / f"s{seed}_f{fold}"
        ck = torch.load(
            blk_dir / "TransDRP.pt", map_location=dev, weights_only=True
        )
        net = AdversarialNetwork(
            FeatMLP(in_dim, 64, [512, 256, 64], 0.2),
            core.DenseGAT(128, 1, [64, 32, 16], 9, 0.2),
            fix_source=False,
        ).to(dev)
        net.load_state_dict(ck["net"], strict=True)
        net.eval()
        with torch.no_grad():
            pred = net(xe, 0, ck["nodes"].to(dev), ck["adj"].to(dev))[1].cpu().numpy()
        assert np.isfinite(pred).all()
        np.savez_compressed(
            blk_dir / "pred.npz",
            patients=ctx_base["eval_ids"],
            drugs=np.array(core.DRUGS),
            TransDRP=pred,
        )
        lock = {
            p.name: core.sha256_file(p)
            for p in sorted(blk_dir.iterdir())
            if p.is_file() and p.name != "lock.json"
        }
        (blk_dir / "lock.json").write_text(json.dumps(lock, indent=2))
    print(f"TRANSDRP_STRICT_PASS blocks={len(blocks)} out={out_dir}", flush=True)


if __name__ == "__main__":
    main()
