"""Graph replay of whole optimizer steps. No padding or dropped partial batches."""

import torch


def tensor(a):
    return torch.tensor(a, dtype=torch.float32, device="cuda")


def train(mod, params, loss, arrays, epochs, batch, lr, wd, seed, extra=None):
    mod.train()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, capturable=True, fused=True)

    def step(buf):
        opt.zero_grad(set_to_none=True)
        value = loss(*buf)
        value.backward()
        opt.step()
        return value.detach()

    def batches(n, seed, epochs):
        g = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            yield from torch.randperm(n, generator=g).split(batch)

    import itertools

    if extra is not None:
        t = itertools.cycle(batches(len(extra), seed + 1000, 1))
    cache = {}
    n = len(arrays[0])
    for i, ix in enumerate(batches(n, seed, epochs)):
        idx = ix.cuda()
        inputs = [x[idx] for x in arrays]
        if extra is not None:
            inputs.append(extra[next(t).cuda()])
        key = tuple(len(x) for x in inputs)
        if i < 5:
            value = step(inputs)
            continue
        if key not in cache:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                value = step(inputs)
            cache[key] = (g, inputs, value)
        g, buf, value = cache[key]
        for a, b in zip(buf, inputs):
            a.copy_(b)
        g.replay()
    assert all(torch.isfinite(v) for _, _, v in cache.values())
    assert all(torch.isfinite(p).all() for p in mod.parameters())
    mod.eval()


import sys
import torch.nn.functional as fun
import numpy as np
import pandas as pd
from engine import DRUGS as D, SPLIT_SEED


def adapters(m, s, lab, pool, test, block):
    sys.argv = [
        m.__file__,
        "--seed",
        str(block),
        "--device",
        "cuda:0",
        "--batch-size",
        "512",
    ]
    args = m.parse_args()
    fps = m.make_drug_fingerprints()
    pairs = (
        lab.rename_axis(index="sample", columns="drug_name")
        .stack()
        .dropna()
        .rename("y")
        .reset_index()
    )
    arr = [tensor(x) for x in m.pair_arrays(pairs, s, fps, "y")]
    assert (
        all(x.isfinite().all() for x in arr) and len(arr[0]) == lab.notna().sum().sum()
    )
    for method in args.methods.split(","):
        m.set_seed(block)
        model = (
            m.DruidTransDRPUDA if method.startswith("DruID") else m.GandalfTransDRPUDA
        )(s.shape[1], args.latent_dim, args.dropout).cuda()
        train(
            model,
            model.parameters(),
            lambda *b: m.objective(model, method, args, *b),
            arr,
            args.epochs,
            args.batch_size,
            args.lr,
            args.weight_decay,
            block,
            tensor(pool.values),
        )
        with torch.no_grad():
            x = tensor(test.values)
            z = torch.stack(
                [
                    model.target_logits(
                        x, tensor(fps.loc[d].values).expand(len(x), -1)
                    )[0].sigmoid()
                    for d in D
                ],
                1,
            )
        yield method.split("_")[0], z.cpu().numpy(), model.state_dict()


def single(m, tag, s, lab, pool, test, block):
    m.set_seed(block)
    if tag == "codeae":
        enc = m.make_encoder(s.shape[1], 128, 0.1).cuda()
        train(
            enc,
            enc.parameters(),
            lambda x: enc.loss_function(*enc(x))["loss"],
            [tensor(pd.concat([s, pool]).values)],
            100,
            128,
            1e-4,
            1e-4,
            block,
        )
        enc.requires_grad_(False)
    parts = []
    states = {}
    for j, d in enumerate(D):
        y = lab[d].dropna()
        if tag == "codeae":
            clf = m.CodeAEClassifier(enc, 128, 0.1).cuda()
            params = clf.head.parameters()
        else:
            clf = m.WiserBasisClassifier(s.shape[1], 128, len(D), 0.1, 1.0).cuda()
            params = clf.parameters()
        train(
            clf,
            params,
            lambda x, y: fun.binary_cross_entropy_with_logits(clf(x), y),
            [tensor(s.loc[y.index].values), tensor(y.values)],
            200 if tag == "codeae" else 300,
            128,
            1e-4,
            1e-4,
            block + 10000 * (j + 1),
        )
        with torch.no_grad():
            parts.append(clf(tensor(test.values)).sigmoid().cpu().numpy())
        states[d] = clf.state_dict()
    yield tag, np.stack(parts, 1), states


from sklearn.preprocessing import MinMaxScaler
import torch.nn.functional as fn


def batch(a, train):
    n = len(a[0])
    index = (
        torch.randperm(n, device="cuda") if train else torch.arange(n, device="cuda")
    )
    for i in index.split(128):
        if train and len(i) == 1:
            continue
        yield tuple(x[i] for x in a)


def fit(mod, tr, va, loss, adapt=False):
    lr = torch.tensor(0.001, device="cuda")
    opt = torch.optim.Adam(
        mod.parameters(), lr=lr, weight_decay=1e-5, capturable=True, fused=True
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=6)
    best = np.inf
    cache = {}

    def step(buf, training):
        with torch.set_grad_enabled(training):
            if training:
                opt.zero_grad(set_to_none=True)
            value = loss(*buf, training)
            if training:
                value.backward()
                opt.step()
            return value.detach()

    for ep in range(30):
        for train, arrays in [(True, tr), (False, va)]:
            mod.train(train)
            values = []
            if adapt:
                groups = [
                    (p[: min(len(p), len(q))], q[: min(len(p), len(q))])
                    for (p,), (q,) in zip(
                        batch(arrays[:1], train), batch(arrays[1:], train)
                    )
                    if min(len(p), len(q)) >= 2
                ]
            else:
                groups = batch(arrays, train)
            for inputs in groups:
                key = (train, len(inputs[0]))
                if ep == 0:
                    value = step(inputs, train)
                else:
                    if key not in cache:
                        graph = torch.cuda.CUDAGraph()
                        buf = tuple(x.clone() for x in inputs)
                        with torch.cuda.graph(graph):
                            value = step(buf, train)
                        cache[key] = graph, buf, value
                    graph, buf, value = cache[key]
                    for x, y in zip(buf, inputs):
                        x.copy_(y)
                    graph.replay()
                values.append(value.clone())
            avg = torch.stack(values).mean().item()
            assert np.isfinite(avg)
            if train:
                scheduler.step(avg)
                if opt.param_groups[0]["lr"] is not lr:
                    lr.fill_(float(opt.param_groups[0]["lr"]))
                    opt.param_groups[0]["lr"] = lr
            elif avg < best:
                best = avg
                state = {k: v.detach().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict(state)
    return mod.eval()


def one(m, s, lab, tx, test, d, f, j, b):
    m.set_seed(100 * b + j)
    split = SPLIT_SEED + 100 * f + j
    y = lab[d].dropna()
    x1, x2, y1, y2 = m.split_source(
        s.loc[y.index].values.astype("float32"), y.to_numpy(dtype="int64"), 0.2, split
    )
    scaler = MinMaxScaler().fit(x1)
    a, c = tensor(scaler.transform(x1)), tensor(scaler.transform(x2))
    t, u = map(tensor, m.split_target(tx, 0.2, split))
    pars = dict(input_dim=s.shape[1], latent_dim=128, h_dims=[512, 256], drop_out=0.1)

    def pre(a, c):
        net = m.AEBase(**pars).cuda()

        def loss(x, train):
            z = x.masked_fill(torch.rand_like(x) < 0.2, 0.0) if train else x
            return fn.mse_loss(net(z), x)

        return fit(net, [a], [c], loss)

    ae = pre(a, c)
    clf = m.PretrainedPredictor(
        **pars,
        hidden_dims_predictor=[128, 64],
        output_dim=2,
        drop_out_predictor=0.1,
        pretrained_weights=None,
    ).cuda()
    m.copy_encoder_weights(clf, ae)
    fit(
        clf,
        [a, torch.as_tensor(y1, device="cuda")],
        [c, torch.as_tensor(y2, device="cuda")],
        lambda x, y, train: fn.cross_entropy(clf(x), y),
    )
    clf.requires_grad_(False)
    enc = pre(t, u)
    fit(
        enc,
        [a, t],
        [c, u],
        lambda x, y, train: 0.25 * m.mmd.mmd_loss(clf.encode(x), enc.encode(y), 1000.0),
        True,
    )
    with torch.no_grad():
        z = clf.predictor(enc.encode(test)).softmax(-1)[:, 1].cpu().numpy()
    return z, (clf.state_dict(), enc.state_dict())


def run(m, tag, s, lab, pool, test, block, f):
    if tag == "adapters":
        yield from adapters(m, s, lab, pool, test, block)
    elif tag == "scdeal":
        x = pool.sort_index().values.astype("float32")
        sc = MinMaxScaler().fit(x)
        tx = sc.transform(x)
        xe = tensor(sc.transform(test.values.astype("float32")))
        scores = []
        states = {}
        for j, d in enumerate(D):
            z, states[d] = one(m, s, lab, tx, xe, d, f, j, block)
            scores.append(z)
        yield tag, np.stack(scores, 1), states
    else:
        yield from single(m, tag, s, lab, pool, test, block)
