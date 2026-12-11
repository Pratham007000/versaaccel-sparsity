"""Tile-shape policies on an accuracy-recovered 90%-sparse BERT (reviewer question:
"does anyone run 90%-pruned BERT without fine-tuning?").

Model: RedHatAI/oBERT-12-downstream-pruned-unstructured-90-mnli (formerly Neural Magic;
Kurtic et al., "The Optimal BERT Surgeon", EMNLP 2022): BERT-base pruned to 90% unstructured
during MNLI fine-tuning; model card reports 83.85% matched accuracy (dense BERT-base ~84.5%).
The weights are used as published; nothing is pruned or changed here.

Inputs: MNLI validation_matched premise/hypothesis pairs, 128 tokens. The first half of the
inputs calibrates each policy's per-layer choice, the second half is held out (same protocol
and code as tile_shape_policies.py), 2,000-sample bootstrap.

Also measures the checkpoint's accuracy on the same inputs plus extra ones, so the paper can
state the accuracy of the exact model whose zeros it counts.

Usage: .venv/bin/python experiments/tile_shape_obert.py [--n 200] [--acc 1000]
Writes results/tile_shape_obert_by_input.csv.gz, results/tile_shape_obert.csv
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tile_geometry as tg                                           # noqa: E402
from tile_shape import SHAPES, run_per_input                         # noqa: E402
from tile_shape_prior import weight_only_cycles                      # noqa: E402
from tile_shape_policies import evaluate                             # noqa: E402

MODEL = "RedHatAI/oBERT-12-downstream-pruned-unstructured-90-mnli"
NAME = "bert_obert90_mnli"


def load():
    from transformers import BertForSequenceClassification, BertTokenizerFast
    tok = BertTokenizerFast.from_pretrained(MODEL)
    clf = BertForSequenceClassification.from_pretrained(MODEL, attn_implementation="eager").eval()
    return tok, clf


def mnli(n, seed=0):
    from datasets import load_dataset
    ds = load_dataset("nyu-mll/glue", "mnli", split="validation_matched")
    idx = np.random.default_rng(seed).choice(len(ds), n, replace=False)
    return [ds[int(i)] for i in idx]


def sparsity(model):
    tot = nz = 0
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and ".encoder." in "." + n + ".":
            tot += m.weight.numel()
            nz += int((m.weight != 0).sum())
    return 1 - nz / tot


def accuracy(tok, clf, rows, bs=32):
    # oBERT's label order follows its training config; map through config.id2label
    lab = {v.lower(): int(k) for k, v in clf.config.id2label.items()}
    glue = ["entailment", "neutral", "contradiction"]
    ok = 0
    for i in range(0, len(rows), bs):
        b = rows[i:i + bs]
        x = tok([r["premise"] for r in b], [r["hypothesis"] for r in b], return_tensors="pt",
                truncation=True, padding="max_length", max_length=128)
        with torch.no_grad():
            p = clf(**x).logits.argmax(-1).tolist()
        for r, q in zip(b, p):
            ok += int(q == lab.get(glue[r["label"]], r["label"]))
    return ok / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--acc", type=int, default=1000)
    a = ap.parse_args()
    tok, clf = load()
    print(f"encoder linear-weight sparsity {sparsity(clf):.2%}", flush=True)
    print(f"labels {clf.config.id2label}", flush=True)
    rows = mnli(max(a.n, a.acc))
    acc = accuracy(tok, clf, rows[:a.acc])
    print(f"MNLI-m accuracy on {a.acc} validation pairs: {acc:.2%}", flush=True)

    enc = [tok(r["premise"], r["hypothesis"], return_tensors="pt", truncation=True,
               padding="max_length", max_length=128) for r in rows[:a.n]]
    bert = clf.bert                                      # same module names as tg.bert_models()
    t = time.time()
    d = run_per_input([(NAME, bert)], enc, lambda m, x: m(**x), "bert", chunk=8)
    print(f"traces {time.time()-t:.0f}s", flush=True)
    d.to_csv(os.path.join(tg.RESULTS, "tile_shape_obert_by_input.csv.gz"), index=False)

    d = d[d.kind == "virtual"]
    from profiler.workload_profiler import _operand_b as ob
    mods = dict(bert.named_modules())
    W = {}
    for _, r in d.drop_duplicates("layer").iterrows():
        b_nz = (ob(mods[r.layer]).float().t() != 0).numpy()
        W[r.layer] = [weight_only_cycles(b_nz, int(r.M), NR, NC) for NR, NC in SHAPES]
    out = []
    rng = np.random.default_rng(0)
    for v in ("original", "wshared"):
        res, nc, nh, _ = evaluate(d[d.variant == v], W, lambda l: False, NAME, rng)
        out.append(dict(model=NAME, variant=v, n_cal=nc, n_held=nh, mnli_m_acc=acc,
                        acc_n=a.acc, encoder_sparsity=sparsity(clf),
                        **{f"{k}{s}": res[k][j] for k in res for j, s in enumerate(("", "_lo", "_hi"))}))
    s = pd.DataFrame(out)
    s.to_csv(os.path.join(tg.RESULTS, "tile_shape_obert.csv"), index=False)
    cols = ["variant", "spots_style", "redas_style", "ours_static_rule", "ours_profiled",
            "ours_profiled_lo", "ours_profiled_hi", "oracle", "static_match"]
    print(s[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
