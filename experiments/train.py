"""Training of one (model, experiment, fold) combination on CPU, with checkpointing and resume.

* "Train primarily on normal observations": training windows whose maximum |robust z| over the experiment's
  features exceeds the TRAIN['normal_trim_quantile'] quantile of the training distribution are dropped.
  The quantile is computed on training windows only.
* Early stopping on the (untrimmed) validation loss of the same fold. Validation data is never used for
  gradient updates. The test split is not touched here at all.
* Checkpoints: results/checkpoints/<fold>/<model>_<exp>.pt (best) and ..._last.pt (resume state).

Run one combination:  python -m experiments.train --model lstm_ae --exp E4 --fold fold1
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from models import build_model  # noqa: E402
from preprocessing.feature_engineering import FoldData, experiment_view, fold_path, load_fold  # noqa: E402


def set_seed(seed: int = config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(config.TORCH_THREADS)


def ckpt_paths(model_name: str, exp: str, fold_name: str):
    d = config.CHECKPOINTS / fold_name
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{model_name}_{exp}.pt", d / f"{model_name}_{exp}_last.pt", d / f"{model_name}_{exp}_log.csv"


def normal_train_index(fd: FoldData, exp: str) -> tuple[np.ndarray, float]:
    tr = np.where(fd.split == "train")[0]
    _, tgt, msk, _ = experiment_view(fd, exp, tr)
    max_abs = np.max(np.abs(tgt) * msk, axis=(1, 2))
    cut = float(np.quantile(max_abs, config.TRAIN["normal_trim_quantile"]))
    return tr[max_abs <= cut], cut


def _loader(fd, exp, idx, shuffle, seed):
    inp, tgt, msk, _ = experiment_view(fd, exp, idx)
    ds = TensorDataset(torch.from_numpy(inp), torch.from_numpy(tgt), torch.from_numpy(msk))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=config.TRAIN["batch_size"], shuffle=shuffle, generator=g), inp.shape[-1], tgt.shape[-1]


def _epoch(model, loader, opt=None, kl_weight=1.0):
    train = opt is not None
    model.train(train)
    tot, n = {}, 0
    with torch.set_grad_enabled(train):
        for x, y, m in loader:
            out = model(x)
            ls = model.loss(out, y, m, kl_weight=kl_weight)
            if train:
                opt.zero_grad()
                ls["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.TRAIN["grad_clip"])
                opt.step()
            b = x.shape[0]
            for k, v in ls.items():
                tot[k] = tot.get(k, 0.0) + float(v.detach()) * b
            n += b
    return {k: v / n for k, v in tot.items()}


def train_one(model_name: str, exp: str, fold_name: str, fd: FoldData | None = None, force: bool = False,
              verbose: bool = True) -> dict:
    best_p, last_p, log_p = ckpt_paths(model_name, exp, fold_name)
    meta_p = best_p.with_suffix(".json")
    if best_p.exists() and meta_p.exists() and not force:
        info = json.loads(meta_p.read_text())
        if info.get("finished"):
            if verbose:
                print(f"[skip] {fold_name} {model_name} {exp}: finished checkpoint exists")
            return info
    set_seed(config.SEED)
    fd = fd or load_fold(fold_path(fold_name))
    tr_idx, cut = normal_train_index(fd, exp)
    va_idx = np.where(fd.split == "val")[0]
    tr_loader, in_dim, out_dim = _loader(fd, exp, tr_idx, True, config.SEED)
    va_loader, _, _ = _loader(fd, exp, va_idx, False, config.SEED)

    params = config.MODEL_PARAMS[model_name]
    model = build_model(model_name, in_dim, out_dim, config.WINDOW, params)
    opt = torch.optim.Adam(model.parameters(), lr=config.TRAIN["lr"], weight_decay=config.TRAIN["weight_decay"])
    start_epoch, best, bad, history = 0, float("inf"), 0, []
    if last_p.exists() and not force:                              # resume an interrupted run
        st = torch.load(last_p, weights_only=False)
        model.load_state_dict(st["model"]), opt.load_state_dict(st["opt"])
        start_epoch, best, bad, history = st["epoch"] + 1, st["best"], st["bad"], st["history"]
        torch.set_rng_state(st["rng"])
        if verbose:
            print(f"[resume] {fold_name} {model_name} {exp} from epoch {start_epoch}")

    t0 = time.time()
    warm = params.get("kl_warmup_epochs", 0)
    for ep in range(start_epoch, config.TRAIN["max_epochs"]):
        klw = min(1.0, (ep + 1) / warm) if warm else 1.0
        tr = _epoch(model, tr_loader, opt, kl_weight=klw)
        va = _epoch(model, va_loader, None, kl_weight=1.0)
        history.append({"epoch": ep, **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}})
        monitor = va["loss"]
        if monitor < best - 1e-5:
            best, bad = monitor, 0
            torch.save(model.state_dict(), best_p)
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "best": best, "bad": bad,
                    "history": history, "rng": torch.get_rng_state()}, last_p)
        if verbose:
            print(f"  {fold_name} {model_name} {exp} ep{ep:02d} train {tr['loss']:.4f} val {va['loss']:.4f}"
                  f"{' *' if bad == 0 else ''}")
        if bad >= config.TRAIN["patience"]:
            break
    pd.DataFrame(history).to_csv(log_p, index=False)
    info = {
        "model": model_name, "experiment": exp, "fold": fold_name, "finished": True,
        "best_val_loss": best, "epochs_run": len(history), "train_seconds": round(time.time() - t0, 1),
        "n_train_windows": int(len(tr_idx)), "n_train_dropped_as_extreme": int((fd.split == "train").sum() - len(tr_idx)),
        "normal_trim_cut_abs_z": cut, "n_val_windows": int(len(va_idx)), "in_dim": in_dim, "out_dim": out_dim,
        "n_params": int(sum(p.numel() for p in model.parameters())), "params": params,
        "train_cfg": config.TRAIN, "seed": config.SEED, "window": config.WINDOW,
    }
    meta_p.write_text(json.dumps(info, indent=2, default=str))
    last_p.unlink(missing_ok=True)
    return info


def load_trained(model_name: str, exp: str, fold_name: str):
    best_p, _, _ = ckpt_paths(model_name, exp, fold_name)
    info = json.loads(best_p.with_suffix(".json").read_text())
    model = build_model(model_name, info["in_dim"], info["out_dim"], config.WINDOW, config.MODEL_PARAMS[model_name])
    model.load_state_dict(torch.load(best_p, weights_only=True))
    model.eval()
    return model, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=config.MODELS)
    ap.add_argument("--exp", required=True, choices=list(config.EXPERIMENTS))
    ap.add_argument("--fold", required=True, choices=[f["name"] for f in config.FOLDS])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    print(json.dumps(train_one(a.model, a.exp, a.fold, force=a.force), indent=2, default=str))
