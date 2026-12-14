"""train_bert_ja.py — 亚文化情感模型的质量门（模型-先于-分析）

数据优先级：
  1) 金标准：paper/annotation/sample600_labeled.csv（列：sample_id,text,label_sentiment∈{pos,neu,neg}）
  2) 缺省弱标签：sample600.csv 的 lex_pol（仅用于冒烟验证流水线，结果不得进论文）

输出：out/model_metrics.json + out/confusion.json + 训练曲线；——训练/验证/测试 7:1.5:1.5，固定 seed。
"""
import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CODE = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace\code"
ANN = r"C:\Users\12275\Documents\deepseek-harness\default-workspace\subculture-workspace\paper\annotation"
OUT = os.path.join(CODE, "out")
LAB2ID = {"neg": 0, "neu": 1, "pos": 2}
MODEL_NAME = "cl-tohoku/bert-base-japanese"


class DS(Dataset):
    def __init__(self, texts, labels, tok, max_len=64):
        self.enc = tok(list(texts), truncation=True, max_length=max_len, padding="max_length")
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {k: torch.tensor(v[i]) for k, v in self.enc.items()} | {"labels": torch.tensor(self.labels[i])}


def load_data(use_gold: bool):
    gold = os.path.join(ANN, "sample600_labeled.csv")
    if use_gold and os.path.exists(gold):
        df = pd.read_csv(gold, encoding="utf-8-sig")
        df = df[df["label_sentiment"].isin(LAB2ID)].copy()
        df["y"] = df["label_sentiment"].map(LAB2ID)
        src = "gold"
    else:
        df = pd.read_csv(os.path.join(ANN, "sample600.csv"), encoding="utf-8-sig")
        df["y"] = df["lex_pol"].map(LAB2ID)
        df = df[df["y"].notna()].copy()
        src = "weak-lexicon-smoke"
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    n = len(df); n_test = int(n * 0.15); n_dev = int(n * 0.15)
    return (df.iloc[n_test + n_dev:], df.iloc[n_test:n_test + n_dev], df.iloc[:n_test], src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--gold", action="store_true")
    args = ap.parse_args()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)

    train, dev, test, src = load_data(args.gold)
    print(f"source={src} train={len(train)} dev={len(dev)} test={len(test)}")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3, local_files_only=True)
    tr = DataLoader(DS(train["text"], train["y"].astype(int), tok), batch_size=args.batch, shuffle=True)
    ev = DataLoader(DS(dev["text"], dev["y"].astype(int), tok), batch_size=32)
    te = DataLoader(DS(test["text"], test["y"].astype(int), tok), batch_size=32)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    def evaluate(loader):
        model.eval(); preds, gold = [], []
        with torch.no_grad():
            for b in loader:
                out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
                preds += out.argmax(-1).tolist(); gold += b["labels"].tolist()
        return np.array(gold), np.array(preds)

    best = -1; best_state = None; hist = []
    for ep in range(args.epochs):
        model.train(); tot = 0.0
        for i, b in enumerate(tr):
            out = model(**b)
            loss = out.loss
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        g, p = evaluate(ev)
        acc = accuracy_score(g, p); f1 = f1_score(g, p, average="macro")
        hist.append({"epoch": ep + 1, "train_loss": round(tot / max(1, len(tr)), 4),
                     "dev_acc": round(float(acc), 4), "dev_macro_f1": round(float(f1), 4)})
        print(hist[-1])
        if f1 > best:
            best = f1; best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    g, p = evaluate(te)
    report = classification_report(g, p, target_names=["neg", "neu", "pos"], output_dict=True, zero_division=0)
    cm = confusion_matrix(g, p, labels=[0, 1, 2])
    res = {"source": src, "n_train": len(train), "n_dev": len(dev), "n_test": len(test),
           "accuracy": round(float(accuracy_score(g, p)), 4),
           "macro_f1": round(float(f1_score(g, p, average="macro")), 4),
           "per_class": {k: {kk: round(float(vv), 3) for kk, vv in v.items()} for k, v in report.items() if isinstance(v, dict)},
           "confusion": cm.tolist(), "history": hist,
           "gate": "PASS(>=0.75 acc & >=0.70 macro-F1)" if accuracy_score(g, p) >= 0.75 and f1_score(g, p, average="macro") >= 0.70 else "FAIL"}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    model.save_pretrained(os.path.join(OUT, "model_weak_smoke"))
    tok.save_pretrained(os.path.join(OUT, "model_weak_smoke"))
    print(json.dumps({k: res[k] for k in ("source", "accuracy", "macro_f1", "gate", "confusion")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
