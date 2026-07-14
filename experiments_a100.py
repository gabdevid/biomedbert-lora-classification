"""
=============================================================================
MASTER EXPERIMENT SCRIPT — BioMedBERT + LoRA Classification
=============================================================================
Covers:
  R2.1  — PEFT baselines: IA³, (LoRA-FA as adaptive proxy), standard LoRA
  R2.2  — Full fine-tuning 5-fold CV (fix stat test)
  R2.4  — Extended sensitivity: target modules + sequence length + seed variance
  R2.7  — GPU profiling: peak memory, wall-clock, throughput, inference latency

Hardware target : H100 (80GB recommended)
Estimated time  : ~6–10 hours total on H100
Environment     : Python 3.10+, transformers>=4.38, peft>=0.9, torch>=2.0

Run order (recommended):
  Cell 0 : pip install
  Cell 1 : imports + shared config
  Cell 2 : R2.2  full fine-tuning 5-fold CV        (~45 min)
  Cell 3 : R2.1  LoRA 5-fold CV (re-confirm)       (~45 min)
  Cell 4 : R2.1  IA³  5-fold CV                    (~45 min)
  Cell 5 : R2.1  LoRA-FA (frozen-A) 5-fold CV      (~45 min)
  Cell 6 : R2.4  target-module ablation             (~2 h)
  Cell 7 : R2.4  sequence-length sensitivity        (~1 h)
  Cell 8 : R2.4  seed-variance study                (~1 h)
  Cell 9 : R2.7  GPU profiling (memory+latency)     (~30 min)
  Cell 10: generate all tables + Pareto curve data
=============================================================================
"""

# ═══════════════════════════════════════════════════════════════════════════
# CELL 0 — Install (run once)
# ═══════════════════════════════════════════════════════════════════════════
# !pip install transformers==4.38.2 peft==0.9.0 accelerate==0.27.2 \
#              datasets scikit-learn matplotlib seaborn -q

# ═══════════════════════════════════════════════════════════════════════════
# CELL 1 — Imports + shared config
# ═══════════════════════════════════════════════════════════════════════════

import os, json, time, math, warnings, gc
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, Dataset
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from peft import get_peft_model, LoraConfig, IA3Config, TaskType
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from scipy import stats

warnings.filterwarnings("ignore")

# ── Shared constants ───────────────────────────────────────────────────────
MODEL_NAME   = "microsoft/BiomedNLP-BioMedBERT-base-uncased-abstract-fulltext"
DATASET_NAME = "TimSchopf/medical_abstracts"
TEXT_COL     = "medical_abstract"
LABEL_COL    = "condition_label"
NUM_LABELS   = 5
MAX_LEN      = 128        # default; varied in Cell 7
TRAIN_EPOCHS = 3
TRAIN_BS     = 16
EVAL_BS      = 64
LR           = 2e-4
WARMUP_RATIO = 0.1
N_FOLDS      = 5
BASE_SEED    = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU    : {torch.cuda.get_device_name(0)}")
    print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

RESULTS_DIR = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)

def save(name, obj):
    path = f"{RESULTS_DIR}/{name}.json"
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"  Saved → {path}")

def load_result(name):
    path = f"{RESULTS_DIR}/{name}.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# ═══════════════════════════════════════════════════════════════════════════
# SHARED: Dataset loader
# ═══════════════════════════════════════════════════════════════════════════
_tokenizer_cache = {}

def get_tokenizer():
    if MODEL_NAME not in _tokenizer_cache:
        _tokenizer_cache[MODEL_NAME] = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _tokenizer_cache[MODEL_NAME]


class MedDataset(Dataset):
    def __init__(self, hf_ds):
        self.data = hf_ds
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        row = self.data[idx]
        return {
            "input_ids":      torch.tensor(row["input_ids"],      dtype=torch.long),
            "attention_mask": torch.tensor(row["attention_mask"], dtype=torch.long),
            "labels":         torch.tensor(row["labels"],         dtype=torch.long),
        }


def load_data(max_len=MAX_LEN):
    """Returns full_train_dataset (for CV) and test_dataset."""
    tok = get_tokenizer()
    ds  = load_dataset(DATASET_NAME, "default")

    def preprocess(batch):
        enc = tok(batch[TEXT_COL], truncation=True,
                  padding="max_length", max_length=max_len)
        enc["labels"] = [int(l) - 1 for l in batch[LABEL_COL]]
        return enc

    ds = ds.map(preprocess, batched=True,
                remove_columns=ds["train"].column_names)
    return MedDataset(ds["train"]), MedDataset(ds["test"])


# ═══════════════════════════════════════════════════════════════════════════
# SHARED: Training primitives
# ═══════════════════════════════════════════════════════════════════════════
def count_params(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def train_epoch(model, loader, optimizer, scheduler):
    model.train()
    total_loss = 0.0
    for batch in loader:
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["labels"].to(DEVICE)
        optimizer.zero_grad()
        out = model(input_ids=input_ids,
                    attention_mask=attention_mask, labels=labels)
        out.loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += out.loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def eval_model(model, loader):
    model.eval()
    preds, labels = [], []
    for batch in loader:
        out   = model(input_ids=batch["input_ids"].to(DEVICE),
                      attention_mask=batch["attention_mask"].to(DEVICE))
        preds.extend(out.logits.argmax(-1).cpu().numpy())
        labels.extend(batch["labels"].numpy())
    acc = accuracy_score(labels, preds) * 100
    f1  = f1_score(labels, preds, average="macro", zero_division=0) * 100
    return round(acc, 4), round(f1, 4), preds, labels


def run_cv(build_model_fn, train_ds, tag, seed=BASE_SEED, max_len=MAX_LEN):
    """
    5-fold stratified CV.
    Returns dict with fold_accs, fold_f1s, mean_acc, std_acc, mean_f1, std_f1,
    trainable_params, total_params.
    """
    labels_all = np.array([train_ds[i]["labels"].item()
                           for i in range(len(train_ds))])
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)

    fold_accs, fold_f1s = [], []
    trainable_params = total_params = None

    for fold, (tr_idx, val_idx) in enumerate(
            skf.split(np.zeros(len(labels_all)), labels_all)):
        print(f"  [{tag}] Fold {fold+1}/{N_FOLDS}", flush=True)

        tr_loader  = DataLoader(Subset(train_ds, tr_idx.tolist()),
                                batch_size=TRAIN_BS, shuffle=True,
                                pin_memory=True, num_workers=4)
        val_loader = DataLoader(Subset(train_ds, val_idx.tolist()),
                                batch_size=EVAL_BS, shuffle=False,
                                pin_memory=True, num_workers=4)

        model     = build_model_fn().to(DEVICE)
        tp, trp   = count_params(model)
        if trainable_params is None:
            trainable_params = trp
            total_params     = tp

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=LR)
        total_steps  = len(tr_loader) * TRAIN_EPOCHS
        warmup_steps = math.ceil(total_steps * WARMUP_RATIO)
        scheduler    = get_linear_schedule_with_warmup(
            optimizer, warmup_steps, total_steps)

        for epoch in range(TRAIN_EPOCHS):
            loss = train_epoch(model, tr_loader, optimizer, scheduler)
        acc, f1, _, _ = eval_model(model, val_loader)
        fold_accs.append(acc)
        fold_f1s.append(f1)
        print(f"    acc={acc:.2f}%  macro-f1={f1:.2f}%  loss={loss:.4f}",
              flush=True)

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "tag":              tag,
        "fold_accs":        fold_accs,
        "fold_f1s":         fold_f1s,
        "mean_acc":         round(float(np.mean(fold_accs)), 2),
        "std_acc":          round(float(np.std(fold_accs)),  2),
        "mean_f1":          round(float(np.mean(fold_f1s)),  2),
        "std_f1":           round(float(np.std(fold_f1s)),   2),
        "trainable_params": trainable_params,
        "total_params":     total_params,
        "efficiency_ratio": round(total_params / trainable_params, 1),
        "pct_trainable":    round(trainable_params / total_params * 100, 4),
    }


# ═══════════════════════════════════════════════════════════════════════════
# CELL 2 — R2.2: Full fine-tuning 5-fold CV
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("CELL 2 — Full fine-tuning 5-fold CV (R2.2)")
print("="*60)

if load_result("fft_5fold") is not None:
    print("Already done — skipping.")
    fft_result = load_result("fft_5fold")
else:
    train_ds, test_ds = load_data()

    def build_fft():
        return AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=NUM_LABELS,
            ignore_mismatched_sizes=True)

    t0 = time.time()
    fft_result = run_cv(build_fft, train_ds, tag="FFT")
    fft_result["runtime_s"] = round(time.time() - t0, 1)

    # Also evaluate on official test set with one full run
    print("  Running final test-set evaluation …")
    model = build_fft().to(DEVICE)
    tr_loader  = DataLoader(train_ds, batch_size=TRAIN_BS, shuffle=True,
                            pin_memory=True, num_workers=4)
    optimizer  = torch.optim.AdamW(model.parameters(), lr=2e-5)
    total_steps = len(tr_loader) * TRAIN_EPOCHS
    scheduler   = get_linear_schedule_with_warmup(
        optimizer, math.ceil(total_steps * WARMUP_RATIO), total_steps)
    for epoch in range(TRAIN_EPOCHS):
        train_epoch(model, tr_loader, optimizer, scheduler)
    tst_loader = DataLoader(test_ds, batch_size=EVAL_BS, shuffle=False,
                            pin_memory=True, num_workers=4)
    test_acc, test_f1, _, _ = eval_model(model, tst_loader)
    fft_result["test_acc"] = test_acc
    fft_result["test_f1"]  = test_f1
    del model
    gc.collect(); torch.cuda.empty_cache()

    save("fft_5fold", fft_result)

print(f"  FFT CV: {fft_result['mean_acc']:.2f} ± {fft_result['std_acc']:.2f}%")
print(f"  Fold accs: {fft_result['fold_accs']}")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 3 — R2.1: LoRA baseline (re-confirm main results)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("CELL 3 — LoRA (standard, re-confirm) 5-fold CV (R2.1)")
print("="*60)

if load_result("lora_5fold") is not None:
    print("Already done — skipping.")
    lora_result = load_result("lora_5fold")
else:
    train_ds, test_ds = load_data()

    def build_lora():
        base = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=NUM_LABELS, ignore_mismatched_sizes=True)
        cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8, lora_alpha=32, lora_dropout=0.1,
            target_modules=["query", "key", "value"],
            bias="none",
        )
        return get_peft_model(base, cfg)

    t0 = time.time()
    lora_result = run_cv(build_lora, train_ds, tag="LoRA")
    lora_result["runtime_s"] = round(time.time() - t0, 1)
    save("lora_5fold", lora_result)

print(f"  LoRA CV: {lora_result['mean_acc']:.2f} ± {lora_result['std_acc']:.2f}%")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 4 — R2.1: IA³ baseline
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("CELL 4 — IA³ 5-fold CV (R2.1)")
print("="*60)

if load_result("ia3_5fold") is not None:
    print("Already done — skipping.")
    ia3_result = load_result("ia3_5fold")
else:
    train_ds, _ = load_data()

    def build_ia3():
        base = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=NUM_LABELS, ignore_mismatched_sizes=True)
        cfg = IA3Config(
            task_type=TaskType.SEQ_CLS,
            target_modules=["key", "value", "output.dense"],
            feedforward_modules=["output.dense"],
        )
        return get_peft_model(base, cfg)

    t0 = time.time()
    ia3_result = run_cv(build_ia3, train_ds, tag="IA3")
    ia3_result["runtime_s"] = round(time.time() - t0, 1)
    save("ia3_5fold", ia3_result)

print(f"  IA³  CV: {ia3_result['mean_acc']:.2f} ± {ia3_result['std_acc']:.2f}%")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 5 — R2.1: LoRA-FA (frozen-A matrices = adaptive LoRA proxy)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("CELL 5 — LoRA-FA (frozen A, adaptive proxy) 5-fold CV (R2.1)")
print("="*60)

if load_result("lorafa_5fold") is not None:
    print("Already done — skipping.")
    lorafa_result = load_result("lorafa_5fold")
else:
    train_ds, _ = load_data()

    def build_lorafa():
        """LoRA with matrix A frozen (only B trained).
        This is a lightweight adaptive-LoRA proxy:
        A is fixed random projection; only B is updated.
        Trainable params ≈ half of standard LoRA."""
        base = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=NUM_LABELS, ignore_mismatched_sizes=True)
        cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8, lora_alpha=32, lora_dropout=0.1,
            target_modules=["query", "key", "value"],
            bias="none",
            init_lora_weights=True,  # standard kaiming init
        )
        model = get_peft_model(base, cfg)
        # Freeze all lora_A matrices (keep lora_B trainable)
        for name, param in model.named_parameters():
            if "lora_A" in name:
                param.requires_grad = False
        return model

    t0 = time.time()
    lorafa_result = run_cv(build_lorafa, train_ds, tag="LoRA-FA")
    lorafa_result["runtime_s"] = round(time.time() - t0, 1)
    save("lorafa_5fold", lorafa_result)

print(f"  LoRA-FA CV: {lorafa_result['mean_acc']:.2f} ± {lorafa_result['std_acc']:.2f}%")


# ═══════════════════════════════════════════════════════════════════════════
# CELL 6 — R2.4: Target-module ablation
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("CELL 6 — Target-module ablation (R2.4)")
print("="*60)

MODULE_CONFIGS = {
    "query_only":       ["query"],
    "value_only":       ["value"],
    "query_value":      ["query", "value"],
    "query_key_value":  ["query", "key", "value"],      # ← current (selected)
    "all_attention":    ["query", "key", "value",
                         "dense"],                      # include output proj
}

if load_result("module_ablation") is not None:
    print("Already done — skipping.")
    module_results = load_result("module_ablation")
else:
    train_ds, _ = load_data()
    module_results = {}

    for mod_name, modules in MODULE_CONFIGS.items():
        if mod_name in module_results:
            print(f"  [SKIP] {mod_name}")
            continue

        def build_mod(m=modules):
            base = AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME, num_labels=NUM_LABELS, ignore_mismatched_sizes=True)
            cfg = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=8, lora_alpha=32, lora_dropout=0.1,
                target_modules=m, bias="none",
            )
            return get_peft_model(base, cfg)

        t0  = time.time()
        res = run_cv(build_mod, train_ds, tag=mod_name)
        res["runtime_s"]    = round(time.time() - t0, 1)
        res["modules"]      = modules
        module_results[mod_name] = res
        save("module_ablation", module_results)
        print(f"  {mod_name:20s}: {res['mean_acc']:.2f} ± {res['std_acc']:.2f}%  "
              f"  params={res['trainable_params']:,}")

    save("module_ablation", module_results)


# ═══════════════════════════════════════════════════════════════════════════
# CELL 7 — R2.4: Sequence-length sensitivity
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("CELL 7 — Sequence-length sensitivity (R2.4)")
print("="*60)

SEQ_LENGTHS = [64, 128, 256, 512]

if load_result("seqlen_sensitivity") is not None:
    print("Already done — skipping.")
    seqlen_results = load_result("seqlen_sensitivity")
else:
    seqlen_results = {}

    for sl in SEQ_LENGTHS:
        key = str(sl)
        if key in seqlen_results:
            print(f"  [SKIP] max_len={sl}")
            continue

        print(f"\n  max_len = {sl}")
        train_ds_sl, _ = load_data(max_len=sl)

        def build_sl():
            base = AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME, num_labels=NUM_LABELS, ignore_mismatched_sizes=True)
            cfg = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=8, lora_alpha=32, lora_dropout=0.1,
                target_modules=["query", "key", "value"], bias="none",
            )
            return get_peft_model(base, cfg)

        t0  = time.time()
        res = run_cv(build_sl, train_ds_sl, tag=f"seqlen_{sl}")
        res["runtime_s"] = round(time.time() - t0, 1)
        res["max_len"]   = sl
        seqlen_results[key] = res
        save("seqlen_sensitivity", seqlen_results)
        print(f"  max_len={sl}: {res['mean_acc']:.2f} ± {res['std_acc']:.2f}%")

    save("seqlen_sensitivity", seqlen_results)


# ═══════════════════════════════════════════════════════════════════════════
# CELL 8 — R2.4: Seed variance study
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("CELL 8 — Seed variance study (R2.4)")
print("="*60)

SEEDS = [42, 123, 2024, 7, 999]

if load_result("seed_variance") is not None:
    print("Already done — skipping.")
    seed_results = load_result("seed_variance")
else:
    train_ds, _ = load_data()
    seed_results = {}

    for seed in SEEDS:
        key = str(seed)
        if key in seed_results:
            print(f"  [SKIP] seed={seed}")
            continue

        def build_seed():
            base = AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME, num_labels=NUM_LABELS, ignore_mismatched_sizes=True)
            cfg = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=8, lora_alpha=32, lora_dropout=0.1,
                target_modules=["query", "key", "value"], bias="none",
            )
            return get_peft_model(base, cfg)

        torch.manual_seed(seed)
        np.random.seed(seed)

        t0  = time.time()
        res = run_cv(build_seed, train_ds, tag=f"seed_{seed}", seed=seed)
        res["runtime_s"] = round(time.time() - t0, 1)
        res["seed"]      = seed
        seed_results[key] = res
        save("seed_variance", seed_results)
        print(f"  seed={seed}: {res['mean_acc']:.2f} ± {res['std_acc']:.2f}%")

    save("seed_variance", seed_results)


# ═══════════════════════════════════════════════════════════════════════════
# CELL 9 — R2.7: GPU profiling (memory + wall-clock + inference latency)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("CELL 9 — GPU profiling (R2.7)")
print("="*60)

def profile_training(build_fn, tag, n_steps=100):
    """Measure peak GPU memory and throughput during training."""
    train_ds, test_ds = load_data()
    loader = DataLoader(train_ds, batch_size=TRAIN_BS, shuffle=True,
                        pin_memory=True, num_workers=4)
    model  = build_fn().to(DEVICE)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=LR)

    # Warmup
    model.train()
    torch.cuda.reset_peak_memory_stats()
    for i, batch in enumerate(loader):
        if i >= 5:
            break
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["labels"].to(DEVICE)
        optimizer.zero_grad()
        out = model(input_ids=input_ids,
                    attention_mask=attention_mask, labels=labels)
        out.loss.backward()
        optimizer.step()

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_start = time.time()
    samples  = 0
    for i, batch in enumerate(loader):
        if i >= n_steps:
            break
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["labels"].to(DEVICE)
        optimizer.zero_grad()
        out = model(input_ids=input_ids,
                    attention_mask=attention_mask, labels=labels)
        out.loss.backward()
        optimizer.step()
        samples += TRAIN_BS
    torch.cuda.synchronize()
    t_train = time.time() - t_start
    peak_train_mb = torch.cuda.max_memory_allocated() / 1e6

    # Inference latency (single sample)
    model.eval()
    single_input = {k: v[:1].to(DEVICE) for k, v in
                    next(iter(DataLoader(test_ds, batch_size=1))).items()
                    if k != "labels"}
    # warmup
    for _ in range(10):
        with torch.no_grad():
            model(**single_input)
    torch.cuda.synchronize()
    t0 = time.time()
    N_INFER = 200
    for _ in range(N_INFER):
        with torch.no_grad():
            model(**single_input)
    torch.cuda.synchronize()
    latency_ms = (time.time() - t0) / N_INFER * 1000

    # Batch inference throughput
    batch_input = {k: v.to(DEVICE) for k, v in
                   next(iter(DataLoader(test_ds, batch_size=32))).items()
                   if k != "labels"}
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(50):
        with torch.no_grad():
            model(**batch_input)
    torch.cuda.synchronize()
    batch_throughput = 32 * 50 / (time.time() - t0)
    peak_infer_mb = torch.cuda.max_memory_allocated() / 1e6

    total_p, trainable_p = count_params(model)

    del model, optimizer
    gc.collect(); torch.cuda.empty_cache()

    return {
        "tag":                  tag,
        "trainable_params":     trainable_p,
        "total_params":         total_p,
        "peak_train_memory_mb": round(peak_train_mb, 1),
        "train_throughput_sps": round(samples / t_train, 1),
        "inference_latency_ms": round(latency_ms, 3),
        "batch_throughput_sps": round(batch_throughput, 1),
        "peak_infer_memory_mb": round(peak_infer_mb, 1),
    }


if load_result("gpu_profile") is not None:
    print("Already done — skipping.")
    gpu_profile = load_result("gpu_profile")
else:
    gpu_profile = {}

    configs = {
        "LoRA": lambda: get_peft_model(
            AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME, num_labels=NUM_LABELS, ignore_mismatched_sizes=True),
            LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=32,
                       lora_dropout=0.1, target_modules=["query","key","value"],
                       bias="none")),
        "IA3": lambda: get_peft_model(
            AutoModelForSequenceClassification.from_pretrained(
                MODEL_NAME, num_labels=NUM_LABELS, ignore_mismatched_sizes=True),
            IA3Config(task_type=TaskType.SEQ_CLS,
                      target_modules=["key","value","output.dense"],
                      feedforward_modules=["output.dense"])),
        "FFT": lambda: AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=NUM_LABELS, ignore_mismatched_sizes=True),
    }

    for name, build_fn in configs.items():
        print(f"\n  Profiling {name} …")
        gpu_profile[name] = profile_training(build_fn, tag=name)
        save("gpu_profile", gpu_profile)
        r = gpu_profile[name]
        print(f"    Peak train mem : {r['peak_train_memory_mb']:.0f} MB")
        print(f"    Train throughput: {r['train_throughput_sps']:.1f} samples/s")
        print(f"    Infer latency  : {r['inference_latency_ms']:.2f} ms/sample")
        print(f"    Batch throughput: {r['batch_throughput_sps']:.1f} samples/s")

    save("gpu_profile", gpu_profile)


# ═══════════════════════════════════════════════════════════════════════════
# CELL 10 — Compute statistics + generate manuscript-ready tables
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("CELL 10 — Statistical tests + manuscript tables")
print("="*60)

lora_result   = load_result("lora_5fold")
fft_result    = load_result("fft_5fold")
ia3_result    = load_result("ia3_5fold")
lorafa_result = load_result("lorafa_5fold")
module_res    = load_result("module_ablation")
seqlen_res    = load_result("seqlen_sensitivity")
seed_res      = load_result("seed_variance")
gpu_prof      = load_result("gpu_profile")

# ── R2.2: Paired t-test (LoRA vs FFT, fold-level) ─────────────────────────
lora_folds = np.array(lora_result["fold_accs"])
fft_folds  = np.array(fft_result["fold_accs"])
diffs      = lora_folds - fft_folds
t_stat, p_val = stats.ttest_rel(lora_folds, fft_folds)
se     = np.std(diffs, ddof=1) / np.sqrt(N_FOLDS)
t_crit = stats.t.ppf(0.975, df=N_FOLDS - 1)
ci_lo  = np.mean(diffs) - t_crit * se
ci_hi  = np.mean(diffs) + t_crit * se

print("\n── PAIRED T-TEST: LoRA vs Full Fine-Tuning ──")
print(f"  LoRA fold accs  : {lora_folds.tolist()}")
print(f"  FFT  fold accs  : {fft_folds.tolist()}")
print(f"  Differences     : {diffs.round(4).tolist()}")
print(f"  Mean diff       : {np.mean(diffs):.4f} pp")
print(f"  SE              : {se:.4f}")
print(f"  t-statistic     : {t_stat:.4f}")
print(f"  p-value (2-tail): {p_val:.4f}")
print(f"  95% CI          : [{ci_lo:.2f}%, {ci_hi:.2f}%]")

# ── Seed variance summary ──────────────────────────────────────────────────
seed_means = [v["mean_acc"] for v in seed_res.values()]
seed_stds  = [v["std_acc"]  for v in seed_res.values()]
print(f"\n── SEED VARIANCE ──")
print(f"  Seed accs (5 seeds × 5 folds mean): {seed_means}")
print(f"  Grand mean: {np.mean(seed_means):.2f}%  std across seeds: {np.std(seed_means):.2f}%")

# ── Comparison table: PEFT methods ────────────────────────────────────────
print("\n── TABLE: PEFT METHOD COMPARISON ──")
print(f"  {'Method':<15} {'Acc (%)':>12} {'Macro-F1':>10} {'Params':>12} {'Ratio':>8} {'Pct%':>8}")
print(f"  {'-'*70}")
for res, name in [(lora_result, 'LoRA (ours)'),
                  (ia3_result,  'IA³'),
                  (lorafa_result,'LoRA-FA'),
                  (fft_result,  'Full FT')]:
    print(f"  {name:<15} "
          f"{res['mean_acc']:>5.2f}±{res['std_acc']:.2f}  "
          f"{res['mean_f1']:>5.2f}±{res['std_f1']:.2f}  "
          f"{res['trainable_params']:>12,}  "
          f"{res['efficiency_ratio']:>8.1f}x  "
          f"{res['pct_trainable']:>7.4f}%")

# ── Target-module ablation table ──────────────────────────────────────────
print("\n── TABLE: TARGET-MODULE ABLATION ──")
for key, res in module_res.items():
    star = " ← selected" if key == "query_key_value" else ""
    print(f"  {key:<20} {res['mean_acc']:.2f}±{res['std_acc']:.2f}%  "
          f"params={res['trainable_params']:,}{star}")

# ── Sequence-length sensitivity ───────────────────────────────────────────
print("\n── TABLE: SEQUENCE LENGTH SENSITIVITY ──")
for sl, res in sorted(seqlen_res.items(), key=lambda x: int(x[0])):
    star = " ← selected" if int(sl) == 128 else ""
    print(f"  max_len={sl:>3}:  {res['mean_acc']:.2f}±{res['std_acc']:.2f}%{star}")

# ── GPU Profile table ─────────────────────────────────────────────────────
print("\n── TABLE: GPU PROFILING (R2.7) ──")
print(f"  {'Method':<10} {'Train Mem MB':>14} {'Train SPS':>11} "
      f"{'Infer ms':>10} {'Batch SPS':>11}")
print(f"  {'-'*60}")
for method, r in gpu_prof.items():
    print(f"  {method:<10} {r['peak_train_memory_mb']:>14.0f} "
          f"{r['train_throughput_sps']:>11.1f} "
          f"{r['inference_latency_ms']:>10.2f} "
          f"{r['batch_throughput_sps']:>11.1f}")

# ── Pareto data (accuracy vs trainable params) ─────────────────────────────
print("\n── PARETO DATA: Acc vs Trainable Params ──")
pareto = {}
for res, name in [(lora_result, 'LoRA'), (ia3_result, 'IA3'),
                  (lorafa_result, 'LoRA-FA'), (fft_result, 'FFT')]:
    pareto[name] = {"params": res["trainable_params"], "acc": res["mean_acc"]}
    print(f"  {name:<10}: params={res['trainable_params']:>12,}  acc={res['mean_acc']:.2f}%")

for key, res in module_res.items():
    pareto[f"mod_{key}"] = {"params": res["trainable_params"], "acc": res["mean_acc"]}

save("pareto_data", pareto)
print("\n✓ All done. Results in ./results/")
