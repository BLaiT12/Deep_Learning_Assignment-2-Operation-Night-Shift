"""Score URLs (Part 1 CNN) or HDFS log sequences (Part 2 LSTM) from a CSV file.

Usage:
    python predict.py --input redteam_urls.csv --output redteam_scored.csv
    python predict.py --input hdfs_test_sample_20.csv --output hdfs_sample_20_scored.csv
"""

import argparse
import csv
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

MODELS_DIR = Path(__file__).resolve().parent / "models"
BATCH_SIZE = 256
EVENT_PATTERN = re.compile(r"E\d+")


class UrlCNN(nn.Module):
    """Character-level CNN from Part 1 (exact architecture and masked max pooling)."""

    def __init__(self, vocab_size, embedding_dim, channels, kernel_size, dropout, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.conv = nn.Conv1d(embedding_dim, channels, kernel_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(channels, 1)

    def forward(self, tokens):
        embedded = self.embedding(tokens).transpose(1, 2)
        activations = self.relu(self.conv(embedded))
        valid_windows = (
            tokens.ne(self.pad_id).sum(dim=1) - self.conv.kernel_size[0] + 1
        ).clamp_min(1)
        positions = torch.arange(activations.shape[-1], device=tokens.device)
        is_padding = positions.unsqueeze(0) >= valid_windows.unsqueeze(1)
        activations = activations.masked_fill(is_padding.unsqueeze(1), -torch.inf)
        pooled = activations.amax(dim=-1)
        return self.output(self.dropout(pooled)).squeeze(1)


class HDFSLSTM(nn.Module):
    """LSTM log anomaly detector from Part 2 (with pack_padded_sequence)."""

    def __init__(self, vocab_size, embed_dim=16, hidden_size=64, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x, lengths):
        embedded = self.embedding(x)
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)
        return self.fc(hidden[-1]).squeeze(1)


def read_input_csv(path: Path):
    """Read CSV safely and detect whether input column is 'url' or 'events'."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader, [])
        if not header or "" in header or len(set(header)) != len(header):
            raise ValueError("Input CSV must have unique, non-empty column names.")
        rows = [row for row in reader if row]
        for idx, row in enumerate(rows, start=2):
            if len(row) != len(header):
                raise ValueError(f"Row {idx} has {len(row)} fields, expected {len(header)}.")

    detected = set(header) & {"url", "events"}
    if len(detected) != 1:
        raise ValueError("Input CSV must contain exactly one column named 'url' or 'events'.")
    input_col = detected.pop()
    return pd.DataFrame(rows, columns=header), input_col


def parse_events(value: str):
    """Parse event IDs from 'E5 E22', '[E5,E22]', 'E5,E22', or \"['E5', 'E22']\"."""
    events = EVENT_PATTERN.findall(str(value))
    if not events:
        raise ValueError(f"No valid event IDs (e.g. E5, E22) found in: {value!r}")
    return events


def load_url_model(models_dir: Path, device: torch.device):
    p1 = models_dir / "part1"
    cfg = json.loads((p1 / "cnn_config.json").read_text(encoding="utf-8"))
    vocab = json.loads((p1 / "url_vocab.json").read_text(encoding="utf-8"))
    thresholds = json.loads((p1 / "thresholds.json").read_text(encoding="utf-8"))

    model = UrlCNN(
        **cfg["architecture"],
        pad_id=cfg["pad_id"],
    ).to(device)
    state = torch.load(p1 / "url_cnn.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return {
        "model": model,
        "vocab": vocab["characters"],
        "max_len": int(cfg["max_length"]),
        "pad_id": int(cfg["pad_id"]),
        "unk_id": int(cfg["unknown_id"]),
        "threshold": float(thresholds["cnn"]["threshold"]),
    }


def load_log_model(models_dir: Path, device: torch.device):
    ckpt = torch.load(
        models_dir / "part2" / "hdfs_lstm.pt",
        map_location=device,
        weights_only=False,
    )
    model = HDFSLSTM(
        vocab_size=int(ckpt["vocab_size"]),
        embed_dim=int(ckpt["embed_dim"]),
        hidden_size=int(ckpt["hidden_size"]),
        pad_idx=int(ckpt["pad_idx"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return {
        "model": model,
        "vocab": ckpt["event_to_idx"],
        "max_len": int(ckpt["L"]),
        "pad_id": int(ckpt["pad_idx"]),
        "unk_id": int(ckpt["unk_idx"]),
        "threshold": float(ckpt["threshold"]),
    }


def score_urls(urls, bundle, device):
    model = bundle["model"]
    vocab = bundle["vocab"]
    max_len = bundle["max_len"]
    pad_id = bundle["pad_id"]
    unk_id = bundle["unk_id"]

    all_scores = []
    with torch.inference_mode():
        for start in range(0, len(urls), BATCH_SIZE):
            batch = urls[start : start + BATCH_SIZE]
            arr = np.full((len(batch), max_len), pad_id, dtype=np.int64)
            for i, url in enumerate(batch):
                # Treat URL strictly as a string; never open, visit, or resolve it.
                chars = str(url)[:max_len]
                arr[i, : len(chars)] = [vocab.get(ch, unk_id) for ch in chars]
            tokens = torch.from_numpy(arr).to(device)
            probs = torch.sigmoid(model(tokens)).cpu().numpy()
            all_scores.append(probs)
    return np.concatenate(all_scores) if all_scores else np.array([], dtype=np.float32)


def score_logs(event_strings, bundle, device):
    model = bundle["model"]
    vocab = bundle["vocab"]
    max_len = bundle["max_len"]
    pad_id = bundle["pad_id"]
    unk_id = bundle["unk_id"]

    all_scores = []
    with torch.inference_mode():
        for start in range(0, len(event_strings), BATCH_SIZE):
            batch = event_strings[start : start + BATCH_SIZE]
            seqs = []
            for idx, val in enumerate(batch, start=start + 1):
                events = parse_events(val)
                encoded = [vocab.get(ev, unk_id) for ev in events[:max_len]]
                seqs.append(torch.tensor(encoded, dtype=torch.long))
            lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
            padded = pad_sequence(seqs, batch_first=True, padding_value=pad_id).to(device)
            probs = torch.sigmoid(model(padded, lengths)).cpu().numpy()
            all_scores.append(probs)
    return np.concatenate(all_scores) if all_scores else np.array([], dtype=np.float32)


def write_output_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".csv", delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)
    try:
        df.to_csv(tmp_path, index=False)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Score URL or HDFS event CSV with saved detectors.")
    parser.add_argument("--input", required=True, type=Path, help="Input CSV with 'url' or 'events' column")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV with added 'score' and 'alert' columns")
    parser.add_argument("--models-dir", default=MODELS_DIR, type=Path, help="Directory with part1/ and part2/ models")
    args = parser.parse_args()

    if args.input.resolve() == args.output.resolve():
        parser.exit(1, "Error: --output must be a different file from --input.\n")

    try:
        df, input_col = read_input_csv(args.input)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 1))

        if input_col == "url":
            bundle = load_url_model(args.models_dir, device)
            scores = score_urls(df[input_col].tolist(), bundle, device)
            model_label = "Part 1 UrlCNN"
        else:
            bundle = load_log_model(args.models_dir, device)
            scores = score_logs(df[input_col].tolist(), bundle, device)
            model_label = "Part 2 HDFSLSTM"

        out_df = df.copy()
        out_df["score"] = np.round(scores.astype(np.float64), 6)
        out_df["alert"] = (scores >= bundle["threshold"]).astype(int)
        write_output_csv(out_df, args.output)
    except Exception as exc:
        parser.exit(1, f"Prediction failed: {exc}\n")

    n_alerts = int(out_df["alert"].sum())
    print(
        f"[{model_label}] Scored {len(out_df)} {input_col} rows "
        f"(threshold={bundle['threshold']:.6f}, alerts={n_alerts}/{len(out_df)}) -> {args.output}"
    )


if __name__ == "__main__":
    main()
