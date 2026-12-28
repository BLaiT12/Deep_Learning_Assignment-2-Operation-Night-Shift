"""Model definitions and input processing for Operation Night Shift."""

import ast
import json
import re

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


PAD_ID = 0
UNKNOWN_ID = 1
EVENT_ID = re.compile(r"[A-Za-z0-9_.:\-]+")


class UrlCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, channels, kernel_size,
                 dropout):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=PAD_ID
        )
        self.conv = nn.Conv1d(embedding_dim, channels, kernel_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(channels, 1)

    def forward(self, tokens):
        embedded = self.embedding(tokens).transpose(1, 2)
        activations = self.relu(self.conv(embedded))
        valid_windows = (
            tokens.ne(PAD_ID).sum(dim=1) - self.conv.kernel_size[0] + 1
        ).clamp_min(1)
        positions = torch.arange(activations.shape[-1], device=tokens.device)
        is_padding = positions.unsqueeze(0) >= valid_windows.unsqueeze(1)
        activations = activations.masked_fill(
            is_padding.unsqueeze(1), -torch.inf
        )
        pooled = activations.amax(dim=-1)
        return self.output(self.dropout(pooled)).squeeze(1)


class LogGRU(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=PAD_ID
        )
        self.gru = nn.GRU(embedding_dim, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, tokens, lengths):
        embedded = self.embedding(tokens)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.gru(packed)
        return self.output(hidden[-1]).squeeze(1)


def parse_events(value):
    """Accept HDFS bracket notation, quoted lists, or space-separated IDs."""
    text = value.strip()
    if text.startswith("[") and text.endswith("]"):
        content = text[1:-1]
        if "'" in content or '"' in content:
            events = ast.literal_eval(text)
        else:
            events = [event.strip() for event in content.split(",")]
    else:
        events = text.split()
    if not events or any(
        not isinstance(event, str) or not EVENT_ID.fullmatch(event)
        for event in events
    ):
        raise ValueError("Expected a nonempty sequence of event IDs.")
    return tuple(events)


def _encode(sequences, token_to_id, max_length):
    encoded = np.full((len(sequences), max_length), PAD_ID, dtype=np.int32)
    lengths = np.empty(len(sequences), dtype=np.int64)
    for index, sequence in enumerate(sequences):
        prefix = sequence[:max_length]
        lengths[index] = len(prefix)
        encoded[index, :len(prefix)] = [
            token_to_id.get(token, UNKNOWN_ID) for token in prefix
        ]
    return torch.from_numpy(encoded), torch.from_numpy(lengths)


def encode_urls(urls, char_to_id, max_length):
    tokens, _ = _encode(urls, char_to_id, max_length)
    return tokens


def encode_events(sequences, event_to_id, max_length):
    return _encode(sequences, event_to_id, max_length)


def load_detector(models_dir, input_type, device):
    if input_type == "url":
        directory = models_dir / "part1"
        config_file, vocab_file, weight_file = (
            "cnn_config.json", "url_vocab.json", "url_cnn.pt"
        )
        model_class, vocab_key, threshold_key = UrlCNN, "characters", "cnn"
    else:
        directory = models_dir / "part2"
        config_file, vocab_file, weight_file = (
            "gru_config.json", "event_vocab.json", "log_gru.pt"
        )
        model_class, vocab_key, threshold_key = LogGRU, "events", "gru"

    config = json.loads((directory / config_file).read_text(encoding="utf-8"))
    vocab = json.loads((directory / vocab_file).read_text(encoding="utf-8"))
    thresholds = json.loads(
        (directory / "thresholds.json").read_text(encoding="utf-8")
    )
    model = model_class(**config["architecture"]).to(device)
    state = torch.load(directory / weight_file, weights_only=True,
                       map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, vocab[vocab_key], config["max_length"], (
        thresholds[threshold_key]["threshold"]
    )


def score_batch(model, values, vocabulary, max_length, input_type, device):
    with torch.inference_mode():
        if input_type == "url":
            tokens = encode_urls(values, vocabulary, max_length)
            logits = model(tokens.to(device))
        else:
            tokens, lengths = encode_events(values, vocabulary, max_length)
            logits = model(tokens.to(device), lengths)
        return logits.sigmoid().cpu().numpy()
