"""Collect the machine-checkable facts for every model from the Hugging Face Hub.

Writes data/hf_facts.csv: licence, gating, parameter count, architecture,
context length and creation date from the Hub API and config.json, plus
model-card lines that mention training compute or training data. These
facts carry the Hub URL as their source, so they count as confirmed.

Every row is pinned: `revision` is the full commit id the repo had when it was
read, and config.json and the model card are fetched at exactly that commit.

Usage:
    python scripts/fetch_hf_facts.py              # all repos in data/scorecard.csv
    python scripts/fetch_hf_facts.py org/repo ... # only these
"""

import csv
import datetime as dt
import json
import math
import struct
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("SM_DATA", ROOT / "data"))  # SM_DATA: another data directory, e.g. a local overlay
OUT = DATA_DIR / "hf_facts.csv"
FIELDS = [
    "hf_repo", "fetched", "license", "license_name", "gated", "created", "revision",
    "params_b", "model_type", "context", "pipeline_tag", "architecture", "arch_json",
    "compute_evidence", "data_evidence",
]
# config.json keys the memory estimate needs (top level or text_config).
ARCH_KEYS = (
    "model_type", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
    "head_dim", "hidden_size", "sliding_window", "kv_lora_rank", "qk_rope_head_dim",
    "qk_nope_head_dim", "v_head_dim", "num_global_key_value_heads", "global_head_dim",
    "attention_k_eq_v", "linear_num_value_heads", "linear_key_head_dim",
    "linear_value_head_dim", "mamba_num_heads", "mamba_head_dim", "ssm_state_size",
    "num_blocks", "num_heads", "embedding_dim", "qk_dim_factor", "v_dim_factor",
    "max_position_embeddings",
)


def text_config(cfg):
    """The language model's part of config.json (multimodal models nest it)."""
    return cfg.get("text_config") or cfg.get("llm_config") or cfg


def arch_summary(cfg):
    """The architecture facts the memory estimate needs, as a compact dict."""
    text = text_config(cfg)
    out = {k: text[k] for k in ARCH_KEYS if text.get(k) is not None}
    if "model_type" in cfg:
        out["outer_model_type"] = cfg["model_type"]
    layer_types = text.get("layer_types")
    if layer_types:
        out["layer_types"] = {t: layer_types.count(t) for t in sorted(set(layer_types))}
    sources = text.get("kv_source_layers")  # Kolibri 1.1: the layer whose keys and values a layer attends to
    if layer_types and isinstance(sources, list) and len(sources) == len(layer_types):
        out["kv_stores"] = {t: len({s for s, lt in zip(sources, layer_types) if lt == t})
                            for t in sorted(set(layer_types))}
    pattern = text.get("hybrid_override_pattern")
    if pattern:
        out["hybrid_pattern"] = {"attention": pattern.count("*"), "mamba": pattern.count("M"), "mlp": pattern.count("-")}
    blocks = text.get("layers_block_type")  # Nemotron Omni: the same pattern as a list of names
    if blocks:
        out["hybrid_pattern"] = {"attention": blocks.count("attention"), "mamba": blocks.count("mamba"),
                                 "mlp": blocks.count("moe") + blocks.count("mlp")}
    return out
COMPUTE = re.compile(
    r"(EuroHPC|MareNostrum|LUMI|Leonardo|Jean Zay|GENCI|Alps|CSCS|JUWELS|JUPITER|"
    r"Helios|Karolina|Deucalion|Berzelius|H100|B200|MI250X|GH200|AI Factor)",
    re.I,
)
DATA = re.compile(
    r"(training data|pre-?training (data|corpus)|dataset[s]? (is|are) (publicly )?available|"
    r"open data|Common Corpus|FineWeb|DCLM|tokens? of)",
    re.I,
)


def _token():
    for p in ("~/.cache/huggingface/token", "~/.huggingface/token"):
        p = Path(os.path.expanduser(p))
        if p.exists():
            return p.read_text().strip()
    return os.environ.get("HF_TOKEN")


TOKEN = _token()


def get(url):
    headers = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def get_range(url, start, end):
    headers = {"Range": f"bytes={start}-{end}"}
    if TOKEN:
        headers["Authorization"] = f"Bearer {TOKEN}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        return r.read()


# Tensors that hold quantization scales, not model parameters.
SCALE_SUFFIXES = ("weight_scale", "weight_scale_2", "weight_global_scale", "qscale_weight",
                  "qscale_act", "input_scale")


def params_from_headers(repo, ref, files):
    """Parameter count from the safetensors headers, for repos where the Hub gives none
    (e.g. Mistral's own format with packed 4-bit experts). Only the header of each file is
    read (a few MB in total). A byte tensor `x.weight` next to a `x.weight_scale` holds two
    4-bit values per byte (MXFP4, NVFP4) and counts twice; scale tensors do not count.
    Checked on 2026-12-17 against the model cards: Mistral 5 Nano 95.21B and Flash 422.25B
    without the vision encoder and MTP layers (cards: 95.2B and 422.1B)."""
    total = 0
    for name in files:
        url = f"https://huggingface.co/{repo}/resolve/{ref}/{name}"
        n = struct.unpack("<Q", get_range(url, 0, 7))[0]
        header = json.loads(get_range(url, 8, 8 + n - 1))
        header.pop("__metadata__", None)
        for key, t in header.items():
            if key.rsplit(".", 1)[-1] in SCALE_SUFFIXES:
                continue
            count = math.prod(t["shape"])
            if t["dtype"] in ("U8", "I8") and key.endswith(".weight") and key + "_scale" in header:
                count *= 2
            total += count
    return total


def weight_files(repo, ref, siblings):
    """The safetensors files that make up the model. A repo can hold one model in two
    layouts (Hugging Face `model-*` and Mistral's `consolidated*`); the files listed in one
    index are taken, the Hugging Face index first."""
    names = [s["rfilename"] for s in siblings]
    for index in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        if index in names:
            weight_map = json.loads(get(f"https://huggingface.co/{repo}/resolve/{ref}/{index}"))["weight_map"]
            return sorted(set(weight_map.values()))
    files = [n for n in names if n.endswith(".safetensors") and "/" not in n]
    hf = [n for n in files if n.startswith("model")]
    return sorted(hf or files)


def evidence(text, pattern, limit=3):
    hits = []
    for line in text.splitlines():
        line = re.sub(r"<[^>]+>|\s+", " ", line).strip()
        if 20 < len(line) < 400 and pattern.search(line) and line not in hits:
            hits.append(line)
        if len(hits) == limit:
            break
    return " | ".join(hits)


def facts(repo):
    row = {"hf_repo": repo, "fetched": dt.date.today().isoformat()}
    info = json.loads(get(f"https://huggingface.co/api/models/{repo}"))
    card = info.get("cardData") or {}
    # The commit this row describes: any change to card, config or weights moves it.
    # The files below are read at this commit, not at whatever main is a moment later.
    sha = info.get("sha") or ""
    ref = sha or "main"
    row.update(
        license=card.get("license", ""),
        license_name=card.get("license_name", ""),
        gated=str(info.get("gated", False)).lower(),
        created=(info.get("createdAt") or "")[:10],
        revision=sha,
        pipeline_tag=info.get("pipeline_tag") or "",
    )
    st = info.get("safetensors") or {}
    # "total" is sometimes wrong on the Hub (PLLuM-12B-chat-2512: 414720 against
    # 12.2B in "parameters"), so take the larger of the two.
    total = max(st.get("total") or 0, sum((st.get("parameters") or {}).values()))
    if not total:
        files = weight_files(repo, ref, info.get("siblings") or [])
        total = params_from_headers(repo, ref, files) if files else 0
    row["params_b"] = f"{total / 1e9:.1f}" if total else ""
    try:
        cfg = json.loads(get(f"https://huggingface.co/{repo}/resolve/{ref}/config.json"))
        text = text_config(cfg)
        row["model_type"] = cfg.get("model_type", "")
        ctx = text.get("max_position_embeddings") or cfg.get("max_position_embeddings")
        row["context"] = str(ctx or "")
        row["architecture"] = (cfg.get("architectures") or [""])[0]
        row["arch_json"] = json.dumps(arch_summary(cfg), sort_keys=True)
    except urllib.error.HTTPError as e:
        # Gated repos: the API still reports model_type and architectures
        # without accepting the gate; context and cache layout need config.json.
        api_cfg = info.get("config") or {}
        row["model_type"] = api_cfg.get("model_type") or f"(config: HTTP {e.code})"
        row["architecture"] = (api_cfg.get("architectures") or [""])[0]
        # Mistral's own format has params.json instead of config.json; it gives the context
        # but no model type.
        if e.code == 404 and not api_cfg:
            try:
                params = json.loads(get(f"https://huggingface.co/{repo}/resolve/{ref}/params.json"))
                row["model_type"] = ""
                row["context"] = str(params.get("max_position_embeddings") or params.get("max_seq_len") or "")
            except urllib.error.HTTPError:
                pass
    try:
        readme = get(f"https://huggingface.co/{repo}/raw/{ref}/README.md")
        row["compute_evidence"] = evidence(readme, COMPUTE)
        row["data_evidence"] = evidence(readme, DATA)
    except urllib.error.HTTPError:
        pass
    return row


def main():
    repos = sys.argv[1:]
    if not repos:
        with open(DATA_DIR / "scorecard.csv", newline="") as f:
            repos = [r["hf_repo"] for r in csv.DictReader(f)]
    rows = {}
    if OUT.exists() and sys.argv[1:]:
        with open(OUT, newline="") as f:
            rows = {r["hf_repo"]: r for r in csv.DictReader(f)}
    for repo in repos:
        try:
            rows[repo] = facts(repo)
            print(f"ok   {repo}")
        except Exception as e:  # keep going; report at the end
            print(f"FAIL {repo}: {e}")
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for repo in sorted(rows):
            w.writerow({k: rows[repo].get(k, "") for k in FIELDS})


if __name__ == "__main__":
    main()
