# GPT-2 XSA Stats Extractor

Extracts per-layer, per-head **attention similarity bias** and **entropy** statistics from GPT-2 by running real forward passes on diverse text sequences.

This script supports the analysis in the marimo notebook on [Exclusive Self Attention (XSA)](https://arxiv.org/abs/2603.09078) by Shuangfei Zhai (Apple, 2026).

---

## What it measures

For each of the 144 attention heads in GPT-2 small (12 layers × 12 heads), the script computes:

**Attention Similarity Bias** — the mean cosine similarity between the attention output $y_i$ and the self-value vector $v_i$:

$$\text{bias}_{l,h} = \mathbb{E}_i\left[\cos(y_i, v_i)\right]$$

High bias means the head is largely copying its own value vector — wasting capacity on what the residual connection already provides. This is the core problem XSA addresses.

**Attention Entropy** — the mean entropy of the attention distribution:

$$\text{entropy}_{l,h} = \mathbb{E}_i\left[-\sum_j a_{i,j} \log a_{i,j}\right]$$

Low entropy = focused attention. High entropy = diffuse attention. Used as a cheap proxy for bias.

Results are averaged over N diverse sequences for statistical reliability.

---

## Installation

```bash
pip install torch transformers numpy
```

---

## Usage

**Basic (100 sequences, GPT-2 small):**
```bash
python extract_gpt2_stats.py
```

**Custom number of sequences:**
```bash
python extract_gpt2_stats.py --n_sequences 50
```

**Larger model:**
```bash
python extract_gpt2_stats.py --model gpt2-medium --n_sequences 100
```

**Custom output path:**
```bash
python extract_gpt2_stats.py --output results/my_stats.json
```

**All options:**
```bash
python extract_gpt2_stats.py --model gpt2 --n_sequences 100 --output gpt2_xsa_stats.json --quiet
```

| Argument | Default | Description |
|---|---|---|
| `--model` | `gpt2` | HuggingFace model name (`gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`) |
| `--n_sequences` | `100` | Number of text sequences to average over |
| `--output` | `gpt2_xsa_stats.json` | Output JSON file path |
| `--quiet` | `False` | Suppress progress output |

---

## Output format

The script writes a JSON file with the following structure:

```json
{
  "model": "gpt2",
  "n_sequences": 100,
  "n_skipped": 0,
  "n_layers": 12,
  "n_heads": 12,
  "bias_matrix": [[...], ...],
  "entropy_matrix": [[...], ...],
  "layer_mean_bias": [...],
  "correlation": 0.4004,
  "top_bias_heads": [
    {"rank": 1, "layer": 0, "head": 1, "bias": 0.9984, "entropy": 0.2081},
    ...
  ],
  "anti_copy_heads": [
    {"layer": 5, "head": 1, "bias": -0.2945, "entropy": 0.0495}
  ],
  "summary": {
    "max_bias": 0.9984,
    "min_bias": -0.2945,
    "mean_bias": 0.477,
    "max_bias_head": "L0H1",
    "n_anti_copy": 1
  }
}
```

### Key fields

| Field | Shape | Description |
|---|---|---|
| `bias_matrix` | `[n_layers, n_heads]` | Mean cos(yᵢ, vᵢ) per head |
| `entropy_matrix` | `[n_layers, n_heads]` | Mean attention entropy per head |
| `layer_mean_bias` | `[n_layers]` | Mean bias averaged across heads per layer |
| `correlation` | scalar | Pearson r between bias and entropy across all heads |
| `top_bias_heads` | list | Top 10 heads ranked by bias |
| `anti_copy_heads` | list | Heads with negative bias (anti-copy heads) |

---

## How it works

The script hooks into `block.attn.c_attn` — the combined Q/K/V projection in each GPT-2 attention block. Since GPT-2 uses a single linear layer to produce Q, K, and V concatenated, we split the output into thirds:

```python
Q_full = c_attn_out[:, :D]       # first third
K_full = c_attn_out[:, D:2*D]    # second third
V_full = c_attn_out[:, 2*D:]     # last third
```

Then for each head we compute causal self-attention manually and measure the cosine similarity between the output Y and value V — exactly as described in Section 2 of the XSA paper.

No training is performed. The model weights are used as-is from the HuggingFace pretrained checkpoint.

---

## Expected runtime

| Model | Sequences | Approx. time (CPU) |
|---|---|---|
| `gpt2` (124M) | 100 | ~8 minutes |
| `gpt2-medium` (345M) | 100 | ~20 minutes |
| `gpt2-large` (774M) | 100 | ~45 minutes |

GPU will be ~10× faster if available.

---

## Key findings (GPT-2 small, 100 sequences)

From running this script on GPT-2 small:

- **L0H1** has bias = **0.998** — a near-perfect identity head. Its output is almost entirely a copy of its own value vector.
- **L5H1** has bias = **−0.295** — an anti-copy head with negative cosine similarity. The paper never discusses this class of heads.
- The bias pattern is **non-monotonic** with depth — peaks at L1, troughs at L5, partially recovers at L11. This contradicts the paper's monotonic finding, which was observed on a 1.3B parameter model.
- Pearson correlation between bias and entropy across 144 heads: **r = 0.40**, confirming high-bias heads tend to have more diffuse attention patterns.

---

## Using the output in the marimo notebook

Once you have `gpt2_xsa_stats.json`, upload it to a public GitHub repository and replace the placeholder in the notebook's setup cell:

```python
# Replace this comment block:
# PLACEHOLDER: to load from your own run, replace these arrays with:
#   import json, urllib.request
#   data = json.loads(urllib.request.urlopen("YOUR_RAW_GITHUB_URL").read())
#   bias_matrix    = np.array(data["bias_matrix"])
#   entropy_matrix = np.array(data["entropy_matrix"])

# With this:
import json, urllib.request
url  = "https://raw.githubusercontent.com/YOUR_USERNAME/YOUR_REPO/main/gpt2_xsa_stats.json"
data = json.loads(urllib.request.urlopen(url).read())
bias_matrix    = np.array(data["bias_matrix"])
entropy_matrix = np.array(data["entropy_matrix"])
```

---

## Citation

```bibtex
@article{zhai2026xsa,
  title   = {Exclusive Self Attention},
  author  = {Zhai, Shuangfei},
  journal = {arXiv preprint arXiv:2603.09078},
  year    = {2026}
}
```
