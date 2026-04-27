"""
extract_gpt2_stats.py
---------------------
Extracts per-layer, per-head attention similarity bias and entropy statistics
from GPT-2 small (124M) by running forward passes on diverse text sequences.

Measures the "attention similarity bias" described in:
  Exclusive Self Attention (XSA) — Shuangfei Zhai, Apple, 2026
  https://arxiv.org/abs/2603.09078

For each of the 144 attention heads (12 layers × 12 heads), computes:
  - bias:    mean cosine similarity between attention output yᵢ and self-value vᵢ
  - entropy: mean attention entropy (proxy for focus/diffuseness)

Results are averaged over N sequences and saved to gpt2_xsa_stats.json.

Usage:
    python extract_gpt2_stats.py
    python extract_gpt2_stats.py --n_sequences 50 --output my_stats.json
    python extract_gpt2_stats.py --model gpt2-medium --n_sequences 100
"""

import argparse
import json
import sys
import time
import torch
import torch.nn.functional as F
import numpy as np

# ---------------------------------------------------------------------------
# Text corpus — 100 diverse sequences covering broad topics
# ---------------------------------------------------------------------------
TEXTS = [
    "The transformer architecture has revolutionized natural language processing. Self-attention allows each token to attend to all other tokens in the sequence, creating rich contextual representations that capture long-range dependencies effectively.",
    "In quantum mechanics, particles exhibit wave-particle duality. The Heisenberg uncertainty principle states that we cannot simultaneously know both the position and momentum of a particle with arbitrary precision.",
    "The stock market fluctuates based on investor sentiment, economic indicators, and geopolitical events. Portfolio diversification remains one of the most effective strategies for managing financial risk over the long term.",
    "Deep learning models require large amounts of labeled training data to generalize well. Transfer learning has emerged as a powerful technique to leverage pretrained representations for downstream tasks with limited data.",
    "The human brain contains approximately 86 billion neurons connected by trillions of synapses. Neural plasticity allows the brain to reorganize itself by forming new connections throughout an individual's lifetime.",
    "Climate change is driven by the accumulation of greenhouse gases in the atmosphere. Carbon dioxide and methane trap heat from the sun, leading to rising global temperatures and more extreme weather patterns.",
    "The industrial revolution transformed manufacturing processes through mechanization and steam power. This period of rapid technological change fundamentally altered social structures and economic systems across Europe and North America.",
    "Reinforcement learning trains agents to maximize cumulative reward through trial and error interactions with an environment. Q-learning and policy gradient methods represent two major paradigms in this field.",
    "Shakespeare's plays explore timeless themes of love, betrayal, ambition, and mortality. His works have been translated into every major language and continue to be performed in theaters around the world.",
    "The immune system protects the body from pathogens through a complex network of cells and proteins. T-cells and B-cells work together to identify and eliminate foreign invaders while developing immunological memory.",
    "Convolutional neural networks excel at image recognition tasks by learning hierarchical feature representations. Early layers detect edges and textures while deeper layers capture semantic concepts and object parts.",
    "The theory of relativity fundamentally changed our understanding of space and time. Einstein showed that gravity is not a force but a curvature of spacetime caused by the presence of mass and energy.",
    "Natural language processing encompasses tasks such as sentiment analysis, machine translation, and question answering. Recent large language models have achieved remarkable performance across a wide variety of linguistic benchmarks.",
    "The Amazon rainforest produces approximately twenty percent of the world's oxygen and houses ten percent of all species on Earth. Deforestation threatens this critical ecosystem and accelerates global climate change.",
    "Cryptography secures digital communications through mathematical algorithms. Public key encryption allows two parties to exchange information securely without having previously shared a secret key.",
    "The development of antibiotics in the twentieth century revolutionized medicine by making previously fatal bacterial infections treatable. However, the emergence of antibiotic resistant bacteria poses a growing threat to public health.",
    "Recurrent neural networks process sequential data by maintaining a hidden state that captures information from previous time steps. Long short-term memory networks address the vanishing gradient problem through gating mechanisms.",
    "The Renaissance period saw a remarkable flourishing of art, science, and philosophy in Europe. Artists like Leonardo da Vinci and Michelangelo created works that continue to inspire and influence culture today.",
    "Black holes are regions of spacetime where gravity is so strong that nothing, not even light, can escape. They form when massive stars collapse under their own gravity at the end of their lives.",
    "The human genome contains approximately three billion base pairs encoding around twenty thousand protein-coding genes. Advances in DNA sequencing technology have made it possible to read entire genomes quickly and affordably.",
    "Machine learning algorithms can be broadly categorized into supervised, unsupervised, and semi-supervised learning. Each paradigm makes different assumptions about the availability and structure of training data.",
    "The Roman Empire at its peak controlled territories stretching from Britain to Mesopotamia. Its legal system, engineering achievements, and administrative structures profoundly influenced Western civilization.",
    "Photosynthesis converts light energy into chemical energy stored in glucose molecules. Chlorophyll in plant cells absorbs red and blue wavelengths of light while reflecting green, giving plants their characteristic color.",
    "Generative adversarial networks consist of a generator and discriminator trained in opposition. The generator learns to produce realistic samples while the discriminator learns to distinguish real from generated data.",
    "The development of the internet has transformed communication, commerce, and access to information. Social media platforms have created new forms of human connection while also raising concerns about privacy and misinformation.",
    "Plate tectonics describes the movement of large sections of Earth's crust over geological time. The collision of tectonic plates creates mountains while their separation forms ocean basins and volcanic islands.",
    "Bayesian statistics provides a framework for updating beliefs in light of new evidence. Prior distributions encode existing knowledge while likelihood functions connect observations to model parameters.",
    "The periodic table organizes chemical elements by their atomic number and electron configuration. Elements in the same group share similar chemical properties due to their identical valence electron structures.",
    "Computer vision systems can now recognize objects, faces, and scenes with superhuman accuracy. Applications range from medical image analysis to autonomous vehicle navigation and surveillance systems.",
    "The philosophy of mind grapples with questions about consciousness, free will, and the nature of mental states. The hard problem of consciousness asks why physical processes give rise to subjective experience.",
    "Evolutionary biology explains the diversity of life through the mechanism of natural selection. Organisms with traits that enhance survival and reproduction pass those traits to their offspring more frequently.",
    "Graph neural networks extend deep learning to graph-structured data such as social networks and molecular structures. Message passing algorithms allow nodes to aggregate information from their local neighborhoods.",
    "The French Revolution dismantled the ancien regime and established principles of liberty, equality, and fraternity. Its ideals spread across Europe and inspired independence movements around the world.",
    "Neuromorphic computing aims to build hardware that mimics the structure and function of biological neural networks. Such systems promise dramatically lower energy consumption compared to conventional processors.",
    "Supply chain management coordinates the flow of goods and services from raw materials to end consumers. Global supply chains have become increasingly complex and vulnerable to disruptions from natural disasters and geopolitical events.",
    "The discovery of penicillin by Alexander Fleming in 1928 marked the beginning of the antibiotic era. This accidental discovery has saved hundreds of millions of lives over the past century.",
    "Attention mechanisms in neural networks allow models to focus on relevant parts of the input when producing each output. This enables the processing of variable-length sequences without fixed-size bottlenecks.",
    "The Arctic and Antarctic ice sheets contain the majority of Earth's fresh water. Their melting due to climate change threatens to raise sea levels significantly over the coming centuries.",
    "Object-oriented programming organizes code around objects that combine data and behavior. Encapsulation, inheritance, and polymorphism are the three fundamental principles of this programming paradigm.",
    "The Silk Road connected ancient civilizations across Asia, the Middle East, and Europe through trade networks. It facilitated not only the exchange of goods but also the spread of ideas, religions, and technologies.",
    "Variational autoencoders learn compressed latent representations of data by optimizing a lower bound on the log likelihood. They enable smooth interpolation in latent space and controlled generation of new samples.",
    "The discovery of DNA's double helix structure by Watson and Crick in 1953 revolutionized biology. This elegant structure explains how genetic information is stored, replicated, and expressed in living cells.",
    "Federated learning enables training machine learning models on distributed data without centralizing sensitive information. This approach preserves privacy while still allowing models to benefit from diverse training examples.",
    "Quantum computing harnesses quantum mechanical phenomena such as superposition and entanglement to perform computations. Quantum algorithms promise exponential speedups for certain problems in cryptography and optimization.",
    "The study of linguistics examines the structure, acquisition, and evolution of human language. Chomsky's universal grammar hypothesis proposes that humans are born with an innate capacity for language learning.",
    "Autonomous vehicles use a combination of cameras, lidar, radar, and machine learning to navigate roads safely. The development of reliable self-driving systems requires solving challenging problems in perception and decision making.",
    "The Enlightenment promoted reason, individualism, and skepticism of traditional authority. Its ideas influenced the American Declaration of Independence and the principles of modern democratic governance.",
    "Protein folding determines the three-dimensional structure of proteins from their amino acid sequences. AlphaFold has achieved remarkable accuracy in predicting protein structures, revolutionizing structural biology.",
    "The field of robotics combines mechanical engineering, electrical engineering, and computer science. Modern robots are increasingly capable of performing complex tasks in unstructured environments alongside humans.",
    "Neural scaling laws describe how model performance improves predictably with increases in model size, dataset size, and compute. These empirical relationships have guided the development of increasingly powerful language models.",
    "The Amazon river carries more water than any other river on Earth, draining an enormous basin across South America. Its basin contains the world's largest tropical rainforest and extraordinary biodiversity.",
    "Gradient descent optimization iteratively adjusts model parameters to minimize a loss function. Variants such as Adam and RMSprop adapt learning rates for individual parameters to accelerate convergence.",
    "The printing press invented by Gutenberg in the fifteenth century democratized access to knowledge. It enabled the rapid spread of ideas that fueled the Renaissance, the Reformation, and the Scientific Revolution.",
    "Sparse transformers reduce computational complexity by limiting attention to a subset of positions. This enables processing of much longer sequences than would be feasible with standard dense attention.",
    "The human digestive system breaks down food into nutrients that can be absorbed into the bloodstream. The gut microbiome plays a crucial role in digestion, immune function, and even mental health.",
    "Knowledge graphs represent information as entities and relationships in a structured format. They power applications such as search engines, recommendation systems, and question answering platforms.",
    "The Cold War shaped global geopolitics for nearly half a century following World War Two. The ideological conflict between the United States and Soviet Union influenced conflicts and political systems worldwide.",
    "Meta-learning or learning to learn trains models to adapt quickly to new tasks with minimal data. Few-shot learning approaches enable models to generalize from just a handful of examples.",
    "The Earth's atmosphere consists primarily of nitrogen and oxygen with trace amounts of other gases. The ozone layer in the stratosphere absorbs harmful ultraviolet radiation from the sun.",
    "Recurrent neural networks have largely been supplanted by transformers for natural language processing tasks. The attention mechanism provides more direct access to long-range dependencies than sequential state updates.",
    "The discovery of gravitational waves by LIGO in 2015 opened a new window on the universe. These ripples in spacetime are produced by cataclysmic events such as merging black holes and neutron stars.",
    "Containerization with Docker and Kubernetes has transformed software deployment and infrastructure management. These technologies enable consistent environments across development, testing, and production systems.",
    "The Byzantine Empire preserved Roman and Greek culture for a thousand years after the fall of Rome. Its artistic traditions and theological debates profoundly influenced both Eastern Orthodox Christianity and Islam.",
    "Word embeddings represent words as dense vectors in a high-dimensional space. Words with similar meanings are mapped to nearby points, capturing semantic relationships through the geometry of the embedding space.",
    "The development of vaccines has been one of the greatest public health achievements in history. Immunization programs have eradicated smallpox and dramatically reduced the incidence of many other infectious diseases.",
    "Causal inference aims to determine cause and effect relationships from observational data. Techniques such as instrumental variables and regression discontinuity designs help researchers draw valid causal conclusions.",
    "The Mongol Empire was the largest contiguous land empire in history, stretching from China to Eastern Europe. Under Genghis Khan and his successors, it facilitated trade and cultural exchange across Eurasia.",
    "Mixture of experts models conditionally activate different subnetworks for different inputs. This approach allows model capacity to scale without proportional increases in computational cost during inference.",
    "The theory of evolution by natural selection was independently conceived by Charles Darwin and Alfred Russel Wallace. Darwin's On the Origin of Species provided extensive evidence for the gradual transformation of species.",
    "Semantic segmentation assigns a class label to every pixel in an image. This dense prediction task requires models to capture both local texture information and global semantic context simultaneously.",
    "The Hellenistic period spread Greek culture across a vast territory following Alexander the Great's conquests. It was a time of remarkable achievements in philosophy, mathematics, astronomy, and medicine.",
    "Continual learning addresses the challenge of learning new tasks without forgetting previously acquired knowledge. Catastrophic forgetting remains a fundamental challenge for neural networks trained sequentially.",
    "The central limit theorem states that the sum of many independent random variables tends toward a normal distribution. This fundamental result underlies much of classical statistical inference and hypothesis testing.",
    "Multimodal learning combines information from different modalities such as text, images, and audio. Models that integrate multiple sources of information can solve tasks that would be impossible with a single modality.",
    "The Ottoman Empire controlled much of the Middle East, North Africa, and Southeastern Europe for six centuries. Its legal, administrative, and cultural institutions left lasting legacies across a vast region.",
    "Sparse coding represents data as a linear combination of a small number of basis vectors from an overcomplete dictionary. This approach is inspired by the sparse firing patterns observed in biological neurons.",
    "The development of nuclear weapons during the Manhattan Project fundamentally changed international relations. Nuclear deterrence has shaped military strategy and arms control negotiations ever since.",
    "Self-supervised learning extracts supervisory signals from the structure of unlabeled data itself. Contrastive learning and masked prediction are two prominent approaches that have achieved state of the art results.",
    "The circulatory system transports oxygen, nutrients, hormones, and waste products throughout the body. The heart pumps blood through an extensive network of arteries, veins, and capillaries.",
    "Diffusion models generate high-quality images by learning to reverse a gradual noising process. They have achieved remarkable results in image synthesis, surpassing generative adversarial networks on many benchmarks.",
    "The Library of Alexandria was one of the largest and most significant libraries of the ancient world. Its destruction represents an immeasurable loss of ancient knowledge, science, and literature.",
    "Neural architecture search automates the design of neural network architectures using search algorithms. This approach has discovered novel architectures that outperform those designed by human experts.",
    "The greenhouse effect makes Earth habitable by trapping heat from the sun within the atmosphere. However, human activities have intensified this effect, causing global temperatures to rise at an unprecedented rate.",
    "Active learning selects the most informative examples to label, reducing the annotation burden for machine learning. This approach is particularly valuable when labeled data is expensive or time-consuming to obtain.",
    "The Crusades were a series of religious wars sanctioned by the Latin Church during the medieval period. They had profound consequences for relations between Christianity and Islam and shaped European history.",
    "Morphological analysis studies the structure of words and how they are formed from smaller units called morphemes. Understanding morphology is essential for building robust natural language processing systems.",
    "The mathematics of information theory quantifies uncertainty and the capacity of communication channels. Shannon entropy measures the average information content of a probability distribution.",
    "Precision medicine tailors medical treatment to the individual characteristics of each patient. Advances in genomics and machine learning are enabling more personalized approaches to diagnosis and therapy.",
    "The space race between the United States and Soviet Union culminated in the Apollo moon landings. Neil Armstrong's first steps on the lunar surface on July 20, 1969 remain one of humanity's greatest achievements.",
    "Optimal transport theory provides a mathematical framework for comparing probability distributions. It has found applications in machine learning for domain adaptation, generative modeling, and data augmentation.",
    "The feudal system organized medieval European society into a hierarchy of lords and vassals. Land was exchanged for military service and loyalty in a complex web of political and economic relationships.",
    "Capsule networks represent objects as sets of properties including position, orientation, and scale. They aim to preserve spatial relationships between object parts, addressing a key limitation of convolutional networks.",
    "The study of epigenetics examines heritable changes in gene expression that do not involve alterations to the DNA sequence. Environmental factors can modify gene expression patterns that are passed to subsequent generations.",
    "Blockchain technology creates tamper-resistant records through distributed consensus mechanisms. Originally developed for cryptocurrency, it has found applications in supply chain management and digital identity verification.",
    "Transfer learning fine-tunes pretrained models on domain-specific datasets to adapt general representations. This approach dramatically reduces the data and compute required to achieve strong performance on specialized tasks.",
    "The discovery of insulin by Banting and Best in 1921 transformed diabetes from a fatal disease to a manageable condition. This breakthrough has extended and improved the lives of hundreds of millions of people worldwide.",
    "Contrastive learning trains models to produce similar representations for augmented views of the same data. This self-supervised approach has achieved competitive performance with supervised methods on many benchmarks.",
]


# ---------------------------------------------------------------------------
# Core extraction logic
# ---------------------------------------------------------------------------

def extract_stats(model_name: str, texts: list, verbose: bool = True) -> dict:
    """
    Run forward passes on all texts and extract per-layer, per-head
    bias and entropy statistics from the given GPT-2 model.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier, e.g. 'gpt2', 'gpt2-medium'
    texts : list[str]
        List of text sequences to process
    verbose : bool
        Print progress

    Returns
    -------
    dict with keys:
        bias_matrix     : list[list[float]]  shape (n_layers, n_heads)
        entropy_matrix  : list[list[float]]  shape (n_layers, n_heads)
        n_sequences     : int
        model           : str
        top_bias_heads  : list[dict]  top 10 heads by bias
        layer_mean_bias : list[float]
        correlation     : float  Pearson r between bias and entropy
    """
    try:
        from transformers import GPT2Model, GPT2Tokenizer
    except ImportError:
        print("ERROR: transformers not installed. Run: pip install transformers")
        sys.exit(1)

    if verbose:
        print(f"Loading {model_name}...")

    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model     = GPT2Model.from_pretrained(model_name)
    model.eval()

    n_layers   = model.config.n_layer
    n_heads    = model.config.n_head
    head_dim   = model.config.n_embd // n_heads
    D          = model.config.n_embd

    if verbose:
        print(f"Model: {model_name} | Layers: {n_layers} | Heads: {n_heads} | Head dim: {head_dim}")

    bias_acc    = np.zeros((n_layers, n_heads))
    entropy_acc = np.zeros((n_layers, n_heads))
    count       = 0
    skipped     = 0

    for idx, text in enumerate(texts):
        try:
            inputs = tokenizer(
                text, return_tensors='pt',
                truncation=True, max_length=512
            )
            T = inputs['input_ids'].shape[1]

            if T < 20:
                skipped += 1
                continue

            # Hook to capture c_attn output (Q, K, V concatenated)
            V_store = {}
            hooks   = []
            for i, block in enumerate(model.h):
                hooks.append(
                    block.attn.c_attn.register_forward_hook(
                        lambda m, inp, out, li=i: V_store.__setitem__(li, out.detach())
                    )
                )

            with torch.no_grad():
                model(**inputs, return_dict=True)

            for h in hooks:
                h.remove()

            # Compute bias and entropy per head
            for li in range(n_layers):
                c_attn_out = V_store[li][0]           # (T, 3*D)
                Q_full = c_attn_out[:, :D]
                K_full = c_attn_out[:, D:2*D]
                V_full = c_attn_out[:, 2*D:]

                Q_heads = Q_full.reshape(T, n_heads, head_dim).transpose(0, 1)
                K_heads = K_full.reshape(T, n_heads, head_dim).transpose(0, 1)
                V_heads = V_full.reshape(T, n_heads, head_dim).transpose(0, 1)

                for hi in range(n_heads):
                    Q_h = Q_heads[hi]
                    K_h = K_heads[hi]
                    V_h = V_heads[hi]

                    # Causal self-attention
                    scale  = head_dim ** -0.5
                    scores = (Q_h @ K_h.T) * scale
                    mask   = torch.tril(torch.ones(T, T)).bool()
                    scores = scores.masked_fill(~mask, float('-inf'))
                    attn_h = torch.softmax(scores, dim=-1)
                    Y_h    = attn_h @ V_h

                    # Bias: cosine similarity between output and self-value
                    bias_acc[li, hi] += F.cosine_similarity(
                        Y_h, V_h, dim=-1
                    ).mean().item()

                    # Entropy: measure of attention diffuseness
                    entropy_acc[li, hi] += -(
                        attn_h * torch.log(attn_h + 1e-9)
                    ).sum(dim=-1).mean().item()

            count += 1

            if verbose and (idx + 1) % 10 == 0:
                elapsed = time.time() - start_time
                eta     = elapsed / (idx + 1) * (len(texts) - idx - 1)
                print(f"  Processed {idx+1}/{len(texts)} sequences "
                      f"| {count} valid | ETA: {eta:.0f}s")

        except Exception as e:
            if verbose:
                print(f"  Skipped sequence {idx}: {e}")
            skipped += 1
            continue

    if count == 0:
        print("ERROR: No sequences were processed successfully.")
        sys.exit(1)

    bias_matrix    = bias_acc    / count
    entropy_matrix = entropy_acc / count

    # Summary statistics
    flat_bias    = bias_matrix.flatten()
    flat_entropy = entropy_matrix.flatten()
    correlation  = float(np.corrcoef(flat_bias, flat_entropy)[0, 1])
    layer_mean   = bias_matrix.mean(axis=1).tolist()

    # Top 10 heads by bias
    top_indices = np.argsort(flat_bias)[::-1][:10]
    top_heads   = []
    for rank, idx in enumerate(top_indices):
        li, hi = divmod(int(idx), n_heads)
        top_heads.append({
            "rank":    rank + 1,
            "layer":   li,
            "head":    hi,
            "bias":    round(float(flat_bias[idx]), 4),
            "entropy": round(float(flat_entropy[idx]), 4),
        })

    # Anti-copy heads (negative bias)
    anti_copy = []
    for li in range(n_layers):
        for hi in range(n_heads):
            if bias_matrix[li, hi] < 0:
                anti_copy.append({
                    "layer":   li,
                    "head":    hi,
                    "bias":    round(float(bias_matrix[li, hi]), 4),
                    "entropy": round(float(entropy_matrix[li, hi]), 4),
                })

    return {
        "model":           model_name,
        "n_sequences":     count,
        "n_skipped":       skipped,
        "n_layers":        n_layers,
        "n_heads":         n_heads,
        "bias_matrix":     bias_matrix.tolist(),
        "entropy_matrix":  entropy_matrix.tolist(),
        "layer_mean_bias": layer_mean,
        "correlation":     round(correlation, 4),
        "top_bias_heads":  top_heads,
        "anti_copy_heads": anti_copy,
        "summary": {
            "max_bias":      round(float(bias_matrix.max()), 4),
            "min_bias":      round(float(bias_matrix.min()), 4),
            "mean_bias":     round(float(bias_matrix.mean()), 4),
            "max_bias_head": f"L{top_heads[0]['layer']}H{top_heads[0]['head']}",
            "n_anti_copy":   len(anti_copy),
        }
    }


def print_summary(results: dict) -> None:
    """Print a human-readable summary of the results."""
    s = results["summary"]
    print("\n" + "=" * 60)
    print(f"Results for {results['model']}")
    print(f"  Sequences processed : {results['n_sequences']} (skipped: {results['n_skipped']})")
    print(f"  Architecture        : {results['n_layers']} layers × {results['n_heads']} heads")
    print(f"  Bias range          : {s['min_bias']:.4f}  to  {s['max_bias']:.4f}")
    print(f"  Mean bias           : {s['mean_bias']:.4f}")
    print(f"  Most biased head    : {s['max_bias_head']} (bias = {s['max_bias']:.4f})")
    print(f"  Anti-copy heads     : {s['n_anti_copy']} heads with bias < 0")
    print(f"  Bias-entropy corr   : r = {results['correlation']:.4f}")
    print("\n  Layer mean bias:")
    for li, v in enumerate(results["layer_mean_bias"]):
        bar = "█" * int(v * 20)
        print(f"    L{li:2d}: {v:.4f}  {bar}")
    print("\n  Top 5 heads by bias:")
    for h in results["top_bias_heads"][:5]:
        print(f"    #{h['rank']}  L{h['layer']}H{h['head']}  bias={h['bias']:.4f}  entropy={h['entropy']:.4f}")
    if results["anti_copy_heads"]:
        print("\n  Anti-copy heads (bias < 0):")
        for h in results["anti_copy_heads"]:
            print(f"    L{h['layer']}H{h['head']}  bias={h['bias']:.4f}  entropy={h['entropy']:.4f}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract GPT-2 attention similarity bias and entropy statistics."
    )
    parser.add_argument(
        "--model", type=str, default="gpt2",
        help="HuggingFace model name (default: gpt2). "
             "Options: gpt2, gpt2-medium, gpt2-large, gpt2-xl"
    )
    parser.add_argument(
        "--n_sequences", type=int, default=len(TEXTS),
        help=f"Number of sequences to process (default: {len(TEXTS)})"
    )
    parser.add_argument(
        "--output", type=str, default="gpt2_xsa_stats.json",
        help="Output JSON file path (default: gpt2_xsa_stats.json)"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress progress output"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args    = parse_args()
    texts   = TEXTS[:args.n_sequences]
    verbose = not args.quiet

    if verbose:
        print(f"Extracting XSA stats from {args.model}")
        print(f"Sequences : {len(texts)}")
        print(f"Output    : {args.output}")
        print()

    start_time = time.time()

    results = extract_stats(
        model_name=args.model,
        texts=texts,
        verbose=verbose,
    )

    # Save JSON
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    if verbose:
        print_summary(results)
        elapsed = time.time() - start_time
        print(f"\nSaved to {args.output}  ({elapsed:.1f}s total)")
