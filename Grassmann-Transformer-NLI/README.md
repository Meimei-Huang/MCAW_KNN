# GrassmannNLI: PyTorch Implementation of Grassmann Manifold learning for Sequence Modeling

> **Disclaimer**: This repository contains an unofficial PyTorch implementation of the paper **"Attention Is Not What You Need: Grassmann Flows as an Attention-Free Alternative for Sequence Modeling"**. This implementation is not affiliated with the original authors.

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Training](#-training)
- [Results](#-results)
- [Algorithm Flowchart](#-algorithm-flowchart)
- [Detailed Explanation](#-detailed-explanation)
- [Citation](#-citation)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)
- [Disclaimer](#-disclaimer)
- [Contributing](#-contributing)
- [Contact](#-contact)

## ⭐ Overview

This repository provides a **complete PyTorch implementation** of the Grassmann flow-based architecture proposed in the paper _"Attention Is Not What You Need: Grassmann Flows as an Attention-Free Alternative for Sequence Modeling"_. The paper introduces a novel attention-free sequence modeling approach that replaces standard self-attention with geometric flows on Grassmann manifolds.

### Key Contributions of the Original Paper

- **Attention-Free Design**: Completely eliminates the need for quadratic self-attention mechanisms
- **Geometric Foundations**: Uses Grassmann manifold representations to model sequence relationships
- **Linear Complexity**: Achieves O(Ld²) complexity compared to O(L²d) for standard attention
- **Theoretical Interpretability**: Provides a mathematically well-founded alternative to black-box attention
- **Competitive Performance**: Demonstrates comparable performance to Transformer baselines on standard benchmarks

### Our Implementation

This codebase provides:

- ✅ Complete implementation of Causal Grassmann Mixing layers
- ✅ Plücker embedding for Grassmann manifold representation
- ✅ Language modeling (Wikitext-2) and NLI (SNLI) training pipelines
- ✅ Local dataset loading support
- ✅ Gradient checking and debugging utilities
- ✅ Modular, well-documented code following PyTorch best practices

## 🏗️ Architecture

### Core Components

The Grassmann architecture replaces standard self-attention with the following components:

1. **Linear Reduction Layer**: Projects high-dimensional token representations to lower-dimensional space
2. **Multi-Scale Causal Pairing**: Forms pairs between tokens at different relative positions
3. **Plücker Embedding**: Encodes 2D subspaces on Grassmann manifolds
4. **Grassmann Feature Aggregation**: Combines multi-scale geometric features
5. **Gated Fusion**: Integrates geometric information with original representations

### Mathematical Formulation

For a pair of vectors $u, v \in \mathbb{R}^r$, the Grassmann manifold $Gr(2, r)$ represents the 2D subspace they span. The Plücker coordinates are computed as:

$$
p_{ij} = u_i v_j - u_j v_i \quad \text{for} \quad 1 \leq i < j \leq r
$$

These $\binom{r}{2}$ coordinates uniquely represent the subspace and are used as features in the model.

## 🔧 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (optional, for faster training)
- 8GB+ RAM for training

### Installation Steps

1. Clone the repository:

```bash
git clone https://github.com/yourusername/MCAW-KNN.git
cd Grassmann-Transformer-NLI
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

### Using Conda (Recommended)

1. Create and activate conda environment
   conda create -n grassmann python=3.9 -y
   conda activate grassmann

2. Install PyTorch (choose appropriate version for your system)
   conda install pytorch torchvision torchaudio cpuonly -c pytorch -y # CPU version
   or for CUDA 11.7:
   conda install pytorch torchvision torchaudio pytorch-cuda=11.7 -c pytorch -c nvidia

3. Install additional dependencies
   conda install conda-forge::datasets
   conda install conda-forge::transformers
   conda install conda-forge::numpy
   conda install conda-forge::pandas
   conda install conda-forge::tqdm

### Data Preparation

The wikitext-2-raw-v1 dataset has been provided in ./data or you can also download it in the following way:

1. Download the Wikitext-2 dataset from the official Hugging Face datasets hub
2. Extract the files to a local directory (e.g.,  D:/Downloads/wikitext-2-raw-v1/ )
3. Ensure the directory contains:
    train-00000-of-00001.parquet  or  wiki.train.raw 
    validation-00000-of-00001.parquet  or  wiki.valid.raw 
    test-00000-of-00001.parquet  or  wiki.test.raw 

## Quick Start

```python
import torch
from grassmann_model import GrassmannLM, PluckerEmbedding

# Initialize a Grassmann language model
model = GrassmannLM(
    vocab_size=30522,
    d_model=128,           # Reduced for memory efficiency
    n_layers=4,            # Reduced number of layers
    r=16,                  # Dimension for Grassmann encoding
    d_ff=512,              # Feed-forward dimension
    max_seq_len=128,
    n_heads=2,             # Number of attention heads
    windows=[1, 2, 4, 8],  # Multi-scale window sizes
    dropout=0.1
)

# Test the Plücker embedding module
plucker = PluckerEmbedding(r=16)
u = torch.randn(4, 128, 16)  # [batch, seq_len, r]
v = torch.randn(4, 128, 16)
p = plucker(u, v)
print(f"Plücker embedding output shape: {p.shape}")  # [4, 128, 120]

# Perform a forward pass
input_ids = torch.randint(0, 30522, (4, 128))
logits = model(input_ids)
print(f"Model output shape: {logits.shape}")  # [4, 128, 30522]
```

## 🔨 Training

### Model Architecture

1. Plücker Embedding
   Computes Plücker coordinates for pairs of vectors
   Maps 2D subspaces to Grassmann manifold points
   Output dimension:  r \* (r-1) / 2  where  r  is the reduced dimension

2. Causal Grassmann Mixing Layer
   Linear Reduction: Projects from  d_model  to  r × n_heads  dimensions
   Multi-scale Pairing: Forms causal pairs at various offsets  [1, 2, 4, 8, 12, 16] 
   Geometric Encoding: Computes Plücker coordinates for each pair
   Feature Aggregation: Projects back to  d_model  and gates with original input

### Training Configuration

For the demonstration model (reduced for memory efficiency):

```python
# Model hyperparameters
d_model = 128      # Model dimension (reduced from 256 in paper)
n_layers = 4       # Number of layers (reduced from 6 in paper)
r = 16             # Reduced dimension for Grassmann encoding
d_ff = 512         # Feed-forward dimension
n_heads = 2        # Number of parallel heads
windows = [1, 2, 4, 8]  # Multi-scale windows
vocab_size = 30522 # Vocabulary size

# Training hyperparameters
batch_size = 8     # Reduced for memory efficiency
learning_rate = 1e-4
epochs = 3         # Reduced for demonstration
block_size = 128   # Sequence length
```

### Training Process

```python
# 1. Data loading
data = load_wikitext_raw(data_dir)  # Load from local files
train_dataset = TextDataset(data['train'], tokenizer, block_size=128)

# 2. Model initialization
model = GrassmannLM(vocab_size, d_model, n_layers, r, d_ff,
                    max_seq_len=block_size, n_heads=n_heads,
                    windows=windows)

# 3. Training loop
for epoch in range(epochs):
    model.train()
    for batch in train_loader:
        optimizer.zero_grad()
        logits = model(input_ids)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    # 4. Validation
    model.eval()
    # Compute validation perplexity
    val_ppl = evaluate(model, val_loader)

    # 5. Save best model
    if val_ppl < best_val_ppl:
        torch.save(model.state_dict(), 'best_grassmann_lm.pth')
```

## 📑 Results

Our implementation was tested on the Wikitext-2 dataset using a reduced model configuration due to computational constraints. Here are the key results:

### Model Statistics

Model Parameters: 8,964,154
Training Samples: 16,029 batches
Validation Samples: 1,669 batches  
Test Samples: 1,883 batches
Device: CPU (due to GPU memory constraints)

### Training Progress

The model was trained for 3 epochs with the following results:

| Epoch | Train PPL | Val PPL | Status             |
| ----- | --------- | ------- | ------------------ |
| 1     | 897.22    | 516.70  | ✓ Best model saved |
| 2     | 423.37    | 423.36  | ✓ Best model saved |
| 3     | 356.57    | 402.59  | ✓ Best model saved |

### Final Results

Best Validation Perplexity: 402.59
Test Perplexity: 412.97
Training Time: ~1.5 hours (3 epochs)

### Performance Analysis

1. Training Dynamics

First Epoch: High initial perplexity (897.22) due to random initialization
Second Epoch: Significant improvement (423.37), showing effective learning
Third Epoch: Continued improvement in training perplexity (356.57), but validation perplexity slightly increased (402.59), indicating potential overfitting

2. Comparison with Paper Results

| Metric         | Paper (Full Model) | Our Implementation (Reduced) |
| -------------- | ------------------ | ---------------------------- |
| Model Size     | 13.0M parameters   | 9.0M parameters              |
| Validation PPL | 275.7-282.3        | 402.59                       |
| Test PPL       | -                  | 412.97                       |
| Training Time  | Not specified      | ~1.5 hours (3 epochs)        |

Note: Our implementation uses a reduced model (4 layers instead of 6, smaller dimensions) to accommodate memory constraints, which explains the performance gap.

### Complexity Analysis

| Operation                     | Time Complexity     | Space Complexity    | Notes                            |
| ----------------------------- | ------------------- | ------------------- | -------------------------------- |
| **Self-Attention (Standard)** | O(L²d)              | O(L² + Ld)          | Quadratic in sequence length     |
| **Grassmann Mixing**          | **O(Ld²)**          | **O(Ld + d²)**      | **Linear in sequence length**    |
| **Plücker Computation**       | O(Lr²)              | O(Lr²)              | Where r << d (e.g., r=32, d=256) |
| **Multi-window Processing**   | O(L·\|windows\|·r²) | O(L·\|windows\|·r²) | Parallelizable across windows    |

### Key Observations

**Implementation Correctness**: The Plücker embedding module passes all tests, confirming correct geometric computation.
**Training Stability**: The model trains stably without numerical issues, demonstrating the robustness of Grassmann flow computations.
**Memory Efficiency**: Despite using CPU, the model trains at reasonable speed (1.3 iterations/second).
**Learning Capacity**: The model shows clear learning signals, with perplexity dropping significantly from epoch 1 to 2.

## File Strcuture

```
├── grassmann_model.py                 # Main implementation file containing all model classes and training logic
├── requirements.txt                   # Python dependencies
├── README.md                          # This documentation file
├── best_grassmann_lm.pth              # Saved model checkpoint (generated after training)
└── data/                              # Optional: Directory for dataset storage
    └── wikitext-2-raw-v1/             # Wikitext-2 dataset directory
        ├── train-00000-of-00001.parquet
        ├── validation-00000-of-00001.parquet
        └── test-00000-of-00001.parquet
```

## Algorithm Flowchart

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           GrassmannNLI Algorithm Flow                       │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. INPUT: Token IDs Sequence [batch_size × seq_len]                         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. EMBEDDING LAYER                                                          │
│    ├── Token Embedding: Convert IDs to vectors                              │
│    └── Position Encoding: Add positional information                        │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                     GRASSMANN BLOCK (Repeat N times)                        │
├─────────────────────────────────────────────────────────────────────────────┤
│ 3. CAUSAL GRASSMANN MIXING LAYER                                            │
│    ├── Linear Reduction: d_model → r × n_heads                              │
│    ├── Multi-scale Pairing: For Δ in [1,2,4,8,12,16]                        │
│    │   ├── Pair vectors: (z_t, z_{t+Δ})                                     │
│    │   ├── Compute Plücker coordinates: p_ij = u_i*v_j - u_j*v_i            │
│    │   └── Pad and align sequences                                          │
│    ├── Feature Aggregation: Concatenate all window features                 │
│    ├── Linear Projection: Back to d_model dimension                         │
│    ├── Gated Fusion: sigmoid(gate) × features + (1-sigmoid(gate)) × input   │
│    └── LayerNorm + Residual Connection                                      │
│                                                                             │
│ 4. FEED FORWARD NETWORK                                                     │
│    ├── Linear: d_model → d_ff                                               │
│    ├── GELU Activation                                                      │
│    ├── Dropout                                                              │
│    ├── Linear: d_ff → d_model                                               │
│    └── LayerNorm + Residual Connection                                      │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 5. FINAL LAYER NORMALIZATION                                                │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 6. LANGUAGE MODEL HEAD                                                      │
│    └── Linear: d_model → vocab_size                                         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 7. OUTPUT: Logits for next token prediction [batch_size × seq_len × vocab]  │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 8. LOSS COMPUTATION                                                         │
│    └── Cross-entropy loss between predictions and target tokens             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Detailed Explanation

### 1. **Self-Attention (Standard Transformer)**

- **Time Complexity**: O(L²d) - Scales quadratically with sequence length L
- **Space Complexity**: O(L² + Ld) - Requires storing L×L attention matrix
- **Explanation**: Each token attends to all other tokens, creating L×L attention weights

### 2. **Grassmann Mixing (Our Approach)**

- **Time Complexity**: O(Ld²) - Scales linearly with sequence length L
- **Space Complexity**: O(Ld + d²) - No L×L attention matrix needed
- **Explanation**: Processes tokens locally using geometric operations

### 3. **Plücker Computation**

- **Time Complexity**: O(Lr²) - Where r is reduced dimension (r << d)
- **Space Complexity**: O(Lr²) - Stores Plücker coordinates for each position
- **Explanation**: Computes Grassmann manifold coordinates for vector pairs

### 4. **Multi-window Processing**

- **Time Complexity**: O(L·\|windows\|·r²) - Scales with number of windows
- **Space Complexity**: O(L·\|windows\|·r²) - Stores features for each window
- **Explanation**: Parallel processing across different window sizes

## Citation

If you use this code or find it helpful in your research, please cite the original paper and this implementation:

```bibtex
@article{grassmann2024,
  title={Attention Is Not What You Need: Grassmann Flows as an Attention-Free Alternative for Sequence Modeling},
  author={Zhang Chong},
  journal={arXiv preprint},
  year={2025},
  url={https://arxiv.org/pdf/2512.19428}
}
```

```bibtex
@software{grassmann_nli_implementation,
  title={GrassmannNLI: A PyTorch Implementation of Grassmann Manifold Learning for Sequence Modeling},
  author={Yuying Huang},
  year={2026},
  publisher={https://github.com/HuangSummer-95/MCAW_KNN/tree/main}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

We thank the authors of the original paper for their innovative work on Grassmann flows. This implementation is intended for educational and research purposes to help the community understand and experiment with attention-free sequence modeling approaches.

## Disclaimer

This is an unofficial implementation. The authors of this implementation are not affiliated with the original paper's authors. Results may vary from the original paper due to the simplifications and modifications described above.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## Contact

For questions or feedback, please open an issue on GitHub.
