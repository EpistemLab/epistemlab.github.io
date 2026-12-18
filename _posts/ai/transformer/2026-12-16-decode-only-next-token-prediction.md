---
title: "Decoder-Only Transformer: Next-Token Prediction (1) - Implementation"
date: 2026-12-16 21:58:00 -0600
categories: [AI, Transformer]
tags: [AI, Transformer, GPT2, Decoder-Only Transformer]
math: true
mermaid: true
---

**Source code:** [GitHub Repository](https://github.com/shyandsy/learn_ai_infra/tree/main/transformer/decode_only_next_token_prediction)

## Table of Contents

1. [x] Target
2. [x] Model Structure
3. [x] Data Preparation
4. [x] Embedding
5. [x] Norm Layer
6. [ ] Causal Self-Attention
7. [ ] Feed-Forward Network (FFN)
8. [ ] Decoder
9. [ ] LM Head
10. [ ] Training
11. [ ] Validation

## Contents

### Target

We want to train a model to predict the next token by building a decoder-only transformer model.

We can treat the entire raw text data as string S, then use a random slice S[i:i+T] as the input X and use S[i+1:i+T+1] as the target Y.

For example, here's a line from the movie John Wick:

```text
Somebody, please! get this man a gun!
```

suppose i=0, T(block_size=18), then

```text
• X: "Somebody, please! "
• Y: "omebody, please! g"
```

This enables the model to generate coherent text after training on batches of data.

### Model Structure

It is a decoder-only Transformer[^1], a variant of the Transformer architecture[^2].

Input X (B, T) -> Logits (B, T, V)

- B represents the BATCH_SIZE
- T represents the BLOCK_SIZE
- V represents the vocabulary size

![model structure](/images/decoder-only-transformer-structure.png)

### Data Preparation

We want to build batches of X-Y pairs for training and validation.

**Text Data from Shakespeare:** [Shakespeare](https://github.com/shyandsy/learn_ai_infra/blob/main/transformer/decode_only_next_token_prediction/input.txt)

please check the prepare.py and textdataset.py in the GitHub repo.

#### Step 1: build the X-Y pairs from a given string text

We want to build X-Y pairs from a given string with
    X[i : i+T] Y[i+1 : i+1+T]

for example, string "Somebody, please! get this man a gun!" with T=8

```text
i=0 X = "Somebody"  Y = "omebody,"
i=1 X = "omebody,"  Y = "mebody, "
i=2 X = "mebody, "  Y = "ebody, p"
......
i=28 X = "an a gun"  Y = "n a gun!"
```

Now we can calculate how many pairs of X-Y we can get from a given string.

suppose for the X-Y pair on any position i is X[i : i+T] Y[i+1 : i+1+T], then we know that
$$
\begin{aligned}
&\text{For the last valid position } i \ (\text{last\_valid\_position}): \\
&(\text{last\_valid\_position} + 1 + T) - 1 &= \text{len}(\text{text}) - 1 \\
&\text{last\_valid\_position} &= \text{len}(\text{text}) - T - 1 \\
\end{aligned}
$$

So, the size of the dataset = last_valid_position + 1 = len(text) - T

Now, we can build a Dataset subclass to process it

```python
import torch
from torch.utils.data import Dataset

"""
text: the given text
T: the block size
"""
class TextDataset(Dataset):
    def __init__(self, text_token_ids: list[int], T: int):
        # calculate the size of dataset (formula derived above)
        self.size = len(text_token_ids) - T

        self.xys = [
            [
                torch.tensor(text_token_ids[i : i+T], dtype=torch.long),
                torch.tensor(text_token_ids[i+1 : i+1+T], dtype=torch.long)
            ]
            for i in range(self.size)
        ]

    def __getitem__(self, idx: int):
        xy = self.xys[idx]
        return xy[0], xy[1]
        
    def __len__(self):
        return self.size
```

#### Step 2: split the input text file into training and validation sets

we use the ratio=0.9

suppose length of the text is L, then the length of training set is int(0.9*L) and the rest is the validation set with length L - int(0.9*L)

```python
# ratio of training set
TRAINING_RATIO = 0.9

# read the text file
try:
    with open(filename) as f:
        text = f.read()
except FileNotFoundError as err:
    raise FileNotFoundError("file not found") from err

# vocabulary
vocabulary = list(set(text))
vocabulary.sort()

# map from token to token id
token_to_id = {token: id for id, token in enumerate(vocabulary)}

# convert text to token id list
token_ids = [token_to_id[token] for token in text]

position = int(TRAINING_RATIO * len(text))

training_set = token_ids[:position]
validation = token_ids[position:]
```

### Embedding

The Embedding block contains two parts, WTE(Word Token Embedding) and WPE(Word Position Embedding).

```python
T: block size
d_model: dimension of the vector to represent a token and a position
```

The WTE is a learnable parameter matrix with shape (V, d_model). Each row index corresponds to a token id, and the row itself is the embedding vector for that token.

The WPE is a learnable parameter matrix with shape (T, d_model). Each row index corresponds to a position in the sequence and the row itself is the embedding vector for that position.

#### Step 1 WTE: Convert each token to an embedding vector

The shape of input data is (B=batch_size, T=block_size), and each cell of this matrix is a token id.

We want to replace each token id with an embedding vector, so the shape will become (B, T, d_model)

```python
wte = nn.Embedding(V, d_model)

....

embedding_token = wte(X) # (B, T, d_model)
```

#### Step 2 WPE: + the position embedding vector

1. first, we need an array to represent the position list, [0, 1, ...... T-1]
2. we need to get a vector for each position from WPE
3. add the position vectors to the embed_token from last step

```python
wpe = nn.Embedding(T, d_model)

....

positions = torch.arange(0, T, dtype=torch.long)

# shape (T, d_model)
embedding_position = wpe(positions)

# broadcast on each batch (B, T, d_model) + (T, d_model) => (B, T, d_model)
output = embedding_token + embedding_position
```

#### Coding

```python
import torch.nn as nn
import torch

class Embedding(nn.Module):
    def __init__(self, B: int, T: int, V: int, d_model: int):
        super(Embedding, self).__init__()

        self.B = B
        self.T = T

        self.wte = nn.Embedding(V, d_model)
        self.wpe = nn.Embedding(T, d_model)
        self.register_buffer("positions", torch.arange(0, T, dtype=torch.long))
    
    def forward(self, x):
        # it will be different on infer stage for the block size
        t = x.shape[1]
        # assign corresponding vector for each token id
        # (B, t) => (B, t, d_model)
        embed_token = self.wte(x)

        # fetch corresponding position vector for each position
        embed_position = self.wpe(self.positions[:t])

        # broadcast for (B, t, d_model) + (t, d_model)
        # result with shape (B, t, d_model)
        out = embed_token + embed_position
        
        return out
```

### Norm Layer

Keep one shape invariant in mind: Both the input and output shape of NormLayer are `(B, T, d_model)`

```mermaid
flowchart TD
    A["In\nX(B, T, d_model)"] --> B["NormOut(B,T,d_model)"]
```

What Is the Norm Layer?

Layer Normalization (Ba et al., 2016) [^3] was introduced to fix two practical limits of BatchNorm [^4]:

1. its behavior depends on the mini-batch size, and it differs between training and inference.
2. it's not straightforward to apply to recurrent neural networks (RNNs).

How it works?

1. compute the mean and standard deviation (std). Reduce independently along d_model for each vector $X[b, t, :] = [x_0, x_1, ....x_{d_model-1}]$

    $$
    \begin{aligned}
    \mu^l = \frac{1}{H}\sum_{i=1}^{H}a_i^l\\
    \sigma^l = \sqrt{\frac{1}{H}\sum_{i=1}^{H}{(a_i^l-\mu^l)^2}}\\
    \end{aligned}
    $$

    ```python
    # (B, T, 1)
    mean = x.mean(dim=-1, keepdim=True)
    # (B, T, 1)
    var = x.var(dim=-1, keepdim=True, unbiased=False)  
    # (B, T, 1)
    std = torch.sqrt(var + eps)     
    ```

    just a heads up on unbiased=False:
    $$\text{unbiased=False:} \quad \sigma^2 = \frac{1}{N}\sum_{i=1}^{N}(x_i - \mu)^2$$
    $$\text{unbiased=True:} \quad s^2 = \frac{1}{N-1}\sum_{i=1}^{N}(x_i - \mu)^2$$
2. standardize
    $$\hat{x}_{b,t,i} = \frac{x_{b,t,i} - \mu_{b,t}}{\sqrt{\sigma^2_{b,t} + \epsilon}}$$
    x: (B, T, d_model)

    ```text
    mean: (B, T, 1)
    std: (B, T, 1) eps to avoid division-by-zero error, 1e-5
    x_hat: (B, T, d_model) broadcast keeps the shape
    ```

3. linear affine transformation
    $$y_{b,t,i} = \gamma_i \cdot \hat{x}_{b,t,i} + \beta_i$$

    gamma: (PyTorch weight): shape (d_model,), initialized with 1s

    beta: (PyTorch bias): shape (d_model,), initialized with 0s

    y: (B, T, d_model) gamma and beta broadcast across (B, T)

It is really simple in PyTorch

```python
self.ln_f = nn.LayerNorm(d_model)

...

h = self.ln_f(h)
```

### Causal Self-Attention

### Feed-Forward Network (FFN)

### Decoder

### LM Head

### Training

### Validation

## References

[^1]: Alammar, J. (2019). The Illustrated GPT-2 (Visualizing Transformer Language Models). *jalammar.github.io*. <https://jalammar.github.io/illustrated-gpt2/>
[^2]: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, Ł., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 5998–6008. <https://arxiv.org/abs/1706.03762>
[^3]: Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer Normalization. *arXiv preprint arXiv:1607.06450*. <https://arxiv.org/pdf/1607.06450>
[^4] Ioffe, S., & Szegedy, C. (2015). *Batch normalization: Accelerating deep network training by reducing internal covariate shift*. arXiv. <https://arxiv.org/abs/1502.03167>
