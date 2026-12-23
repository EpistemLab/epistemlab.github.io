---
title: "Decoder-Only Transformer: Next-Token Prediction (1) - Implementation"
date: 2026-12-16 21:58:00 -0600
categories: [AI, Transformer]
tags: [AI, Transformer, GPT2, Decoder-Only Transformer]
math: true
mermaid: true
---

**Source code:** [GitHub Repository](https://github.com/shyandsy/learn_ai_infra/tree/main/transformer/decode_only_next_token_prediction)

<span style="color:red">Please let me know if you find any mistake, on math, coding, English spelling and grammar, all of them. I will be fix that, and appreciate!!</span>

## Table of Contents

1. [x] Target
2. [x] Model Structure
3. [x] Data Preparation
4. [x] Embedding
5. [x] Norm Layer
6. [x] Causal Self-Attention
7. [x] Feed-Forward Network (FFN)
8. [x] Decoder
9. [x] Transformer
10. [x] Training
11. [x] Limitations & Next Steps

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

It's not that hard to understand Causal Self-Attention.

#### What is the tensor shape from the last section?

It's (B, T, d_model), feel free to review the previous section if you forgot that.

#### Concepts

There are 5 concepts we should know before we start the derivation and coding:

1. $W^Q$ is a learnable parameter matrix of shape (d_model, d_model) used to project the input into Queries.
2. $W^K$ is a learnable parameter matrix of shape (d_model, d_model) used to project the input into Keys.
3. $W^V$ is a learnable parameter matrix of shape (d_model, d_model) used to project the input into Values.
4. n_head: how many attention heads do we have? 8? 12? it depends on how you design the model architecture, no standard answer here.
5. $d_k$: the dimension of each attention head.

The formula to calculate the attention is:
$$
\begin{align}
&\text{Q}=XW^Q \\
&\text{K}=XW^K \\
&\text{V}=XW^V \\
&\text{Attention(X)} = \text{softmax}(\frac{Q*K^T}{\sqrt{d_k}} + \text{Mask}) * V
\end{align}
$$

![Causal Self-attention Structure](/images/causal-self-attention.png)

#### Coding for Causal Self-Attention

I just hand-wrote some python-like pseudocode here to illustrate the mechanism. Please check out the GitHub repo to read the runnable code.

<span style="color: red;">(Most of smart people are not as smart as you think, they just repeat, repeat and repeat again. As Trump famously put it: "Don't ever, ever, ever give up.")</span>

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
```

initialize these learnable parameter tensors

```python
# we have to define these learnable parameter tensors
def __init__(self, T: int, n_head: int, d_model: int, dk: int):
    super(CausalSelfAttention, self).__init__()

    self.n_head = n_head
    self.d_model = d_model
    self.dk = dk

    # initialize wq, wk, wv
    self.wq = nn.Linear(d_model, d_model, bias=False)
    self.wk = nn.Linear(d_model, d_model, bias=False)
    self.wv = nn.Linear(d_model, d_model, bias=False)

    # initialize wo for output projection
    self.wo = nn.Linear(d_model, d_model, bias=False)

    # initialize the mask
    self.register_buffer("mask", torch.tril(torch.ones(T, T, dtype=torch.bool)))
```

Now let us start the forward process

Notice: on training stage, we use B, T. For the inference stage, we will encounter varying sequence length, so we should use real batch and block size here.

```python
"""
input shape: (B, T, d_model)
"""
def forward(self, x):
    # on training stage, we use B, T
    # for the inference stage, use b, t instead
    b, t, _ = x.shape
```

1. Step 1: calculate the Q, K, V
    $$(B, T, d\_model) * (d\_model, d\_model) = (B, T, d\_model)$$

    It broadcasts the operation on each B (batch), it will be much easier to understand as we do 2-dimension matrix multiplication on each batch
    $$(T, d\_model) * (d\_model, d\_model) = (T, d\_model)$$

    ```python
        # step 1: calculate the Q, K, V via nn.Linear (x @ W.T, logically (B, T, d_model) @ (d_model, d_model))
        # (B, T, d_model) * (d_model, d_model) 
        # broadcast on each B (batch)
        # => (B, T, d_model)
        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)
    ```

2. Step 2: Reshape & Transpose
    - 2.a: reshape
    It's worth noting that we can use either reshape or view here, though it's important to understand the difference between these two methods. (please check the manual).

    It's worth to noting that:

    $$d\_model = n\_head * d_k$$

    ```python
        # step 2.a: reshape 
        # notice: d_model = n_head * dk
        # (B, T, d_model) => (B, T, n_head, dk)
        q = q.reshape(b, t, self.n_head, self.dk)
        k = k.reshape(b, t, self.n_head, self.dk)
        v = v.reshape(b, t, self.n_head, self.dk)
    ```

    - 2.b: transpose, shift the T and n_head dimension.
    It can be tricky to wrap your head around how the dimension shift at first. My advice here is simple: sketch it out on paper and code it up on your laptop repeatedly-eventually, it will click.

    ```python
        # step 2.b: transpose
        # switch dim(n_head) and dim(T)
        # (B, T, n_head, dk) => (B, n_head, T, dk)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
    ```

3. Calculate the Attention Score
    It's the really hard part, lots of operation in this simple-looking formula.

    $$Attention Score(X) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}} + Mask)V$$

    We should always keep in mind how the tensor shape changed over each step.

    - step 1: calculate the $\frac{QK^\top}{\sqrt{d_k}}$ with shape $(B, n\_head, T, T)$

        $$
        \begin{aligned}
        & K^{(B, n\_head, T, dk)} \xrightarrow{transpose} K^{\top(B, n\_head, dk, T)} \\
        & Q^{(B, n\_head, T, dk)}K^{\top(B, n\_head, dk, T)} = (QK^\top)^{(B, n\_head, T, T)} \\
        & \frac{(QK^\top)^{(B, n\_head, T, T)}}{\sqrt{d_k}} = (\frac{QK^{\top}}{\sqrt{d_k}})^{(B, n\_head, T, T)}
        \end{aligned}
        $$

        we broadcast the operation over first 2 dimensions B and n_head, so for each head of each batch, the formula should be:

        $$K^{T\times dk} \xrightarrow{\text{transpose}} K^{\top(dk, T)}$$

        ```python
        # code is pretty simple right?
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)
        ```

    - step 2: make a mask, fills with negative infinity for all elements in upper triangle.

        ```python
        # apply the mask on tensor score 
        scores = scores.masked_fill(~self.mask[:t, :t], float("-inf"))
        ```

    - step 3: calculate the attention
        $$Attention Score(X) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}} + Mask)V$$

        - the mask doesn't change the tensor shape
        - The softmax doesn't change the shape of a tensor, it just converts each row into a probability distribution that sums to 1.
        - the last step multiplying by V changes the tensor shape

        $$
        \begin{aligned}
        (\text{softmax}(\frac{QK^T}{\sqrt{d_k}} + Mask))^{(B, n\_head, T, T)}V^{(B, n\_head, T, d_k)} & \\
        \xrightarrow{shape to}\text{Attention}^{(B, n\_head, T, d_k)} & \\
        \end{aligned}
        $$

        ```python
        # code is really simple, right?
        attention = F.softmax(scores, dim=-1) @ v
        ```

    now, the tensor shape is: (B, n\_head, T, d_k)
4. Transpose & Reshape
    transpose to shift the n_head and T dimension

    $$Attention(B, n\_head, T, d_k) \\ \xrightarrow{to} Attention(B, T, n\_head, d_k)$$

    ```python
    attention = attention.transpose(1, 2)
    ```

    then reshape to merge all attention heads:
    $$
    \begin{aligned}
    d\_model = n\_head * d_k & \\
    Attention(B, T, n\_head, d_k) \xrightarrow{to} Attention(B, T, d\_model) & \\
    \end{aligned}
    $$

    ```python
    attention = attention.reshape(b, t, self.d_model)
    ```

5. Output Projection: project the attention to output

    ```python
    output = self.wo(attention)

    return output
    ```

The shape for the output of this section is (B, T, d_model).

### Feed-Forward Network (FFN)

Feed-Forward Network is simple part, I won't give too much detail on it.

The input shape is $X^{(B, T, d\_model)}$

![Feed-Forward Network Structure](/images/feed-forward-network.png)

Coding here

```python
import torch
import torch.nn as nn

class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model: int):
        super(FeedForwardNetwork, self).__init__()

        self.w1 = nn.Linear(d_model, d_model*4, bias=False)
        self.active = nn.GELU()
        self.w2 = nn.Linear(d_model*4, d_model, bias=False)
    
    def forward(self, x):
        h = self.w1(x)
        h = self.active(h)
        h = self.w2(h)

        return h
```

### Decoder

Now we group these parts into decoder

```python
import torch.nn as nn
from self_attention import CausalSelfAttention
from feedforward_network import FeedForwardNetwork

class Decoder(nn.Module):
    def __init__(self, B: int, T: int, d_model: int, n_head: int):
       super(Decoder, self).__init__()
       self.d_model = d_model
       self.n_head = n_head
       
       dk = d_model // n_head
       
       self.attention = CausalSelfAttention(T, n_head, d_model, dk)
       self.ffn = FeedForwardNetwork(d_model)
       self.norm1 = nn.LayerNorm(d_model)
       self.norm2 = nn.LayerNorm(d_model)
       
    def forward(self, x):
        assert(x.ndim == 3)

        h1 = self.norm1(x)

        h1 = self.attention(h1)
        h1 = h1 + x
        
        h2 = self.norm2(h1)
        h2 = self.ffn(h2)
        out = h1 + h2

        return out
```

### Transformer

Now, we have all components for our decode-only transformer

```python
import torch
import torch.nn as nn
from decoder import Decoder
from embed import Embedding

class Transformer(nn.Module):
    def __init__(self, batch_size: int, block_size: int, v: int, d_model: int,
        n_head: int, n_layer: int, device: str):
        super(Transformer, self).__init__()

        assert(d_model % n_head == 0)

        self.B = batch_size
        self.T = block_size
        self.V = v
        self.D_MODEL = d_model
        self.N_HEAD = n_head
        self.N_LAYER = n_layer
        self.device = device

        self.embed = Embedding(self.B, self.T, self.V, d_model)
        self.decoders = nn.ModuleList([
            Decoder(self.B, self.T, self.D_MODEL, self.N_HEAD)
            for _ in range(n_layer)
        ])

        self.ln_f = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(d_model, self.V, bias=False)

    def forward(self, x):
        assert(x.ndim == 2)
        assert(x.dtype == torch.long)

        h = self.embed(x)

        # result: (B, T, d_model)
        for decoder in self.decoders:
            h = decoder(h)

        # ln_f
        h = self.ln_f(h)

        # (B, T, d_model) -> (B, T, V)
        h = self.lm_head(h)

        return h
```

### Training

```shell
cd transformer/decode_only_next_token_prediction
uv run main.py
......
......
step 7700/7840 ( 98.2%) | loss: 0.1553 | 10-step: 1.04s | elapsed: 810.7s | eta: 14.6s
step 7710/7840 ( 98.4%) | loss: 0.1613 | 10-step: 1.05s | elapsed: 811.8s | eta: 13.6s
step 7720/7840 ( 98.5%) | loss: 0.1572 | 10-step: 1.05s | elapsed: 812.8s | eta: 12.5s
step 7730/7840 ( 98.6%) | loss: 0.1536 | 10-step: 1.04s | elapsed: 813.9s | eta: 11.5s
step 7740/7840 ( 98.7%) | loss: 0.1503 | 10-step: 1.04s | elapsed: 814.9s | eta: 10.4s
step 7750/7840 ( 98.9%) | loss: 0.1498 | 10-step: 1.04s | elapsed: 816.0s | eta: 9.4s
step 7760/7840 ( 99.0%) | loss: 0.1535 | 10-step: 1.05s | elapsed: 817.0s | eta: 8.3s
step 7770/7840 ( 99.1%) | loss: 0.1503 | 10-step: 1.05s | elapsed: 818.1s | eta: 7.3s
step 7780/7840 ( 99.2%) | loss: 0.1464 | 10-step: 1.04s | elapsed: 819.1s | eta: 6.2s
step 7790/7840 ( 99.4%) | loss: 0.1520 | 10-step: 1.04s | elapsed: 820.1s | eta: 5.2s
step 7800/7840 ( 99.5%) | loss: 0.1542 | 10-step: 1.04s | elapsed: 821.2s | eta: 4.1s
step 7810/7840 ( 99.6%) | loss: 0.1471 | 10-step: 1.05s | elapsed: 822.2s | eta: 3.1s
step 7820/7840 ( 99.8%) | loss: 0.1472 | 10-step: 1.05s | elapsed: 823.3s | eta: 2.0s
step 7830/7840 ( 99.9%) | loss: 0.1561 | 10-step: 1.04s | elapsed: 824.3s | eta: 0.9s
Saved ckpt.pt
Total training time 825.43s
Detailed Breakdown: 
        data_loading:           3.52(0.43%)
        forward:                296.05(35.87%)
        loss_computation:       3.23(0.39%)
        backward:               503.94(61.05%)
        weight_updates:         16.05(1.94%)
        others:                 2.64 (0.32%)
```

### Limitations & Next Steps

- **Current baseline limits:** No KV cache, no AMP/`torch.compile`, and a small character-level corpus (the ~0.15 loss indicates heavy memorization/overfitting).
- **Reproducible code:** See the [GitHub repository](https://github.com/shyandsy/learn_ai_infra/tree/main/transformer/decode_only_next_token_prediction) for the runnable training script.
- **Up next (Part 2):** Profile the `forward` and `backward` breakdown to isolate hot kernels and memory-bandwidth bottlenecks (following the `nsys`/`ncu` workflow).
- 
## References

[^1]: Alammar, J. (2019). The Illustrated GPT-2 (Visualizing Transformer Language Models). *jalammar.github.io*. <https://jalammar.github.io/illustrated-gpt2/>
[^2]: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, Ł., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 5998–6008. <https://arxiv.org/abs/1706.03762>
[^3]: Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer Normalization. *arXiv preprint arXiv:1607.06450*. <https://arxiv.org/pdf/1607.06450>
[^4]: Ioffe, S., & Szegedy, C. (2015). *Batch normalization: Accelerating deep network training by reducing internal covariate shift*. arXiv. <https://arxiv.org/abs/1502.03167>
