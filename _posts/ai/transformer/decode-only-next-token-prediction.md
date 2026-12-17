---
title: "Decoder-Only Transfomer: Next-Token Prediction (1) - Implementation"
date: 2026-12-16 21:58:00 -0600
categories: [AI, Transformer]
tags: [AI, Transformer, GPT2, Decoder-Only Transformer]
math: true
---

**Source code:** [GitHub Repository](https://github.com/shyandsy/learn_ai_infra/tree/main/transformer/decode_only_next_token_prediction)

## Table of Contents

1. [x] Target
2. [x] Model Structure
3. [x] Data Preparation
4. [ ] Embedding
5. [ ] Norm Layer
6. [ ] Causal Self-Attention
7. [ ] Feed-Forward Network (FFN)
8. [ ] Decoder
9. [ ] LM Head
10. [ ] Training
11. [ ] Validation

## Contents

### Target

We want to train a model to predict the next token by building a decoder-only transformer model.

We can treat the entire raw text data as string S and use random S[i:i+T] as the input X and use S[i+1:i+T+1] as the target Y.

For example, we find the sentence from the movie named John Wick:

```text
Somebody, please! get this man a gun!
```

suppose i=0, T(block_size=18), then

```text
• X: "Somebody, please! "
• Y: "omebody, please! g"
```

This enables the model to generate coherent text after the training on batches of data.

### Model Structure

Input X (B, T) -> Logits (B, T, V)

- B represents the BATCH_SIZE
- T represents the BLOCK_SIZE
- V represents the vocabulary size

![model structure](/images/decoder-only-transformer-structure.png)

### Data Preparation

We want to build a batches of X-Y pairs for the training and validation.

**Text Data from Shakespeare:** [](https://github.com/shyandsy/learn_ai_infra/blob/main/transformer/decode_only_next_token_prediction/input.txt)

please check the prepare.py and textdataset.py in github repo.

#### Step 1: build the X-Y pairs from a give string text

We want to build X-Y pairs from a give string with
    X[i : i+T] Y[i+1 : i+1+T]

for example, a give string "Somebody, please! get this man a gun!" with T=8

```text
i=0 X = "Somebody"  Y = "omebody,"
i=1 X = "omebody,"  Y = "mebody, "
i=2 X = "mebody, "  Y = "ebody, p"
......
i=28 X = "an a gun"  Y = "n a gun!"
```

Now we can calculate how much pairs of X-Y we could get from give string?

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
        # calculate the size of dataset (formular proof shows above)
        self.size = len(text_token_ids) - T

        self.xys = [
            [
                torch.tensor(self.text_token_ids[i : i+T], dtype=torch.long),
                torch.tensor(self.text_token_ids[i+1 : i+1+T], dtype=torch.long)
            ]
            for i in range(self.size)
        ]

    def __getitem__(self, idx: int):
        xy = self.xys[idx]
        return xy[0], xy[1]
        
    def __len__(self):
        return self.size
```

#### Step 2: split the input text file to training and validation set

we use the ratio=0.9

suppose length of the text is L, then the length of training set is int(0.9*L) and the rest part is the validation set with length L - int(0.9*L)

```python
# ratio of training set
TRAINING_RATIO = 0.9

# read the text file
try:
    with open(filename) as f:
        text = f.read()
except FileNotError as err:
    raise ("file not found", err)

# vocabulary
vocabulary = list(set(text))

# map from token to token id
token_to_id = {token: id for id, token in enumerate(text)}

# convert text to token id list
token_ids = [token_to_id[token] for token in text]

position = int(TRAINING_RATIO * len(text))

training_set = text[:position]
validation = text[position:]
```

### Embedding

The Embedding block contains two part, WTE(Word Token Embedding) and WPE(Word Position Embedding).

```shell
T: block size
d_model: dimension of the vector to present token and position
```

The WTE is a learnable parameter matrix with shape (V, d_model). Each row index corresponds to a token id, and the row itself is the embedding vector for that token.

The WPE is a learnable parameter matrix with shape (T, d_model). Each row index correspond to a position of the vector (with dimension d_model) and the row itself is the embedding vector for that position.

#### Step 1 WTE: Convert each token to a embedding vector

The shape of input data is (B=batch_size, T=block_size), and each cell of this matrix is a token id.

We want to replace each token id with a embedding vector, so the shape will become (B, T, d_model)

```shell
embedding_token = wte(X) # (B, T, d_model)
```

#### Step 2 WPE: + the position embedding vector

1. first, we need a array to represent the position list, [0, 1, ...... d_model-1]
2. we need get vectors for each pisition from WPE
3. add the position vectors to the embed_token from last step

```python
positions = torch.arange(0, d_model, dtype=torch.long)
embedding_position = wpe(X) # shape (T, d_model)

# broadcast on each batch (B, T, d_model) + (T, d_model) => (B, T, d_model)
output = embedding_token + embedding_position
```

#### Coding

```python
import torch.nn as nn
import torch

class Embedding(nn.Module)

```

### Norm Layer

### Causal Self-Attention

### Feed-Forward Network (FFN)

### Decoder

### LM Head

### Training

### Validation

## References

> [^1]: Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, Ł., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems (NeurIPS), 30, 5998–6008. [https://arxiv.org](https://arxiv.org)