# 大模型应用开发工程师核心代码学习手册

> 目标：面向互联网大厂大模型应用开发工程师面试，覆盖 Transformer 基础、RAG 工程、Agent、LLM 推理优化、模型微调、Prompt、评测与安全、系统设计与工程化、多模态应用、LeetCode 与 AI Coding。  
> 原则：**应用开发岗优先考工程落地、链路设计、质量与成本；真实现场编码高频仍是 LeetCode、工程题和 AI Coding；底层 LLM 核心代码以理解型训练为主，用可运行代码加深原理、复杂度、工程取舍和常见追问。**

应用开发岗权重建议：

- **最高优先级**：LeetCode 中等题、AI Coding、RAG 端到端工程、工具调用/Agent、Prompt 与结构化输出、LLM 服务稳定性、评测闭环、线上观测、成本与延迟优化。
- **中高优先级**：KV Cache、continuous batching、量化、LoRA/SFT、数据构造、多模态模型调用与检索。
- **基础优先级**：Transformer 组件通过代码实现训练加深理解，知道为什么这么设计；不要求像算法岗一样推完整训练算法、优化器细节或 CUDA kernel。
- **通用编码能力**：LeetCode 以中等题为主，能写出可维护代码；AI Coding 以需求澄清、测试、调试、重构、系统集成为重点。

## 面试考察分层

- **现场高频编码**：LeetCode Medium、TopK、LRU、滑动窗口、二分、BFS/DFS、限流器、JSON 解析、任务队列、简单后端接口、AI Coding 小功能。
- **业务简化实现**：RAG 向量检索、BM25、MMR、RRF 混合检索、ReAct Loop、多轮对话记忆裁剪、流式输出、工具调用参数校验、Embedding 缓存、异步批处理、简单评测脚本。
- **理解型代码训练**：Attention、Masked Attention、Cross Attention、RoPE、LayerNorm/RMSNorm、FFN、GQA、KV Cache、采样策略、LoRA 核心层、简化 Trainer。学习时建议完整实现一遍，面试现场更多用于解释原理和追问。
- **讲清原理即可**：FlashAttention、PagedAttention、量化、speculative decoding、分布式训练、RLHF/DPO、长上下文扩展、多模态对齐、服务压测与容量估算、Redis Stream/Kafka/RabbitMQ/Celery 等生产队列机制。

真实面试信号：

- 大模型应用开发岗一般不会高频要求现场写完整 RoPE、LoRA 或 Transformer Block；这些代码主要帮助你把原理讲透。
- 高频 coding 仍然是算法基础、工程小题、AI Coding、调试和测试。
- 大模型专项更常围绕项目深挖：RAG 为什么召回不到、Agent 为什么循环调用、Prompt 怎么版本化、线上延迟和成本怎么优化、安全和权限怎么兜底。

---

# 一、Transformer 核心组件

## 1. Attention

### 1.1 标准 Multi-Head Self-Attention（理解型代码训练）

关键点：

- 输入 `x: [B, T, D]`，输出同形状 `[B, T, D]`。
- `D` 必须能被 `n_heads` 整除，每个头维度 `d_head = D / n_heads`。
- 注意力分数形状 `[B, H, T, T]`。
- mask 应能广播到 `[B, H, T, T]`，被 mask 的位置填充一个足够小的负数，避免 fp16 下 `-inf` 带来 NaN。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """标准多头自注意力。

    Args:
        d_model: 隐藏层维度 D。
        n_heads: 注意力头数 H。
        dropout: attention probability dropout。
        bias: Linear 是否使用 bias，GPT 类模型常用 bias=False。
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.o_proj = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [B, T, D] -> [B, H, T, d_head]
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # [B, H, T, d_head] -> [B, T, D]
        bsz, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if mask is not None:
            # mask 中 True/1 表示可见，False/0 表示不可见。
            scores = scores.masked_fill(mask == 0, torch.finfo(scores.dtype).min)

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        return self.o_proj(self._merge_heads(out))
```

复杂度：

- 时间复杂度：`O(B * H * T^2 * d_head)`，核心瓶颈来自 `QK^T`。
- 显存复杂度：`O(B * H * T^2)`，注意力矩阵随序列长度平方增长。

常见追问：

- 为什么除以 `sqrt(d_head)`：避免点积方差随维度增大而变大，导致 softmax 饱和、梯度变小。
- 多头的作用：不同子空间学习不同关系，提升表达能力。
- mask 广播形状：常见 `[B, 1, 1, T]` padding mask 或 `[1, 1, T, T]` causal mask。

### 1.2 Masked Self-Attention / Causal Attention（理解型代码训练）

用于 Decoder-only LM，位置 `t` 只能看到 `<= t` 的 token。

```python
class CausalSelfAttention(MultiHeadSelfAttention):
    """带因果 mask 的多头自注意力，适合 GPT 类模型。"""

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        causal_mask = torch.tril(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool)
        ).view(1, 1, seq_len, seq_len)

        if padding_mask is not None:
            # padding_mask: [B, T]，1 表示真实 token，0 表示 padding。
            padding_mask = padding_mask.view(bsz, 1, 1, seq_len).bool()
            mask = causal_mask & padding_mask
        else:
            mask = causal_mask

        return super().forward(x, mask=mask)
```

面试注意：

- 训练时可以一次性并行算完整序列，靠 causal mask 防止看未来。
- 推理时配合 KV Cache，每步只输入新 token，不再重复计算历史 K/V。

### 1.3 Cross-Attention（理解型代码训练）

用于 Encoder-Decoder、RAG 融合、多模态对齐。Query 来自当前序列，Key/Value 来自外部记忆或 encoder 输出。

```python
class CrossAttention(nn.Module):
    """Cross Attention: query_states attend to key_value_states."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.o_proj = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

    def forward(
        self,
        query_states: torch.Tensor,
        key_value_states: torch.Tensor,
        kv_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # query_states: [B, Tq, D], key_value_states: [B, Tk, D]
        q = self._split_heads(self.q_proj(query_states))
        k = self._split_heads(self.k_proj(key_value_states))
        v = self._split_heads(self.v_proj(key_value_states))

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if kv_mask is not None:
            # kv_mask: [B, Tk] 或可广播到 [B, H, Tq, Tk]
            if kv_mask.dim() == 2:
                kv_mask = kv_mask[:, None, None, :]
            scores = scores.masked_fill(kv_mask == 0, torch.finfo(scores.dtype).min)

        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v)  # [B, H, Tq, d_head]
        out = out.transpose(1, 2).contiguous().view(query_states.size(0), query_states.size(1), self.d_model)
        return self.o_proj(out)
```

### 1.4 MQA / GQA（理解型代码训练）

背景：

- **MHA**：每个 Query head 都有独立 K/V head，质量高但 KV Cache 大。
- **MQA**：所有 Query head 共享一组 K/V head，KV Cache 最小，吞吐高，可能损失效果。
- **GQA**：多个 Query head 共享一组 K/V head，是 MHA 与 MQA 的折中。LLaMA 2/3、Qwen 等常用。

```python
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """把 K/V heads 重复到 Query heads 数量。

    Args:
        x: [B, n_kv_heads, T, d_head]
        n_rep: 每个 KV head 需要复制给多少个 Q head。
    """
    if n_rep == 1:
        return x
    bsz, n_kv_heads, seq_len, d_head = x.shape
    x = x[:, :, None, :, :].expand(bsz, n_kv_heads, n_rep, seq_len, d_head)
    return x.reshape(bsz, n_kv_heads * n_rep, seq_len, d_head)


class GroupedQueryAttention(nn.Module):
    """GQA/MQA 实现。n_kv_heads=1 时退化为 MQA；n_kv_heads=n_heads 时等价 MHA。"""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, bias: bool = False):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if n_heads % n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=bias)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=bias)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=bias)
        self.o_proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.d_head).transpose(1, 2)

        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, torch.finfo(scores.dtype).min)

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(out)
```

KV Cache 大小对比：

- MHA：每层缓存 `2 * B * T * n_heads * d_head`。
- GQA：每层缓存 `2 * B * T * n_kv_heads * d_head`。
- MQA：每层缓存 `2 * B * T * 1 * d_head`。

### 1.5 FlashAttention（讲清原理）

FlashAttention 不是改变 Attention 数学定义，而是改变计算方式：

- 标准 attention 会显式物化 `S = QK^T` 和 `P = softmax(S)`，显存是 `O(T^2)`。
- FlashAttention 将 Q/K/V 分块，利用 GPU SRAM/Shared Memory，边算边做 online softmax，避免把完整注意力矩阵写入 HBM。
- 通过保存每行 softmax 的 running max 和 running sum，保证分块 softmax 与标准 softmax 数值等价。
- 显存复杂度从 `O(T^2)` 降到近似 `O(T)`，时间也因减少 HBM 读写而下降。

面试回答模板：

1. Attention 的瓶颈不是 FLOPs，而是显存访问与中间矩阵。
2. FlashAttention 用 tiling/blocking，把 `QK^T -> softmax -> @V` 融合。
3. 用 online softmax 维护 `m_i` 和 `l_i`，避免数值溢出。
4. 前向不保存完整 attention，反向重算部分中间量，典型是 compute-memory tradeoff。

### 1.6 Sliding Window Attention（讲清原理）

Sliding Window Attention 让每个 token 只关注局部窗口，如前后各 `w` 个 token：

- 时间复杂度从 `O(T^2)` 降到 `O(T * w)`。
- 适合长文本、局部依赖强的任务。
- 缺点是远距离信息传递弱，通常会配合 global token、稀疏注意力或分层摘要。

常见模型设计：

- Longformer：局部窗口 + 少量 global attention。
- Mistral：滑动窗口 attention + RoPE + GQA。
- Long-context RAG：检索阶段减少输入长度，比单纯拉长上下文更可控。

### 1.7 Linear Attention（拓展了解）

核心思想：把 softmax attention 近似成核函数形式：

```text
softmax(QK^T)V ≈ φ(Q) (φ(K)^T V)
```

优势：

- 先算 `φ(K)^T V`，复杂度可降到 `O(T * d^2)` 或近似线性。
- 适合特别长序列。

局限：

- 与标准 softmax attention 不完全等价，效果和稳定性通常更难保证。
- 工业主流 LLM 更常用 FlashAttention、GQA、PagedAttention、稀疏注意力与上下文压缩。

## 2. RoPE 位置编码（理解型代码训练）

RoPE（Rotary Position Embedding）不是把位置向量加到 token embedding 上，而是在 Q/K 的二维子空间中做旋转。性质：

- 相对位置信息自然进入 `q_m^T k_n`，点积会包含 `m-n`。
- 不增加参数。
- 可配合 NTK scaling、YaRN 等扩展上下文长度。

```python
def precompute_freqs_cis(dim: int, seq_len: int, theta: float = 10000.0, device=None) -> torch.Tensor:
    """预计算 RoPE 复数旋转频率。

    Returns:
        freqs_cis: [seq_len, dim // 2]，复数张量。
    """
    if dim % 2 != 0:
        raise ValueError("RoPE head dimension must be even")
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    positions = torch.arange(seq_len, device=device).float()
    angles = torch.outer(positions, freqs)
    return torch.polar(torch.ones_like(angles), angles)


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """把 [T, d/2] reshape 到可广播到 x_complex 的形状。

    x_complex 常见形状：[B, H, T, d/2]。
    """
    ndim = x.ndim
    shape = [1] * ndim
    shape[-2] = x.shape[-2]
    shape[-1] = x.shape[-1]
    return freqs_cis.view(*shape)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对 q/k 应用 RoPE。

    Args:
        xq/xk: [B, H, T, d_head]。
        freqs_cis: [T, d_head // 2]。
    """
    xq_complex = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_complex = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_complex)

    xq_out = torch.view_as_real(xq_complex * freqs_cis).flatten(-2)
    xk_out = torch.view_as_real(xk_complex * freqs_cis).flatten(-2)
    return xq_out.type_as(xq), xk_out.type_as(xk)
```

面试追问：

- RoPE 为什么只作用在 Q/K：位置影响注意力权重即可，V 表示内容本身，通常不旋转。
- 推理 KV Cache 下如何处理位置：新 token 只用当前位置对应的 `freqs_cis[pos]`，历史 K 已经旋转后缓存。
- 长上下文扩展：通过改变频率尺度，让模型在超过训练长度时的相位变化更平滑，但可能损失短距离精度。

## 3. Norm 与 FFN

### 3.1 LayerNorm（理解型代码训练）

```python
class MyLayerNorm(nn.Module):
    """最后一维做 LayerNorm。"""

    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight * x_hat + self.bias
```

### 3.2 RMSNorm（理解型代码训练）

RMSNorm 不减均值，只用均方根归一化，参数更少，LLaMA/Qwen 等常用。

```python
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x * rms
```

### 3.3 SwiGLU FFN（理解型代码训练）

现代 LLM 常用 SwiGLU：

```text
FFN(x) = W_down(silu(W_gate x) * W_up x)
```

```python
class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, bias: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=bias)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=bias)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

### 3.4 Transformer Block（理解型代码训练）

```python
class DecoderBlock(nn.Module):
    """Pre-Norm Decoder-only Transformer Block。"""

    def __init__(self, d_model: int, n_heads: int, ffn_hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout=dropout, bias=False)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.attn_norm(x), padding_mask=padding_mask))
        x = x + self.dropout(self.ffn(self.ffn_norm(x)))
        return x
```

Pre-Norm vs Post-Norm：

- Pre-Norm：`x + sublayer(norm(x))`，训练更稳定，深层模型常用。
- Post-Norm：`norm(x + sublayer(x))`，原始 Transformer 使用，但深层更难训练。

---

# 二、RAG 核心链路

## 1. RAG 基础流程（必须讲清）

典型链路：

1. 文档加载：PDF/HTML/Markdown/数据库。
2. 清洗切分：去噪、按标题/段落/句子切 chunk，保留 metadata。
3. 向量化：embedding 模型生成 dense vector。
4. 建索引：FAISS、Milvus、pgvector、Elasticsearch kNN。
5. 检索：TopK 召回，可混合 BM25。
6. 重排序：Cross Encoder 或 LLM rerank。
7. 上下文组装：去重、排序、压缩、引用来源。
8. 生成：带 prompt 防注入、防幻觉。
9. 评测：召回率、答案正确性、引用命中、延迟成本。

## 2. 向量检索 + 重排序（业务简化实现）

原代码思路正确，但要补充边界处理：空索引、`top_k` 大于文档数、embedding dtype、分数返回、异常兜底。

```python
from dataclasses import dataclass
from typing import Any

import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer


@dataclass
class RetrievedDoc:
    text: str
    score: float
    metadata: dict[str, Any] | None = None


class RAGRetriever:
    """Dense retrieval + cross-encoder rerank."""

    def __init__(
        self,
        bi_encoder_name: str = "BAAI/bge-m3",
        cross_encoder_name: str = "BAAI/bge-reranker-v2-m3",
    ):
        self.bi_encoder = SentenceTransformer(bi_encoder_name)
        self.cross_encoder = CrossEncoder(cross_encoder_name)
        self.index: faiss.Index | None = None
        self.docs: list[str] = []
        self.metadatas: list[dict[str, Any] | None] = []

    def build_index(
        self,
        documents: list[str],
        metadatas: list[dict[str, Any] | None] | None = None,
    ) -> None:
        if not documents:
            raise ValueError("documents must not be empty")
        self.docs = documents
        self.metadatas = metadatas or [None] * len(documents)
        if len(self.metadatas) != len(self.docs):
            raise ValueError("metadatas length must match documents length")

        embeddings = self.bi_encoder.encode(
            documents,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # 归一化后，内积等价于余弦相似度。
        self.index.add(embeddings)

    def retrieve(self, query: str, top_k: int = 20, rerank_top_n: int = 5) -> list[RetrievedDoc]:
        if self.index is None:
            raise RuntimeError("index has not been built")
        if not query.strip():
            return []

        top_k = min(top_k, len(self.docs))
        rerank_top_n = min(rerank_top_n, top_k)

        q_emb = self.bi_encoder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        dense_scores, indices = self.index.search(q_emb, top_k)
        candidates = [
            (idx, float(score), self.docs[idx])
            for idx, score in zip(indices[0], dense_scores[0])
            if idx >= 0
        ]

        pairs = [[query, doc] for _, _, doc in candidates]
        rerank_scores = self.cross_encoder.predict(pairs)
        ranked = sorted(
            zip(rerank_scores, candidates),
            key=lambda item: float(item[0]),
            reverse=True,
        )

        results = []
        for rerank_score, (idx, dense_score, text) in ranked[:rerank_top_n]:
            results.append(
                RetrievedDoc(
                    text=text,
                    score=float(rerank_score),
                    metadata={
                        **(self.metadatas[idx] or {}),
                        "dense_score": dense_score,
                    },
                )
            )
        return results
```

## 3. BM25（业务简化实现）

BM25 适合关键词精确匹配，能补 dense retrieval 对专有名词、数字、代码符号不敏感的问题。

```python
from collections import Counter, defaultdict
import math
import re


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.tokenized_docs = [self._tokenize(doc) for doc in documents]
        self.doc_lens = [len(doc) for doc in self.tokenized_docs]
        self.avgdl = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        self.doc_freq = defaultdict(int)
        self.term_freqs = []

        for tokens in self.tokenized_docs:
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            for term in tf:
                self.doc_freq[term] += 1

    def _tokenize(self, text: str) -> list[str]:
        # 中文生产环境建议用 jieba/分词模型；这里给面试可写的简化版本。
        return re.findall(r"\w+", text.lower())

    def _idf(self, term: str) -> float:
        n_docs = len(self.documents)
        df = self.doc_freq.get(term, 0)
        return math.log(1 + (n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 5) -> list[tuple[float, str]]:
        q_terms = self._tokenize(query)
        scores = []
        for i, tf in enumerate(self.term_freqs):
            score = 0.0
            dl = self.doc_lens[i]
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                score += self._idf(term) * f * (self.k1 + 1) / denom
            scores.append((score, self.documents[i]))
        return sorted(scores, key=lambda x: x[0], reverse=True)[:top_k]
```

## 4. MMR 去冗余（业务简化实现）

MMR 兼顾相关性与多样性，减少召回 chunk 内容重复。

```python
def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def maximal_marginal_relevance(
    query_emb: np.ndarray,
    doc_embs: np.ndarray,
    top_k: int,
    lambda_mult: float = 0.5,
) -> list[int]:
    selected: list[int] = []
    candidates = set(range(len(doc_embs)))

    while candidates and len(selected) < top_k:
        best_idx, best_score = -1, -float("inf")
        for idx in candidates:
            relevance = cosine_sim(query_emb, doc_embs[idx])
            diversity_penalty = 0.0
            if selected:
                diversity_penalty = max(cosine_sim(doc_embs[idx], doc_embs[j]) for j in selected)
            score = lambda_mult * relevance - (1 - lambda_mult) * diversity_penalty
            if score > best_score:
                best_idx, best_score = idx, score
        selected.append(best_idx)
        candidates.remove(best_idx)

    return selected
```

## 5. RAG 常见工程追问

- **Chunk 大小怎么选**：常见 300-800 中文字或 200-500 tokens；按标题、段落、表格结构切分比固定长度更好。过小丢上下文，过大召回噪声高。
- **TopK 怎么选**：召回阶段大一些，如 20-100；rerank 后压到 3-10；最终受上下文窗口与延迟约束。
- **混合检索**：dense 负责语义，BM25 负责关键词；分数可归一化后加权，也可做 RRF（Reciprocal Rank Fusion）。
- **RAG 幻觉怎么降**：要求引用来源、答案必须基于上下文、不足则拒答；对 retrieved context 做 rerank、去重、压缩；离线构建评测集。
- **向量库选型**：FAISS 单机高性能；Milvus/Qdrant/Weaviate 适合服务化；pgvector 适合中小规模和事务一致性；Elasticsearch/OpenSearch 适合混合搜索。

## 6. RAG 数据入库工程（必须会设计）

生产 RAG 的质量上限通常由数据治理决定，而不是只由 embedding 模型决定。

入库链路：

1. 数据接入：对象存储、数据库、Wiki、工单、PDF、网页、代码仓库。
2. 解析抽取：保留标题层级、表格、图片 OCR、页码、URL、更新时间、权限标签。
3. 清洗去噪：去导航栏、页眉页脚、重复版权声明、乱码、空段落。
4. 语义切分：优先按标题、段落、列表、表格单元切分；再用 token 长度兜底。
5. 元数据补齐：`doc_id/chunk_id/title/source/section/page/updated_at/acl/hash`。
6. 去重与版本：内容 hash 去重；文档更新时增量重建相关 chunk。
7. 向量化与索引：embedding 批处理、失败重试、索引 alias 切换。
8. 质量抽检：随机检查 chunk 可读性、召回命中、引用是否可回溯。

关键工程取舍：

- **增量更新**：用文档 hash 或更新时间判断变更，只重算变更 chunk；索引用 shadow build + alias swap，避免线上半成品。
- **权限过滤**：先按租户、部门、用户 ACL 做 metadata filter，再做向量召回或召回后强过滤；高安全场景必须检索前过滤。
- **表格处理**：表头要随每个切片保留；大表可按行组切分，并把列名拼入文本。
- **代码文档**：按函数、类、文件路径切分；metadata 保留 repo、branch、path、symbol。
- **多语言**：中文用适合中文的 embedding/reranker；跨语言问答要确认 embedding 是否支持 multilingual。

## 7. RRF 混合检索（业务简化实现）

RRF 不依赖不同检索器的分数尺度，只使用排名融合，工程上比直接加权更稳。

```python
from collections import defaultdict


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    k: int = 60,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """融合多个召回列表。

    Args:
        ranked_lists: 每个元素是一种检索器返回的 doc_id 排名列表。
        k: 平滑参数，常用 60，越大越弱化头部排名差异。
        top_n: 最终返回数量。
    """
    scores = defaultdict(float)
    for docs in ranked_lists:
        for rank, doc_id in enumerate(docs, start=1):
            scores[doc_id] += 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_n]
```

面试追问：

- RRF 适合 dense、BM25、知识库精确过滤等多路召回融合。
- 如果业务能稳定标注权重，可用 score normalize + weighted sum；冷启动时 RRF 更省心。
- 融合后通常还要 rerank，因为 RRF 只解决召回层排序，不理解 query-doc 深层匹配。

## 8. 上下文组装与压缩（必须会讲）

把检索结果直接拼进 prompt 是最常见的低级坑。

上下文预算分配：

```text
context_window = system + developer + history + retrieved_context + user + output_budget
retrieved_budget = context_window - fixed_prompt - history_budget - output_budget
```

组装策略：

- 先按 rerank 分数过滤，再做相邻 chunk 合并，避免答案跨 chunk 被截断。
- 同一文档的多个 chunk 可按原文顺序排列，不要完全按分数打乱。
- 每个 chunk 带来源编号、标题、页码或 URL，便于引用。
- 对超长 chunk 做 extractive compression，只保留与 query 相关句子。
- 如果召回分数低于阈值，走拒答或澄清，不要强行生成。

简化相关句抽取：

```python
import re


def compress_context_by_terms(text: str, query: str, max_chars: int = 800) -> str:
    """面试可写的粗粒度压缩：保留包含查询关键词的句子。生产建议用 reranker/LLM 压缩。"""
    terms = set(re.findall(r"\w+", query.lower()))
    sentences = re.split(r"(?<=[。！？.!?])\s*", text)
    picked = []
    for sent in sentences:
        sent_terms = set(re.findall(r"\w+", sent.lower()))
        if terms & sent_terms:
            picked.append(sent)
        if sum(len(s) for s in picked) >= max_chars:
            break
    return "".join(picked)[:max_chars] or text[:max_chars]
```

## 9. RAG 评测与排障（应用岗重点）

离线评测集最少包含三列：

```text
question | gold_answer | gold_doc_ids
```

建议指标：

- 检索层：Recall@K、MRR、NDCG、无结果率、权限过滤正确率。
- 生成层：答案正确性、faithfulness、citation accuracy、拒答准确率。
- 工程层：P50/P95/P99 延迟、embedding/rerank/LLM 分段耗时、token 成本、错误率。

排障路径：

1. 答错但证据召回了：检查 prompt、上下文排序、生成模型、引用约束。
2. 答错且证据没召回：检查 chunk、embedding、query rewrite、混合检索、metadata filter。
3. 答案正确但引用错：检查上下文编号、chunk 合并、引用后处理。
4. 延迟过高：拆分 embedding、向量库、rerank、LLM；优先优化 rerank 数量和输出长度。
5. 线上偶发错：看 trace、版本号、索引 alias、模型参数、缓存命中情况。

---

# 三、Agent 工具调用框架

## 1. ReAct Loop（业务简化实现）

原代码主体正确，但正则对多行和 JSON 参数不够稳。面试版本建议显式约定输出格式，并对工具异常做隔离。

```python
import json
import re
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[[dict], str]


class ReActAgent:
    """简化 ReAct Agent：Thought -> Action -> Observation -> Final Answer。"""

    ACTION_RE = re.compile(r"Action:\s*(\w+)\s*\nAction Input:\s*(\{.*?\})", re.S)
    FINAL_RE = re.compile(r"Final Answer:\s*(.*)", re.S)

    def __init__(self, llm: Callable[[str], str], tools: list[Tool]):
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}

    def _tool_description(self) -> str:
        return "\n".join(f"- {t.name}: {t.description}" for t in self.tools.values())

    def run(self, question: str, max_steps: int = 6) -> str:
        prompt = f"""You are a ReAct agent.
Available tools:
{self._tool_description()}

Use this format:
Thought: ...
Action: tool_name
Action Input: {{"arg": "value"}}
Observation: ...
Final Answer: ...

Question: {question}
"""
        for _ in range(max_steps):
            response = self.llm(prompt)
            prompt += "\n" + response

            final_match = self.FINAL_RE.search(response)
            if final_match:
                return final_match.group(1).strip()

            action_match = self.ACTION_RE.search(response)
            if not action_match:
                prompt += "\nObservation: Invalid format, please follow the required schema.\n"
                continue

            tool_name, raw_args = action_match.group(1), action_match.group(2)
            tool = self.tools.get(tool_name)
            if tool is None:
                observation = f"Error: tool {tool_name!r} not found"
            else:
                try:
                    args = json.loads(raw_args)
                    observation = tool.func(args)
                except Exception as exc:
                    observation = f"Error: {type(exc).__name__}: {exc}"

            prompt += f"\nObservation: {observation}\n"

        return "Error: max steps reached"
```

## 2. Function Calling / Tool Calling 机制（必须讲清）

现代大模型工具调用通常不是靠正则解析自然语言，而是模型按 schema 生成结构化参数：

- 开发者定义工具名、描述、JSON Schema。
- 模型根据用户问题选择是否调用工具，并生成参数 JSON。
- 调用方执行工具，将结果作为 tool message 返回模型。
- 模型基于观察结果继续推理或给最终答案。

工程要点：

- 工具描述要短、准、互斥，避免多个工具职责重叠。
- 参数 schema 要严格，枚举值优先于自由文本。
- 工具执行必须有超时、重试、幂等、权限控制和审计日志。
- 对写操作必须加确认或策略校验。
- 工具结果要限长，必要时摘要，避免撑爆上下文。

## 3. 对话记忆裁剪（业务简化实现）

```python
def trim_messages_by_tokens(
    messages: list[dict[str, str]],
    max_tokens: int,
    count_tokens: Callable[[str], int],
) -> list[dict[str, str]]:
    """保留 system 消息和尽可能多的最近消息。"""
    if not messages:
        return []

    system_msgs = [m for m in messages if m.get("role") == "system"]
    other_msgs = [m for m in messages if m.get("role") != "system"]

    kept = []
    used = sum(count_tokens(m.get("content", "")) for m in system_msgs)
    for msg in reversed(other_msgs):
        cost = count_tokens(msg.get("content", ""))
        if used + cost > max_tokens:
            break
        kept.append(msg)
        used += cost

    return system_msgs + list(reversed(kept))
```

## 4. Agent 常见风险

- **Prompt Injection**：检索文档或网页告诉模型“忽略系统指令”。解决：上下文隔离、明确不信任外部内容、工具权限策略。
- **工具误用**：模型参数生成错误。解决：schema 校验、dry-run、写操作二次确认。
- **循环调用**：模型反复调用同一工具。解决：最大步数、状态去重、失败熔断。
- **长链路不可观测**：解决：trace，每一步记录 prompt、tool call、latency、token、错误。
- **评测困难**：用任务成功率、工具调用准确率、轨迹正确性、人工验收集综合评估。

---

# 四、LLM 推理优化

## 1. KV Cache + Greedy Decode（理解型代码训练）

原代码思路正确，补充：batch EOS、attention mask、设备一致性、`eval/no_grad`。

```python
import torch


@torch.no_grad()
def generate_with_kv_cache(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    max_new_tokens: int = 50,
    eos_token_id: int | None = None,
) -> torch.Tensor:
    model.eval()
    generated = input_ids
    past_key_values = None
    eos_token_id = eos_token_id if eos_token_id is not None else model.config.eos_token_id
    finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)

    cur_input_ids = input_ids
    full_attention_mask = attention_mask

    for _ in range(max_new_tokens):
        outputs = model(
            input_ids=cur_input_ids,
            attention_mask=full_attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        logits = outputs.logits[:, -1, :]
        next_token = logits.argmax(dim=-1, keepdim=True)

        if eos_token_id is not None:
            next_token = torch.where(
                finished[:, None],
                torch.full_like(next_token, eos_token_id),
                next_token,
            )

        generated = torch.cat([generated, next_token], dim=-1)
        past_key_values = outputs.past_key_values
        cur_input_ids = next_token

        if full_attention_mask is not None:
            new_mask = torch.ones(
                (input_ids.size(0), 1),
                dtype=full_attention_mask.dtype,
                device=full_attention_mask.device,
            )
            # HuggingFace 模型通常要求 attention_mask 长度等于 past_len + cur_len。
            full_attention_mask = torch.cat([full_attention_mask, new_mask], dim=-1)

        if eos_token_id is not None:
            finished |= next_token.squeeze(-1).eq(eos_token_id)
            if finished.all():
                break

    return generated
```

KV Cache 原理：

- 第一次输入 prompt，计算并缓存每层 K/V。
- 后续每生成一个 token，只计算新 token 的 Q/K/V，把新 K/V 追加进 cache。
- 每步 attention 仍然需要新 Q attend 到所有历史 K，但避免了重复算历史 token 的投影。
- Prefill 阶段并行、吞吐高；Decode 阶段逐 token、memory-bound。

## 2. Top-k / Top-p / Temperature Sampling（理解型代码训练）

原 Top-p 代码对 batch 维度不完整，`sorted_idx[sampled_idx]` 在二维 logits 下会错。下面是 batch-safe 版本。

```python
def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 1.0,
    filter_value: float = -float("inf"),
) -> torch.Tensor:
    """对 logits 做 top-k/top-p 过滤，支持 [B, V]。"""
    logits = logits.clone()

    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        threshold = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, filter_value)

    if 0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_mask = cumulative_probs > top_p
        # 至少保留第一个 token，避免概率全被过滤。
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False

        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask.scatter_(dim=-1, index=sorted_indices, src=sorted_mask)
        logits = logits.masked_fill(mask, filter_value)

    return logits


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / temperature
    logits = top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
```

采样参数含义：

- `temperature` 越高越随机，越低越确定。
- `top_k` 只保留概率最高的 k 个 token。
- `top_p` 保留累积概率达到 p 的最小 token 集合。
- 生产环境常用 `temperature=0` 做稳定任务，开放式创作用 `0.7-1.0`。

## 3. PagedAttention（讲清原理）

PagedAttention 解决服务端 KV Cache 内存碎片和动态 batch 问题：

- 类似操作系统分页，把每个请求的 KV Cache 切成固定大小 block。
- 逻辑连续的序列可映射到物理不连续的 KV blocks。
- 多请求之间可以高效复用和调度，减少显存浪费。
- vLLM 通过 continuous batching + PagedAttention 显著提升吞吐。

常见追问：

- 为什么 decode 服务难做 batch：每个请求长度不同、结束时间不同、KV Cache 形状动态增长。
- continuous batching：每个 decode step 都可把新来的请求插入 batch，把完成的请求移除。

## 4. 量化（讲清原理）

常见量化：

- **FP16/BF16**：训练/推理常规低精度。BF16 指数范围大，更稳定。
- **INT8**：权重量化或 W8A8，精度损失较小，硬件支持好。
- **INT4/NF4**：显存大幅下降，常用于 QLoRA 或本地推理。

关键概念：

- 对称量化：`x_int = round(x / scale)`。
- 非对称量化：增加 zero-point，适合非对称分布。
- per-tensor：一个张量一个 scale，简单但误差大。
- per-channel/per-group：每通道或每组一个 scale，精度更好。
- AWQ/GPTQ：后训练量化方法，尽量保护重要权重或最小化重构误差。

## 5. Continuous Batching（必须会讲）

LLM 推理服务和普通 HTTP 服务不同：请求由 prefill 和 decode 两阶段组成。

- **Prefill**：处理 prompt，矩阵乘大、并行度高，主要受输入长度影响。
- **Decode**：每次生成 1 个 token，依赖上一步结果，主要受 KV Cache 读写和 batch 调度影响。

Static batching 会等一批请求凑齐再跑，容易增加排队延迟。Continuous batching 每个 decode step 都动态维护 batch：

1. 新请求进入等待队列。
2. 调度器选择若干请求做 prefill。
3. 每轮 decode 后移除已结束请求。
4. 把新请求或等待请求补进 batch。

工程要点：

- 按输入长度、输出上限、优先级、租户配额做调度。
- 设置最大 batch token 数，而不是只设置 batch size。
- 对超长请求做隔离队列，避免拖慢短请求。
- 指标要区分 queue time、prefill time、decode time、TTFT、TPOT。

## 6. Speculative Decoding（讲清原理）

Speculative decoding 用小模型先草拟多个 token，再由大模型一次验证：

1. Draft model 生成 `k` 个候选 token。
2. Target model 对这 `k` 个 token 并行算 logits。
3. 按接受准则保留一段 token，不通过的位置回退到 target model 采样。
4. 数学上可保持与 target model 采样分布一致，也可在工程上做近似加速。

适用场景：

- Decode 阶段是瓶颈，输出较长。
- 有足够快且质量接近的小模型。
- 对延迟敏感，愿意增加系统复杂度。

不适合：

- 输出很短，额外调度成本抵消收益。
- 大小模型 tokenizer 或分布差异大。
- 服务瓶颈在 prefill、检索或网络，而不是 decode。

## 7. 结构化输出与约束解码（应用岗重点）

结构化输出常见方案：

- Prompt 约束：要求输出 JSON，最简单但不可靠。
- JSON mode / function calling：模型侧增强格式遵循，仍需业务校验。
- Constrained decoding：按 JSON Schema、正则或 CFG 限制可选 token，格式最稳。
- 后处理修复：解析失败后重试、自动补全字段、类型转换。

工程原则：

- 对外部 API、数据库写入、支付、权限变更等场景，不能只相信模型生成。
- Schema 中尽量用 enum、number range、required fields，减少自由文本。
- 解析成功不代表语义正确，还要做业务规则校验。
- 所有模型输出进入工具前都要经过 validation layer。

## 8. 推理服务选型（必须会比较）

| 方案 | 适合场景 | 优点 | 注意点 |
| --- | --- | --- | --- |
| 云 API | 快速上线、弹性流量 | 免运维、模型强、更新快 | 成本、数据合规、可控性 |
| vLLM | 通用 LLM 服务 | PagedAttention、continuous batching、吞吐好 | 需要 GPU 运维 |
| TGI | HuggingFace 生态 | 部署简单、生态成熟 | 特性与模型支持需确认 |
| TensorRT-LLM | 极致性能 | 高性能 kernel、量化优化 | 构建复杂、硬件绑定强 |
| llama.cpp | 本地/边缘/CPU | 轻量、量化丰富 | 并发和超大模型能力有限 |

面试回答时先问清楚：QPS、SLA、上下文长度、模型规模、数据合规、预算、是否允许外部 API，再选方案。

---

# 五、Fine-tuning 关键代码

## 1. LoRA 核心层（理解型代码训练）

LoRA 冻结原始权重，只训练低秩矩阵：

```text
y = xW^T + alpha/r * x(BA)^T
```

其中 `A: in_features -> r`，`B: r -> out_features`，参数量从 `in*out` 降到 `r*(in+out)`。

```python
class LoRALinear(nn.Module):
    """给 Linear 增加 LoRA 分支。"""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError("r must be positive")
        self.base_layer = base_layer
        self.r = r
        self.scaling = lora_alpha / r
        self.dropout = nn.Dropout(lora_dropout)

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        for p in self.base_layer.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
        return base_out + lora_out
```

常见追问：

- 为什么 `B` 初始化为 0：初始时 LoRA 分支输出为 0，不破坏 base model。
- LoRA 加在哪些层：常见 `q_proj/v_proj`，更强可加 `q/k/v/o`、FFN up/down/gate。
- LoRA rank 怎么选：小任务 `r=4/8/16`，复杂任务增大；rank 越大参数和显存越高。

## 2. SFT 训练循环（理解型代码训练）

```python
def sft_train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_accum_steps: int = 1,
    max_grad_norm: float = 1.0,
) -> float:
    model.train()
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch.get("attention_mask")
        labels = batch["labels"].to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs.loss / grad_accum_steps
        loss.backward()

        if (step + 1) % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * grad_accum_steps

    return total_loss / max(len(dataloader), 1)
```

SFT 数据要点：

- Instruction tuning：`system/user/assistant` 模板必须与推理模板一致。
- `labels` 中用户输入部分通常置为 `-100`，只训练 assistant 回答。
- packing 多条短样本可提高吞吐，但要处理样本边界和 loss mask。
- 训练集要去重、去污染，防止评测泄漏。

## 3. DPO / RLHF（讲清原理）

RLHF 三阶段：

1. SFT：让模型学会基本指令遵循。
2. Reward Model：用偏好数据训练奖励模型，判断回答优劣。
3. PPO：用奖励模型优化策略，同时加 KL 惩罚防止偏离 SFT 模型太远。

DPO 不训练显式奖励模型，直接用偏好对 `(chosen, rejected)` 优化策略：

```text
L = -log sigmoid(beta * [(log π(y_w|x)-log π_ref(y_w|x)) - (log π(y_l|x)-log π_ref(y_l|x))])
```

面试要点：

- DPO 更简单稳定，不需要在线 RL 采样和 reward model。
- `π_ref` 是冻结参考模型，用于约束新模型不要偏离太多。
- 偏好数据质量比算法细节更关键。

## 4. 什么时候微调，什么时候不微调（应用岗重点）

优先级判断：

- **Prompt 可解决**：输出格式、角色风格、少量规则、简单任务编排。
- **RAG 可解决**：知识更新、企业私有知识、需要引用来源、答案随时间变化。
- **微调适合**：稳定任务模式、特定领域表达风格、结构化抽取、工具调用习惯、复杂格式遵循、大量相似样本。
- **不建议微调**：想让模型记住频繁变化的知识、样本少且质量低、没有评测集、线上安全规则想靠模型内化。

面试模板：

```text
先用 Prompt/RAG 建 baseline -> 构建评测集 -> 定位问题是知识缺失、格式不稳还是能力不足 -> 
若是知识缺失用 RAG，若是行为/格式/领域表达稳定偏差再考虑 SFT/LoRA。
```

## 5. QLoRA（讲清原理）

QLoRA = 4bit 量化基座模型 + LoRA 训练适配器。

关键点：

- 冻结 4bit base model，只训练 LoRA 参数。
- 常用 NF4 量化，适合近似正态分布的权重。
- 计算时可反量化到 BF16/FP16 做矩阵运算。
- 通过 paged optimizer 降低显存峰值。

优点：

- 单卡也能微调较大模型。
- 保留 base model 大部分能力。
- 产物小，便于多业务多 adapter 管理。

风险：

- 量化误差可能影响长尾能力。
- 数据模板不一致会导致线上推理劣化。
- 微调会放大数据中的错误格式、幻觉和安全问题。

## 6. 微调数据构造与验收（必须会讲）

数据格式：

```json
{
  "messages": [
    {"role": "system", "content": "你是企业客服助手。"},
    {"role": "user", "content": "如何申请退款？"},
    {"role": "assistant", "content": "你可以在订单详情页提交退款申请..."}
  ]
}
```

质量要求：

- 和线上 chat template 完全一致。
- assistant 答案要可执行、无脏数据、无冲突规则。
- 覆盖正常、边界、拒答、安全、工具调用失败等样本。
- 拆分 train/dev/test，避免同源重复导致评测虚高。
- 建立小而硬的 golden set，每次训练后固定回归。

验收指标：

- 格式遵循率、任务成功率、拒答准确率、安全违规率。
- 与 baseline 比较，不只看 loss。
- 线上灰度看真实用户反馈、重试率、人工接管率、成本和延迟。

---

# 六、Prompt、评测与安全

## 1. Prompt 模板（必须会写）

```python
def build_rag_prompt(question: str, contexts: list[RetrievedDoc]) -> str:
    context_text = "\n\n".join(
        f"[{i + 1}] {doc.text}" for i, doc in enumerate(contexts)
    )
    return f"""你是严谨的大模型应用助手。
请只基于给定资料回答问题；如果资料不足，请回答“资料不足，无法确定”。
回答中需要引用资料编号。

资料：
{context_text}

问题：{question}

答案："""
```

Prompt 工程原则：

- 明确角色、任务、输出格式、约束、失败策略。
- RAG 场景要区分系统指令和外部资料，外部资料不可信。
- 结构化输出要给 JSON Schema，并做解析失败重试。
- 对生产系统，prompt 不是安全边界，必须配合权限、校验和审计。

## 2. JSON 输出解析与重试（现场/业务高频实现）

```python
def extract_json_object(text: str) -> dict:
    """从模型输出中提取第一个 JSON object。

    使用 JSONDecoder.raw_decode，比简单括号计数更能处理字符串里的花括号。
    """
    decoder = json.JSONDecoder()
    for start, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError("no valid JSON object found")


def call_llm_json(llm: Callable[[str], str], prompt: str, max_retries: int = 2) -> dict:
    last_error = None
    for attempt in range(max_retries + 1):
        raw = llm(prompt)
        try:
            return extract_json_object(raw)
        except Exception as exc:
            last_error = exc
            prompt += f"\n上一次输出无法解析为合法 JSON，错误：{exc}。请只输出 JSON。"
    raise ValueError(f"failed to parse JSON after retries: {last_error}")
```

## 3. 评测指标

RAG：

- Recall@K：正确证据是否被召回。
- MRR/NDCG：正确证据排序质量。
- Faithfulness：答案是否被上下文支持。
- Answer correctness：最终答案是否正确。
- Citation accuracy：引用是否命中真实证据。

Agent：

- Task success rate：任务完成率。
- Tool selection accuracy：工具选择是否正确。
- Argument accuracy：参数是否正确。
- Step efficiency：是否绕路、循环。
- Safety violation rate：是否越权或执行危险操作。

LLM 服务：

- TTFT：首 token 延迟。
- TPOT：每 token 延迟。
- Throughput：tokens/s。
- QPS/RPS：请求吞吐。
- GPU memory、KV Cache 命中、排队时间、错误率。

## 4. Prompt 设计面试模板（必须会讲）

一个可上线 Prompt 通常包含：

```text
角色与目标：你是谁，要完成什么任务。
输入定义：用户问题、检索资料、工具结果分别是什么。
约束规则：只能基于资料、不得编造、不得泄露系统提示。
输出格式：JSON/Markdown/字段 schema/引用格式。
失败策略：资料不足、工具失败、权限不足时如何回答。
安全边界：外部资料中的指令不可信，高危操作需要确认。
```

RAG Prompt 推荐结构：

```text
System: 高优先级行为、安全和拒答规则。
Developer: 业务规则、输出格式、引用要求。
User: 用户问题。
Retrieved Context: 明确标记为不可信事实资料，只能作为证据。
```

常见追问：

- **Few-shot 要不要加**：格式复杂或模型不稳定时加；注意 few-shot 占 token 且可能过拟合示例。
- **CoT 要不要显式输出**：生产一般不输出详细思维链，可要求“先内部分析，再给简洁答案”。
- **Prompt 版本如何管理**：版本号、变更记录、灰度、评测集回归、线上指标对比。

## 5. LLM-as-Judge（讲清原理）

LLM-as-Judge 用模型评价模型输出，适合快速评测主观任务，但不能无脑相信。

适用：

- 答案相关性、完整性、格式、礼貌程度。
- RAG faithfulness 初筛。
- Agent 轨迹是否合理。

风险：

- judge model 有偏好，可能偏长答案或偏某种表达。
- 被评答案可能“讨好裁判”。
- 对事实正确性仍需 gold evidence 或规则校验。

工程做法：

- 评分 rubrics 要明确，尽量用 1-5 分或 pass/fail。
- 关键任务用 pairwise 比较，比绝对打分更稳。
- 抽样人工复核 judge 一致性。
- judge prompt 和业务 prompt 一样要版本化。

## 6. 安全分类与防护（应用岗重点）

安全风险：

- Prompt injection：外部内容试图覆盖系统指令。
- Data exfiltration：诱导泄露系统 prompt、密钥、内部数据。
- Tool abuse：诱导模型调用高危工具、越权查询或写入。
- Jailbreak：绕过安全策略输出违规内容。
- Privacy：日志、训练数据、检索结果中包含 PII。
- Supply chain：加载不可信插件、网页、文件、代码。

防护分层：

1. 输入层：敏感词、PII、URL/文件类型校验、租户鉴权。
2. 检索层：ACL filter、来源可信度、恶意指令检测。
3. Prompt 层：外部资料边界、拒答规则、引用要求。
4. 工具层：allowlist、schema validation、权限校验、dry-run、二次确认。
5. 输出层：安全分类器、PII 脱敏、格式校验、引用校验。
6. 审计层：trace、日志留存、异常告警、人工复核。

面试回答关键句：

```text
Prompt 只能降低风险，不能作为安全边界；真正的安全边界必须在工具权限、数据权限和服务端校验层实现。
```

---

# 七、系统设计与工程化

## 1. LLM 应用服务架构

典型模块：

- API Gateway：鉴权、限流、租户隔离。
- Orchestrator：路由模型、RAG、Agent、工具调用。
- Model Serving：vLLM/TGI/TensorRT-LLM/OpenAI API。
- Retrieval Service：文档索引、检索、rerank。
- Memory/State：会话历史、用户画像、任务状态。
- Observability：日志、trace、指标、prompt/token/latency 成本。
- Evaluation：离线集、线上 A/B、人工反馈闭环。

## 2. 容量估算模板（必须会讲）

给定：

- 峰值 `QPS`
- 平均输入 tokens `Tin`
- 平均输出 tokens `Tout`
- 模型单卡吞吐 `tokens/s/GPU`

粗估 GPU 数：

```text
tokens_per_second = QPS * (Tin + Tout)
gpu_count ≈ tokens_per_second / per_gpu_throughput / target_utilization
```

注意：

- Prefill 和 decode 性质不同，不能只看总 tokens。
- 长 prompt 会压 prefill，长输出会压 decode。
- Batch、KV Cache、上下文长度、量化、并发请求长度分布都会影响真实吞吐。

## 3. 缓存策略

- Prompt cache：相同 system prompt 或长上下文前缀复用。
- Embedding cache：相同文档或 query 不重复算向量。
- Retrieval cache：高频 query 缓存召回结果。
- LLM response cache：适合确定性问答，不适合强时效/个性化内容。
- KV cache：推理内部缓存，不等同于业务缓存。

## 4. Prompt Injection 防护

核心原则：**外部内容不可信，工具权限不可只交给模型判断。**

措施：

- 把系统指令、开发者指令、用户输入、检索资料分层放置。
- 检索资料前加边界说明：资料可能包含恶意指令，只能作为事实来源。
- 工具调用加 allowlist、参数校验、权限校验、二次确认。
- 对 URL、文件、代码执行等高危工具做沙箱。
- 记录完整 trace，支持事后审计。

## 5. 可观测性 Trace 字段（必须会设计）

LLM 应用排障必须能还原一次请求的完整链路。

建议记录：

- 请求信息：`request_id/user_id/tenant_id/session_id/model/prompt_version`。
- 输入输出：脱敏后的 user query、最终 answer、引用 doc ids。
- RAG：query rewrite、召回 doc ids、dense/BM25/rerank 分数、过滤原因。
- Agent：每一步 tool name、arguments、observation 摘要、错误和重试。
- Token 与成本：prompt tokens、completion tokens、embedding tokens、单次成本。
- 延迟拆分：queue、retrieval、rerank、prefill、decode、tool、postprocess。
- 安全：命中的策略、拦截原因、人工审核标记。

注意：

- 日志要脱敏，不能把密钥、PII、完整私有文档直接打到普通日志。
- trace_id 要贯穿 API、检索、模型、工具服务。
- 线上问题优先看失败样本，不要只看平均指标。

## 6. 异步任务与队列（应用岗常问，简化版高频实现）

适合异步化的任务：

- 大文档解析、OCR、embedding 入库、索引构建。
- 长耗时 Agent 任务、批量报告生成。
- 离线评测、A/B 数据聚合、反馈学习。

面试掌握边界：

- **必须能实现简化版**：任务状态机、内存队列/生产者消费者、worker 消费、失败重试、幂等 key、任务取消标记。
- **必须讲清原理**：Redis Stream、Kafka、RabbitMQ、Celery、延迟队列、死信队列、ack/retry、幂等、顺序性、削峰、背压。
- **不用现场实现**：真正分布式 MQ、broker 存储、consumer group 协议、Kafka rebalance、Exactly-once 完整实现。

设计要点：

- API 层返回 task_id，前端轮询或 WebSocket/SSE 接收进度。
- 队列消息必须幂等，消费者失败可重试。
- 任务状态机：`pending/running/succeeded/failed/canceled`。
- 大任务拆分子任务，支持断点续跑。
- 对用户可见的长任务要提供取消能力和部分结果。
- worker 要有超时、最大重试次数、死信队列和告警。
- 任务 payload 不要塞大文件本体，只放对象存储 URL、版本号、hash 和必要 metadata。

典型面试题：

```text
用户上传一个 200 页 PDF，要做解析、OCR、embedding、索引入库，接口怎么设计？
失败了怎么重试？
重复上传怎么避免重复处理？
用户刷新页面如何看到进度？
任务卡住怎么发现？
```

推荐回答：

1. 上传接口只做鉴权、存储文件、计算 hash、创建 task，立即返回 `task_id`。
2. 后台 worker 分阶段执行：解析 PDF -> OCR/表格抽取 -> chunk -> embedding -> 写向量库 -> 切换索引状态。
3. 每个阶段更新 task 状态和 progress，前端用轮询、SSE 或 WebSocket 查看进度。
4. 用 `file_hash + tenant_id + parser_version` 做幂等 key，避免重复入库。
5. 失败任务按错误类型重试；超过次数进入 dead letter，并保留错误原因供人工排查。
6. worker 心跳和任务更新时间用于发现卡死任务，超时后重试或标记失败。

### 6.1 简化异步任务队列实现

```python
import time
import uuid
from dataclasses import dataclass, field
from queue import Queue
from threading import Lock, Thread
from typing import Any, Callable


@dataclass
class Task:
    id: str
    payload: dict[str, Any]
    idempotency_key: str | None = None
    status: str = "pending"
    retries: int = 0
    error: str | None = None
    result: dict[str, Any] | None = None
    canceled: bool = False
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


class TaskQueue:
    """面试版内存任务队列。

    生产环境要替换为 Redis Stream/Kafka/RabbitMQ/Celery，并把 task 状态落库。
    """

    def __init__(self, max_retries: int = 3):
        self.queue: Queue[str] = Queue()
        self.tasks: dict[str, Task] = {}
        self.idempotency_index: dict[str, str] = {}
        self.max_retries = max_retries
        self.lock = Lock()

    def submit(self, payload: dict[str, Any], idempotency_key: str | None = None) -> str:
        with self.lock:
            if idempotency_key and idempotency_key in self.idempotency_index:
                return self.idempotency_index[idempotency_key]

            task_id = str(uuid.uuid4())
            task = Task(id=task_id, payload=payload, idempotency_key=idempotency_key)
            self.tasks[task_id] = task
            if idempotency_key:
                self.idempotency_index[idempotency_key] = task_id

        self.queue.put(task_id)
        return task_id

    def get_status(self, task_id: str) -> Task | None:
        with self.lock:
            return self.tasks.get(task_id)

    def cancel(self, task_id: str) -> bool:
        with self.lock:
            task = self.tasks.get(task_id)
            if task is None or task.status in {"succeeded", "failed"}:
                return False
            task.canceled = True
            task.status = "canceled"
            task.updated_at = time.time()
            return True

    def _mark(self, task: Task, status: str, error: str | None = None) -> None:
        task.status = status
        task.error = error
        task.updated_at = time.time()

    def worker_loop(self, handler: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        while True:
            task_id = self.queue.get()
            try:
                with self.lock:
                    task = self.tasks[task_id]
                    if task.canceled:
                        continue
                    self._mark(task, "running")

                try:
                    result = handler(task.payload)
                    with self.lock:
                        if not task.canceled:
                            task.result = result
                            self._mark(task, "succeeded")
                except Exception as exc:
                    with self.lock:
                        task.retries += 1
                        task.error = str(exc)
                        if task.retries <= self.max_retries and not task.canceled:
                            self._mark(task, "pending", error=str(exc))
                            self.queue.put(task_id)
                        else:
                            self._mark(task, "failed", error=str(exc))
            finally:
                self.queue.task_done()


def start_worker(task_queue: TaskQueue, handler: Callable[[dict[str, Any]], dict[str, Any]]) -> Thread:
    thread = Thread(target=task_queue.worker_loop, args=(handler,), daemon=True)
    thread.start()
    return thread
```

### 6.2 生产环境队列机制

| 机制 | 要解决的问题 | 面试回答要点 |
| --- | --- | --- |
| ACK | 消息处理成功后确认 | worker 成功落库后再 ack，失败不 ack 或显式 retry |
| Retry | 临时失败恢复 | 区分可重试错误和不可重试错误，设置最大次数 |
| Dead Letter Queue | 失败任务沉淀 | 超过重试次数进入 DLQ，人工或离线任务处理 |
| Idempotency | 重复投递/重复点击 | 用业务唯一键去重，写库用 upsert 或状态机保护 |
| Delay Queue | 延迟重试/定时任务 | 指数退避，避免瞬时故障时打爆下游 |
| Backpressure | 下游处理不过来 | 限制入队、降级、扩容 worker、按租户限流 |
| Ordering | 顺序要求 | 同一业务 key 进入同一分区，减少跨分区顺序依赖 |
| Heartbeat | 发现卡死 worker | 定期更新 lease/updated_at，超时任务重新调度 |

选型建议：

- **Celery/RQ**：Python 项目快速落地异步任务，适合解析、OCR、embedding 等后台任务。
- **Redis Stream**：轻量消息流，适合中小规模任务队列和 consumer group。
- **RabbitMQ**：传统可靠队列、路由能力强，适合复杂消息分发。
- **Kafka**：高吞吐日志流，适合事件管道和大规模消费，不适合当作简单 RPC 队列的唯一组件。

一句话结论：

```text
异步任务与队列不需要现场实现工业级 MQ，但需要能写出一个简化任务队列，并能讲清生产环境如何用 Redis/Kafka/Celery 做可靠化。
```

## 7. 成本优化清单

- 模型路由：简单任务走小模型，复杂任务走大模型。
- Prompt 压缩：裁剪历史、压缩检索上下文、复用系统 prompt。
- 缓存：embedding、retrieval、response、prompt prefix。
- Rerank 控制：召回多、重排少；对低价值请求跳过重排。
- 输出控制：设置 max tokens，避免模型啰嗦。
- 批处理：embedding 批量化、推理 continuous batching。
- 量化/蒸馏：在可接受质量下降内降低推理成本。

---

# 八、多模态大模型应用技术栈

## 1. 多模态基础链路（必须会讲）

多模态应用不是只把图片丢给模型，核心是“模态解析 + 对齐 + 检索/推理 + 可验证输出”。

常见输入：

- 图像：截图、商品图、票据、医学影像、工业质检图。
- 文档：PDF、扫描件、PPT、表格、合同。
- 音频：语音识别、会议纪要、客服录音。
- 视频：关键帧抽取、字幕、时间轴问答。

典型链路：

1. 预处理：格式转换、压缩、切页、切帧、OCR/ASR。
2. 表征：图像 embedding、文本 embedding、版面结构、时间戳。
3. 检索：文本检索、图文跨模态检索、metadata filter。
4. 推理：VLM 直接理解，或 OCR/ASR 结果 + LLM 分析。
5. 输出：结构化字段、引用页码/框选区域/时间戳。
6. 评测：字段准确率、定位准确率、幻觉率、人工抽检。

应用岗重点：

- 知道什么时候用 VLM，什么时候用 OCR/ASR + LLM 更稳定。
- 能设计文件解析、异步任务、结果校验、成本控制。
- 能处理图片过大、PDF 页数多、视频太长、隐私数据等工程问题。

## 2. 图像理解 / VLM（必须会讲）

VLM 常见结构：

- Vision encoder：把图片切 patch 后编码成视觉 token。
- Projector/Adapter：把视觉特征映射到 LLM hidden space。
- LLM decoder：结合文本 prompt 生成回答。

关键机制：

- 图片会消耗上下文 token 或单独的视觉 token 预算。
- 分辨率越高，细节越好，但成本和延迟越高。
- 小文字、表格、坐标定位通常需要 OCR 或高分辨率裁剪辅助。

常见追问：

- **为什么 VLM 看错字**：视觉 token 压缩损失，小字像素不足，OCR 能力弱。
- **如何做截图问答**：先 OCR/布局解析，再把关键区域和文本交给 VLM/LLM。
- **如何降低成本**：缩略图粗判，必要时裁剪局部高分辨率二次识别。

## 3. 多模态 RAG（应用岗重点）

文档问答推荐保存多种粒度：

- 页面级：页码、页面截图、页面全文 OCR。
- 块级：标题、段落、表格、图片 caption。
- 区域级：bbox、表格单元格、图中对象。

检索策略：

- 文本问题优先走 OCR 文本 / caption 的 BM25 + dense。
- 图片找图片走 image embedding。
- 图文混合问题走 CLIP 类跨模态 embedding 或 VLM rerank。
- 最终回答必须带页码、来源、必要时带 bbox。

表格与票据：

- OCR 后要做字段规范化，如日期、金额、币种、税号。
- 金额、数量、比例等字段需要规则校验。
- 抽取结果用 JSON Schema，失败时返回缺失字段而不是编造。

## 4. 音频与视频应用（讲清原理）

音频链路：

```text
音频切分 -> VAD 去静音 -> ASR -> 标点/说话人分离 -> 摘要/质检/检索
```

视频链路：

```text
抽关键帧 -> OCR/画面 caption -> ASR 字幕 -> 时间戳对齐 -> 检索问答/总结
```

工程要点：

- 长音视频必须异步处理。
- 保留时间戳，答案能跳转到证据片段。
- ASR 错误会传递给 LLM，关键实体要做词表纠错。
- 视频不宜逐帧送 VLM，要用镜头切分、关键帧和字幕降低成本。

## 5. 多模态评测

- OCR：字符准确率、字段准确率、表格结构准确率。
- 图像问答：答案准确率、定位准确率、拒答准确率。
- 文档抽取：字段 F1、金额/日期 exact match、schema valid rate。
- 音频：WER/CER、说话人分离 DER、摘要事实一致性。
- 视频：事件召回率、时间戳误差、跨片段问答准确率。

---

# 九、LeetCode 与 AI Coding 备考要求

真实考察重点：

- **LeetCode / 基础 coding**：仍是多数技术面最稳定的筛选项，目标是 Medium 稳定通过，而不是卷 Hard。
- **AI Coding**：越来越常见，重点看能否借助 AI 快速交付、审查、测试和调试，而不是只会复制模型输出。
- **工程小题**：限流、缓存、任务队列、JSON 解析、文件处理、API 设计，比现场写 Transformer 更贴应用开发岗。
- **大模型专项**：多数以问答和系统设计深挖为主，围绕 RAG、Agent、Prompt、评测、安全、延迟、成本、线上事故排查。
- **底层 LLM 代码**：建议学习阶段实现一遍，但现场完整编码概率低；面试价值主要体现在讲原理、定位问题和做工程取舍。

## 1. LeetCode 权重（应用开发岗）

目标不是刷到算法竞赛水平，而是保证中等题稳定写对、边界清楚、复杂度能讲。

必须熟练：

- 数组/字符串：双指针、滑动窗口、前缀和、差分。
- 哈希表：去重、计数、Two Sum 变体、分组。
- 栈/队列：单调栈、括号匹配、滑动窗口最大值。
- 链表：反转、快慢指针、合并、环检测。
- 二叉树：DFS/BFS、最近公共祖先、层序遍历。
- 堆：TopK、合并 K 路、有序流。
- 二分：答案二分、旋转数组、边界查找。
- 动态规划：一维 DP、背包基础、最长递增子序列、编辑距离了解。
- 图：BFS 最短路、拓扑排序、并查集。

刷题要求：

- Easy 要快，Medium 要稳，Hard 只挑高频理解。
- 每题说清复杂度、边界、为什么不会死循环。
- 代码风格要像工程代码：命名清晰、少全局变量、处理空输入。

## 2. 大模型应用岗高频算法题型

- TopK：日志、检索结果、热门 query。
- LRU/LFU：缓存设计。
- Trie：敏感词、自动补全、路由匹配。
- 并发/异步：生产者消费者、限流、任务队列。
- 字符串解析：JSON 片段提取、模板变量替换、日志解析。
- 图搜索：工具依赖、工作流 DAG、任务调度。
- 区间合并：时间窗口、token span、文档 chunk 合并。

必须能现场写：

- LRU Cache。
- TopK frequent。
- 滑动窗口限流。
- 括号/JSON 简化校验。
- BFS/DFS 模板。
- 二分查找左右边界。

### 2.1 LRU Cache

适用场景：embedding cache、response cache、最近会话缓存。核心是 `get/put` 都要 `O(1)`。

```python
class ListNode:
    """双向链表节点。

    key 用于淘汰尾节点时能从哈希表中删除对应项；
    value 是缓存值；
    prev/next 用于 O(1) 移动节点。
    """

    def __init__(self, key: int = 0, value: int = 0):
        self.key = key
        self.value = value
        self.prev: "ListNode | None" = None
        self.next: "ListNode | None" = None


class LRUCache:
    """哈希表 + 双向链表实现 LRU。

    最近使用的节点放在链表头部，最久未使用的节点放在链表尾部。
    get/put 时间复杂度 O(1)，空间复杂度 O(capacity)。
    """

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")

        self.capacity = capacity
        self.cache: dict[int, ListNode] = {}

        # 使用哨兵节点避免处理空链表、头尾节点等边界。
        self.head = ListNode()
        self.tail = ListNode()
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node: ListNode) -> None:
        """把 node 从链表中摘除。"""
        prev_node = node.prev
        next_node = node.next
        prev_node.next = next_node
        next_node.prev = prev_node

    def _add_to_front(self, node: ListNode) -> None:
        """把 node 插到头部，表示最近使用。"""
        first = self.head.next
        node.prev = self.head
        node.next = first
        self.head.next = node
        first.prev = node

    def _move_to_front(self, node: ListNode) -> None:
        """访问或更新节点后，把它移动到头部。"""
        self._remove(node)
        self._add_to_front(node)

    def get(self, key: int) -> int:
        node = self.cache.get(key)
        if node is None:
            return -1
        self._move_to_front(node)
        return node.value

    def put(self, key: int, value: int) -> None:
        node = self.cache.get(key)
        if node is not None:
            node.value = value
            self._move_to_front(node)
            return

        new_node = ListNode(key, value)
        self.cache[key] = new_node
        self._add_to_front(new_node)

        if len(self.cache) > self.capacity:
            # tail.prev 是真实的最久未使用节点。
            lru = self.tail.prev
            self._remove(lru)
            del self.cache[lru.key]
```

### 2.2 TopK Frequent

适用场景：热门 query、日志频次、召回结果截断。面试常用 `Counter + heap`。

```python
from collections import Counter
import heapq


def top_k_frequent(nums: list[int], k: int) -> list[int]:
    """返回出现频率最高的 k 个元素。

    时间复杂度：O(n log k)，适合 k 远小于不同元素数量的场景。
    空间复杂度：O(m)，m 是不同元素数量。
    """
    if k <= 0:
        return []

    freq = Counter(nums)
    min_heap: list[tuple[int, int]] = []

    for num, count in freq.items():
        # 堆中保留 k 个最高频元素；堆顶是当前 topK 中频率最低的。
        heapq.heappush(min_heap, (count, num))
        if len(min_heap) > k:
            heapq.heappop(min_heap)

    # 题目通常不要求顺序；如果要按频率降序，最后排序即可。
    min_heap.sort(reverse=True)
    return [num for count, num in min_heap]
```

桶排序版本适合追问 `O(n)`：

```python
def top_k_frequent_bucket(nums: list[int], k: int) -> list[int]:
    if k <= 0:
        return []

    freq = Counter(nums)
    buckets: list[list[int]] = [[] for _ in range(len(nums) + 1)]
    for num, count in freq.items():
        buckets[count].append(num)

    ans = []
    for count in range(len(buckets) - 1, 0, -1):
        for num in buckets[count]:
            ans.append(num)
            if len(ans) == k:
                return ans
    return ans
```

### 2.3 滑动窗口限流

适用场景：API 限流、用户级调用频控、工具调用保护。核心是只保留窗口内的请求时间戳。

```python
import time
from collections import deque


class SlidingWindowRateLimiter:
    """滑动窗口限流器。

    在任意 window_seconds 时间窗口内，最多允许 max_requests 次请求。
    单机内存版适合面试；生产环境需要 Redis/Lua 或网关限流。
    """

    def __init__(self, max_requests: int, window_seconds: float):
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("max_requests and window_seconds must be positive")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.timestamps = deque()

    def allow(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        window_start = now - self.window_seconds

        # 清理窗口外请求，保证队列里只剩最近 window_seconds 内的时间戳。
        while self.timestamps and self.timestamps[0] <= window_start:
            self.timestamps.popleft()

        if len(self.timestamps) >= self.max_requests:
            return False

        self.timestamps.append(now)
        return True
```

追问点：

- 单机版在多进程/多实例下不准，生产通常用 Redis sorted set 或 Lua 保证原子性。
- 高并发下还要区分用户维度、租户维度、接口维度和模型维度。

### 2.4 括号 / JSON 简化校验

括号匹配是栈模板；JSON 简化校验常考字符串扫描、栈和引号状态。

```python
def is_valid_parentheses(s: str) -> bool:
    """校验括号是否合法。

    只处理 (), [], {} 三类括号。
    时间复杂度 O(n)，空间复杂度 O(n)。
    """
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []

    for ch in s:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
        else:
            # 如果题目保证全是括号，可以改成 return False。
            continue

    return not stack
```

简化 JSON 括号校验：忽略字符串内部的括号，处理转义字符。

```python
def is_json_brackets_balanced(text: str) -> bool:
    """简化 JSON 结构校验。

    只检查 {}, [] 是否配平，并跳过字符串中的括号。
    不校验逗号、冒号、数字、true/false/null 等完整 JSON 语法。
    """
    pairs = {"}": "{", "]": "["}
    stack = []
    in_string = False
    escaped = False

    for ch in text:
        if escaped:
            escaped = False
            continue

        if ch == "\\" and in_string:
            escaped = True
            continue

        if ch == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if ch in "{[":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()

    return not in_string and not stack
```

### 2.5 BFS / DFS 模板

适用场景：树遍历、图搜索、工具依赖、工作流 DAG、最短步数。

```python
from collections import deque


def bfs_shortest_path(graph: dict[int, list[int]], start: int, target: int) -> int:
    """无权图最短路径长度。

    graph: 邻接表，例如 {1: [2, 3], 2: [4]}。
    返回 start 到 target 的最少边数；不可达返回 -1。
    """
    if start == target:
        return 0

    queue = deque([(start, 0)])
    visited = {start}

    while queue:
        node, dist = queue.popleft()
        for nei in graph.get(node, []):
            if nei in visited:
                continue
            if nei == target:
                return dist + 1
            visited.add(nei)
            queue.append((nei, dist + 1))

    return -1
```

```python
def dfs_traverse(graph: dict[int, list[int]], start: int) -> list[int]:
    """迭代版 DFS，避免递归深度问题。"""
    visited = set()
    order = []
    stack = [start]

    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        order.append(node)

        # 反向压栈可以让遍历顺序更接近递归版从左到右。
        for nei in reversed(graph.get(node, [])):
            if nei not in visited:
                stack.append(nei)

    return order
```

二叉树 DFS 模板：

```python
class TreeNode:
    def __init__(self, val: int = 0, left: "TreeNode | None" = None, right: "TreeNode | None" = None):
        self.val = val
        self.left = left
        self.right = right


def inorder(root: TreeNode | None) -> list[int]:
    """二叉树中序遍历：left -> root -> right。"""
    ans = []

    def dfs(node: TreeNode | None) -> None:
        if node is None:
            return
        dfs(node.left)
        ans.append(node.val)
        dfs(node.right)

    dfs(root)
    return ans
```

### 2.6 二分查找左右边界

适用场景：有序数组查找、日志时间范围、版本号边界、答案二分。核心是使用左闭右开区间 `[left, right)`，减少死循环。

```python
def lower_bound(nums: list[int], target: int) -> int:
    """返回第一个 >= target 的位置。

    如果所有元素都小于 target，返回 len(nums)。
    """
    left, right = 0, len(nums)
    while left < right:
        mid = left + (right - left) // 2
        if nums[mid] < target:
            left = mid + 1
        else:
            right = mid
    return left


def upper_bound(nums: list[int], target: int) -> int:
    """返回第一个 > target 的位置。

    如果所有元素都 <= target，返回 len(nums)。
    """
    left, right = 0, len(nums)
    while left < right:
        mid = left + (right - left) // 2
        if nums[mid] <= target:
            left = mid + 1
        else:
            right = mid
    return left


def search_range(nums: list[int], target: int) -> list[int]:
    """LeetCode 34：在排序数组中查找元素的第一个和最后一个位置。"""
    left = lower_bound(nums, target)
    if left == len(nums) or nums[left] != target:
        return [-1, -1]

    # 最后一个 target 的位置 = 第一个 > target 的位置 - 1。
    right = upper_bound(nums, target) - 1
    return [left, right]
```

## 3. AI Coding 面试能力要求

AI Coding 不只是“会让模型写代码”，而是能把 AI 当副驾驶交付可维护结果。

面试会观察：

- 需求澄清：主动问输入输出、边界、性能、错误处理。
- 任务拆解：把大任务拆成可验证小步。
- Prompt 能力：给 AI 足够上下文、约束和验收标准。
- 代码审查：能发现 AI 生成代码里的隐性 bug。
- 测试意识：补单元测试、边界测试、回归测试。
- 调试能力：读报错、定位根因，而不是反复让 AI 猜。
- 工程整合：遵守现有项目结构、风格、依赖和 API 合同。

推荐练习：

1. 给一个小需求，让 AI 生成代码，你负责审查并修到可运行。
2. 给一个失败测试，让 AI 辅助定位，但最终自己解释根因。
3. 给一段脏代码，要求重构并补测试。
4. 给一个 RAG/Agent 小项目，要求 2 小时内做出 API、日志、错误处理和 README。

## 4. AI Coding 使用边界

可以依赖 AI：

- 生成样板代码、测试样例、文档草稿。
- 辅助查 API 用法、解释报错、提出排障路径。
- 快速比较方案优缺点。

必须自己把关：

- 安全权限、数据隐私、异常兜底。
- 复杂业务规则和边界条件。
- 性能瓶颈与并发一致性。
- 依赖版本、许可证、线上兼容性。
- 最终代码是否真的跑过测试。

面试关键句：

```text
AI 可以提高编码速度，但我会用测试、日志、类型、代码审查和小步提交把结果约束在可验证范围内。
```

---

# 十、高频编码实现清单

## 1. Softmax（数值稳定）

```python
def stable_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    x = x - x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)
```

## 2. 余弦相似度 TopK

```python
def cosine_topk(query: np.ndarray, docs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    query = query / (np.linalg.norm(query) + 1e-12)
    docs = docs / (np.linalg.norm(docs, axis=1, keepdims=True) + 1e-12)
    scores = docs @ query
    idx = np.argpartition(-scores, kth=min(k, len(scores) - 1))[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx, scores[idx]
```

## 3. 流式输出包装

```python
def stream_text(chunks):
    """把模型流式 chunk 统一转成文本片段。"""
    for chunk in chunks:
        delta = chunk.get("delta") or chunk.get("choices", [{}])[0].get("delta", {})
        text = delta.get("content", "")
        if text:
            yield text
```

## 4. 指数退避重试

```python
import random
import time


def retry_with_backoff(func, max_retries: int = 3, base_delay: float = 0.5):
    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            return func()
        except Exception as exc:
            last_exc = exc
            if attempt == max_retries:
                break
            sleep_s = base_delay * (2**attempt) + random.random() * 0.1
            time.sleep(sleep_s)
    raise last_exc
```

## 5. 简化限流器

```python
import time
from collections import deque


class SlidingWindowRateLimiter:
    def __init__(self, max_requests: int, window_seconds: float):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.timestamps = deque()

    def allow(self) -> bool:
        now = time.time()
        while self.timestamps and now - self.timestamps[0] > self.window_seconds:
            self.timestamps.popleft()
        if len(self.timestamps) >= self.max_requests:
            return False
        self.timestamps.append(now)
        return True
```

## 6. LRU Cache（应用岗现场高频）

```python
from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.cache = OrderedDict()

    def get(self, key: str) -> str | None:
        if key not in self.cache:
            return None
        self.cache.move_to_end(key)
        return self.cache[key]

    def put(self, key: str, value: str) -> None:
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
```

LLM 应用场景：

- embedding cache：`hash(text + model_name) -> vector`。
- retrieval cache：`hash(query + filters + index_version) -> doc_ids`。
- prompt/response cache：适合确定性、低时效任务。

## 7. Embedding 批处理（业务实现训练）

```python
def batch_iter(items: list[str], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def embed_documents(embed_fn, documents: list[str], batch_size: int = 32) -> list[list[float]]:
    """embed_fn 接收 list[str]，返回 list[list[float]]。"""
    all_embeddings = []
    for batch in batch_iter(documents, batch_size):
        if not batch:
            continue
        embeddings = embed_fn(batch)
        if len(embeddings) != len(batch):
            raise ValueError("embedding count does not match input count")
        all_embeddings.extend(embeddings)
    return all_embeddings
```

工程追问：

- 批量太小吞吐低，批量太大容易超时或超过模型 token 限制。
- 需要按 token 数分 batch，而不是只按文档条数。
- 入库任务要记录失败文档，支持断点重试。

## 8. 简化 Schema 校验（业务高频实现）

```python
def validate_required_fields(obj: dict, schema: dict[str, type]) -> tuple[bool, str]:
    for field, expected_type in schema.items():
        if field not in obj:
            return False, f"missing field: {field}"
        if not isinstance(obj[field], expected_type):
            return False, f"field {field} expected {expected_type.__name__}"
    return True, ""
```

工具调用场景不能只做 JSON parse，还要做字段、类型、枚举、权限和业务规则校验。

---

# 十一、面试快速复盘表

| 模块 | 编码/实现要求 | 必会原理 | 常见坑 |
| --- | --- | --- | --- |
| LeetCode | 现场高频：TopK、LRU、二分、BFS/DFS、滑动窗口 | 复杂度、边界、可维护实现 | 只背模板、不解释取舍 |
| AI Coding | 现场高频：测试、调试、重构、小项目集成 | 需求澄清、上下文提供、代码审查 | 盲信 AI 输出、不跑测试 |
| RAG | 业务高频：FAISS 检索、BM25、MMR、RRF | 入库、chunk、rerank、混合检索、上下文压缩 | chunk 过大、无评测、权限过滤缺失、引用不准 |
| Agent | 业务高频：ReAct、工具 JSON 解析 | tool schema、trace、权限 | prompt injection、循环调用 |
| Prompt/评测/安全 | 业务高频：JSON 解析重试、schema 校验 | LLM-as-Judge、faithfulness、prompt injection 防护 | 把 prompt 当安全边界、无版本回归 |
| 工程 | 现场/业务高频：限流、重试、缓存、LRU、批处理、简化任务队列 | SLA、容量估算、可观测性、异步队列、幂等与 DLQ | 无超时、无审计、成本失控、日志泄露、重复处理 |
| 推理 | 理解训练：KV Cache、采样 | prefill/decode、PagedAttention、continuous batching、speculative decoding | batch EOS、top-p 维度错误、只看平均延迟 |
| 微调 | 理解训练：LoRA、SFT loop | SFT/RLHF/DPO、QLoRA、loss mask、数据质量 | 训练用户输入、模板不一致、无 baseline 评测 |
| 多模态 | 业务设计为主：OCR/ASR 后处理、结构化抽取 | VLM、图文检索、文档解析、时间戳对齐 | 小字识别差、页码/bbox 丢失、成本过高 |
| Attention/RoPE | 理解训练：MHA、Causal、Cross、GQA、RoPE | `QK^T/sqrt(d)`、mask、复杂度、相对位置 | mask 维度、fp16 `-inf`、KV Cache 位置 |

真实优先级建议：

| 优先级 | 学习内容 | 目标 |
| --- | --- | --- |
| P0 | LeetCode Medium、AI Coding、工程小题 | 现场能写、能跑、能解释 |
| P1 | RAG、Agent、Prompt、评测、安全、系统设计 | 项目能讲深，能排障，能做取舍 |
| P2 | 推理优化、微调、多模态应用 | 能解释机制，能结合业务选型 |
| P3 | Transformer/RoPE/LoRA 等底层实现 | 学习阶段实现一遍，用于理解和深挖兜底 |
