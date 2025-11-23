# vLLM Architecture Analysis for Memory Integration

## Overview

This document analyzes vLLM's architecture to identify integration points for memory-aware inference.

---

## 1. vLLM V1 Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         LLM Engine                                   │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────────┐ │
│  │  Scheduler  │  │  Tokenizer  │  │  Structured Output Manager  │ │
│  └──────┬──────┘  └──────┬──────┘  └──────────────┬──────────────┘ │
│         │                │                        │                 │
│         ▼                ▼                        ▼                 │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                    Model Executor                             │  │
│  │  ┌────────────────────────────────────────────────────────┐  │  │
│  │  │                  GPU Model Runner                       │  │  │
│  │  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │  │  │
│  │  │  │ Input Batch  │  │  Attention   │  │  KV Cache    │ │  │  │
│  │  │  │  Processing  │  │  Backends    │  │  Manager     │ │  │  │
│  │  │  └──────────────┘  └──────────────┘  └──────────────┘ │  │  │
│  │  └────────────────────────────────────────────────────────┘  │  │
│  └──────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 2. Key Components for Memory Integration

### 2.1 Attention Layer (`vllm/attention/layer.py`)

The `Attention` class is the primary attention implementation:

```python
class Attention(nn.Module, AttentionLayerBase):
    """
    1. Store input key/value tensors in KV cache
    2. Perform (multi-head/multi-query/grouped-query) attention
    3. Return output tensor
    """

    def __init__(self, ...):
        # Backend selection
        self.attn_backend = get_attn_backend(...)
        impl_cls = self.attn_backend.get_impl_cls()
        self.impl = impl_cls(...)

        # KV cache binding
        self.kv_cache = [torch.tensor([]) for _ in range(pipeline_parallel_size)]
```

**Memory Integration Point**: The `forward()` method takes query, key, value and can be extended to accept additional memory tensors.

### 2.2 Attention Backends

Located in `vllm/attention/backends/`:

| Backend | File | Use Case |
|---------|------|----------|
| FlashAttention | `flash_attn.py` | High-performance CUDA |
| xFormers | `xformers.py` | Alternative CUDA |
| Triton | `triton_attn.py` | Custom kernels |
| MLA (Multi-Latent) | `mla/` | DeepSeek-style |

**Memory Integration Point**: Create `memory_attn.py` that adds cross-attention to external memory.

### 2.3 KV Cache Management

Key utilities in `vllm/attention/utils/`:

```python
# kv_sharing_utils.py
def validate_kv_sharing_target(current_layer, target_layer, context):
    """Validates KV sharing between layers"""

# kv_transfer_utils.py
def maybe_transfer_kv_layer(func):
    """Decorator for KV transfer in disaggregated serving"""
```

**Memory Integration Point**: Extend KV sharing to include "memory KV" that persists across requests.

### 2.4 Prefix Caching

vLLM supports automatic prefix caching (APC):

- Prefix blocks identified by hashing token content
- Cross-request sharing for common prefixes (system prompts)
- Block-level granularity with LRU eviction

**Memory Integration Point**: Treat per-user memory as a "virtual prefix" that gets cached.

---

## 3. Speculative Decoding Architecture

Located in `vllm/v1/spec_decode/`:

```
Speculative Decoding Flow:
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│ Draft Runner │────▶│   Propose    │────▶│Target Runner │
│ (small model)│     │   Tokens     │     │(verify batch)│
└──────────────┘     └──────────────┘     └──────────────┘
                            │
                            ▼
                     ┌──────────────┐
                     │  Rejection   │
                     │   Sampler    │
                     └──────────────┘
```

**Morph-Style Memory Speculation**:
- Instead of draft model, use memory-retrieved tokens as speculation
- If user's response likely uses similar patterns to past interactions, speculate on those
- Verify with full model, accept matching tokens

---

## 4. MLAAttention (Multi-Latent Attention)

New in vLLM for DeepSeek models:

```python
class MLAAttention(nn.Module, AttentionLayerBase):
    """
    Multi-Head Latent Attention
    - Uses compressed key/value representations
    - More efficient for long contexts
    """

    def forward(self, q, kv_c_normed, k_pe, output_shape=None):
        # kv_c_normed: compressed KV representation
        # This is conceptually similar to memory compression!
```

**Memory Integration Point**: MLA's compressed KV is analogous to compressed memory representations.

---

## 5. Integration Strategy: MemoryAttention Backend

### 5.1 Proposed Architecture

```python
# vllm/attention/backends/memory_attn.py

class MemoryAttentionBackend(AttentionBackend):
    """
    Attention backend with external memory integration
    """

    @staticmethod
    def get_impl_cls():
        return MemoryAttentionImpl


class MemoryAttentionImpl(AttentionImpl):
    """
    Attention implementation that:
    1. Performs standard self-attention on input
    2. Cross-attends to external memory vectors
    3. Gated combination of both outputs
    """

    def __init__(self, ...):
        self.memory_cross_attn = CrossAttention(...)
        self.gate = nn.Linear(hidden_size, 1)

    def forward(self, layer, query, key, value, kv_cache,
                attn_metadata, memory_keys=None, memory_values=None):

        # Standard self-attention
        self_attn_out = self.self_attention(query, key, value, kv_cache)

        if memory_keys is not None:
            # Cross-attention to memory
            memory_attn_out = self.memory_cross_attn(
                query, memory_keys, memory_values
            )

            # Gated combination
            gate = torch.sigmoid(self.gate(query))
            output = gate * self_attn_out + (1 - gate) * memory_attn_out
        else:
            output = self_attn_out

        return output
```

### 5.2 Memory Prefix Injection

```python
# At request level, inject memory as prefix

class MemoryAwareRequest:
    def __init__(self, user_id: str, prompt: str, memory_engine):
        # Retrieve user's memory
        memory_facts = memory_engine.retrieve(user_id, prompt)

        # Format as prefix
        self.memory_prefix = self._format_memory_prefix(memory_facts)

        # Full prompt = memory_prefix + user_prompt
        self.full_prompt = self.memory_prefix + prompt

    def _format_memory_prefix(self, facts):
        """
        Format memory as structured prefix:

        <memory>
        - User prefers Python over JavaScript
        - User is working on project: vllm-memory
        - Last discussed: KV cache optimization
        </memory>
        """
        return f"<memory>\n{facts}\n</memory>\n"
```

---

## 6. KV Cache Memory Extension

### 6.1 Persistent Memory KV

```python
class PersistentMemoryKVCache:
    """
    KV cache that persists user memory across requests
    """

    def __init__(self, max_users: int, memory_size_per_user: int):
        self.user_kv_cache = {}  # user_id -> (keys, values)
        self.max_users = max_users
        self.memory_size = memory_size_per_user

    def get_or_compute_memory_kv(self, user_id: str, memory_tokens: torch.Tensor):
        """
        Get cached memory KV or compute if not present
        Uses prefix caching semantics
        """
        if user_id in self.user_kv_cache:
            return self.user_kv_cache[user_id]

        # Compute KV for memory tokens
        keys, values = self._compute_kv(memory_tokens)

        # Cache with LRU eviction
        self._cache_with_eviction(user_id, keys, values)

        return keys, values
```

### 6.2 Integration with vLLM's Block Manager

```python
# Extend block allocation for memory

class MemoryAwareBlockManager:
    """
    Block manager that reserves blocks for memory
    """

    def __init__(self, block_size, num_gpu_blocks, memory_blocks_per_user):
        self.memory_blocks_per_user = memory_blocks_per_user
        self.user_memory_blocks = {}  # user_id -> list of block ids

    def allocate_memory_blocks(self, user_id: str) -> list[int]:
        """
        Allocate dedicated blocks for user memory
        These are never evicted during normal operation
        """
        if user_id not in self.user_memory_blocks:
            blocks = self._allocate_blocks(self.memory_blocks_per_user)
            self.user_memory_blocks[user_id] = blocks
        return self.user_memory_blocks[user_id]
```

---

## 7. Bottlenecks & Considerations

### 7.1 Memory Overhead

| Component | Memory Impact |
|-----------|---------------|
| Per-user memory KV | O(users × memory_size × layers × hidden_dim) |
| Memory cross-attention weights | O(layers × hidden_dim²) |
| Memory prefix storage | O(users × prefix_tokens × embedding_dim) |

**Mitigation**:
- Compress memory representations (like MLA)
- Share memory across layers (like GMU)
- Aggressive LRU eviction for inactive users

### 7.2 Latency Impact

| Operation | Additional Latency |
|-----------|-------------------|
| Memory retrieval | 10-50ms (vector DB) |
| Memory KV computation | ~10ms (if not cached) |
| Cross-attention | ~5-10% of total attention |

**Mitigation**:
- Async memory prefetch
- Aggressive prefix caching
- Speculative memory loading

### 7.3 Batching Challenges

Different users have different memory → variable memory prefix lengths.

**Solutions**:
1. **Pad to max**: Simple but wasteful
2. **Bucketed batching**: Group by similar memory sizes
3. **Variable-length attention**: Use masking (FlashAttention supports this)

---

## 8. Implementation Roadmap

### Phase 1: Orchestration Layer (No vLLM Mods)
- Memory Engine as separate service
- Inject memory as text prefix
- Use vLLM's existing prefix caching

### Phase 2: Custom Attention Backend
- Implement `MemoryAttentionBackend`
- Add cross-attention to external memory
- Register with vLLM's backend selector

### Phase 3: Persistent Memory KV
- Extend block manager for user memory
- Implement memory KV caching
- Add memory-aware scheduling

### Phase 4: Decoder-Level Integration
- Gated memory units (GMU-style)
- Memory attention heads
- Speculative decoding with memory

---

## 9. Relevant vLLM Files

```
vllm/
├── attention/
│   ├── layer.py                    # Attention, MLAAttention classes
│   ├── selector.py                 # Backend selection
│   ├── backends/
│   │   ├── abstract.py             # Base backend interface
│   │   ├── flash_attn.py           # FlashAttention impl
│   │   ├── registry.py             # Backend registration
│   │   └── mla/                    # Multi-Latent Attention
│   │       ├── common.py
│   │       └── flashinfer_mla.py
│   └── utils/
│       ├── kv_sharing_utils.py     # KV sharing validation
│       └── kv_transfer_utils.py    # PD disaggregation
├── v1/
│   ├── engine/                     # V1 engine
│   ├── worker/
│   │   └── gpu_model_runner.py     # Decode loop
│   ├── spec_decode/                # Speculative decoding
│   └── kv_cache_interface.py       # KV cache specs
└── model_executor/
    └── models/                     # Model implementations
```
