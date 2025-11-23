# Implementation Roadmap

## Overview

This document outlines the phased implementation plan for the Memory-First Agent SDK.

---

## Phase 0: Foundation (Week 1-2)

### Goals
- Set up project infrastructure
- Define core abstractions
- Establish testing patterns

### Tasks

#### 0.1 Project Setup
```bash
memory-agents/
├── src/
│   └── memory_agents/
│       ├── __init__.py
│       ├── core/           # Core abstractions
│       ├── engine/         # Memory Engine
│       ├── sdk/            # Agent SDK
│       ├── backends/       # LLM backends
│       └── integrations/   # LangGraph, etc.
├── tests/
├── docs/
├── examples/
├── pyproject.toml
└── README.md
```

#### 0.2 Core Types
```python
# memory_agents/core/types.py

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional

class MemoryType(Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    WORKING = "working"

class MemoryScope(Enum):
    USER = "user"
    PROJECT = "project"
    ORG = "org"

@dataclass
class Memory:
    id: str
    scope: MemoryScope
    scope_id: str
    type: MemoryType
    content: str
    embedding: list[float]
    importance: float
    created_at: datetime
    accessed_at: datetime
    expires_at: Optional[datetime]
    source: str
    metadata: dict
```

#### 0.3 Testing Infrastructure
- pytest setup with async support
- Mock LLM backend for testing
- In-memory storage backend for tests

### Deliverables
- [ ] Repository structure
- [ ] Core type definitions
- [ ] CI/CD pipeline
- [ ] Basic README

---

## Phase 1: Memory Engine MVP (Week 3-5)

### Goals
- Implement core Memory Engine functionality
- Support basic write/retrieve/consolidate operations
- PostgreSQL + pgvector backend

### Tasks

#### 1.1 Storage Backend Interface
```python
# memory_agents/engine/storage/base.py

from abc import ABC, abstractmethod

class MemoryStore(ABC):
    @abstractmethod
    async def insert(self, memory: Memory) -> None: ...

    @abstractmethod
    async def update(self, memory: Memory) -> None: ...

    @abstractmethod
    async def delete(self, memory_id: str) -> None: ...

    @abstractmethod
    async def get(self, memory_id: str) -> Optional[Memory]: ...

    @abstractmethod
    async def vector_search(
        self, scope: MemoryScope, scope_id: str,
        embedding: list[float], k: int,
    ) -> list[Memory]: ...
```

#### 1.2 PostgreSQL Implementation
```python
# memory_agents/engine/storage/postgres.py

class PostgresMemoryStore(MemoryStore):
    def __init__(self, connection_string: str):
        self.pool = asyncpg.create_pool(connection_string)

    async def vector_search(self, ...):
        query = """
        SELECT * FROM memories
        WHERE scope = $1 AND scope_id = $2
        ORDER BY embedding <=> $3
        LIMIT $4
        """
        return await self.pool.fetch(query, ...)
```

#### 1.3 Memory Engine Core
```python
# memory_agents/engine/engine.py

class MemoryEngine:
    def __init__(self, store: MemoryStore, embedder: Embedder):
        self.store = store
        self.embedder = embedder

    async def write_memory(self, ...) -> Memory: ...
    async def retrieve_memory(self, ...) -> list[Memory]: ...
    async def consolidate_memories(self, ...) -> ConsolidationResult: ...
    async def generate_prefix(self, ...) -> str: ...
```

#### 1.4 Embedding Service
- Support OpenAI embeddings
- Support local embeddings (sentence-transformers)
- Caching layer for embeddings

### Deliverables
- [ ] Memory Engine with PostgreSQL backend
- [ ] write_memory(), retrieve_memory()
- [ ] generate_prefix() for prompt injection
- [ ] Basic consolidation
- [ ] Unit tests (>80% coverage)

---

## Phase 2: Agent SDK (Week 6-8)

### Goals
- Implement MemoryAgent and MemoryGraph
- Built-in memory tools
- Integration with Claude, OpenAI, Llama

### Tasks

#### 2.1 MemoryAgent
```python
# memory_agents/sdk/agent.py

class MemoryAgent:
    def __init__(
        self,
        name: str,
        model: str,
        system_prompt: str | None = None,
        tools: list[Tool] | None = None,
        memory_profile: MemoryProfile | None = None,
    ):
        self.name = name
        self.model = model
        self.system_prompt = system_prompt
        self.tools = tools or []
        self.memory_profile = memory_profile or MemoryProfile.default()
        self._inject_memory_tools()

    async def run(self, user_id: str, input: str) -> AgentOutput:
        # 1. Retrieve relevant memories
        # 2. Inject into system prompt
        # 3. Execute agent loop
        # 4. Extract and persist new memories
        ...
```

#### 2.2 MemoryGraph
```python
# memory_agents/sdk/graph.py

class MemoryGraph:
    def __init__(self, state_schema: type[TypedDict]):
        self.state_schema = state_schema
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []

    def add_node(self, name: str, handler: Callable) -> "MemoryGraph": ...
    def add_edge(self, from_node: str, to_node: str) -> "MemoryGraph": ...
    def set_entry_point(self, node: str) -> "MemoryGraph": ...

    async def run(self, user_id: str, input: str) -> AgentState:
        # Memory injection and extraction happens automatically
        ...
```

#### 2.3 LLM Backends
```python
# memory_agents/backends/

class LLMBackend(ABC):
    @abstractmethod
    async def generate(self, messages: list[dict], **kwargs) -> str: ...

class ClaudeBackend(LLMBackend): ...
class OpenAIBackend(LLMBackend): ...
class VLLMBackend(LLMBackend): ...
```

#### 2.4 Built-in Memory Tools
- memory_read(query, scope, k)
- memory_write(content, type, importance)
- memory_forget(query, confirm)

### Deliverables
- [ ] MemoryAgent with memory tools
- [ ] MemoryGraph with state management
- [ ] Claude, OpenAI, vLLM backends
- [ ] Example: Support bot with memory
- [ ] Integration tests

---

## Phase 3: Observability & Dashboard (Week 9-10)

### Goals
- Memory analytics and debugging
- Usage dashboards
- Memory browser UI

### Tasks

#### 3.1 Memory Events
```python
# memory_agents/observability/events.py

class MemoryEvent:
    type: str  # retrieved, written, consolidated, expired
    memory_id: str
    user_id: str
    timestamp: datetime
    metadata: dict

class EventEmitter:
    def emit(self, event: MemoryEvent): ...
    def on(self, event_type: str, callback: Callable): ...
```

#### 3.2 Analytics
```python
# memory_agents/observability/analytics.py

class MemoryAnalytics:
    async def get_stats(self, user_id: str) -> dict:
        return {
            "total_memories": ...,
            "by_type": {...},
            "retrieval_hit_rate": ...,
            "avg_importance": ...,
        }

    async def get_timeline(self, user_id: str, days: int) -> list[dict]: ...
```

#### 3.3 Dashboard
- FastAPI backend for analytics API
- React frontend for visualization
- Memory browser (view, edit, delete)

### Deliverables
- [ ] Event emitter and handlers
- [ ] Analytics API
- [ ] Basic dashboard UI
- [ ] Memory browser

---

## Phase 4: vLLM Integration (Week 11-14)

### Goals
- Per-user memory prefix caching
- Integrate with vLLM's prefix caching
- Explore memory-aware attention

### Tasks

#### 4.1 Memory Prefix Cache
```python
# memory_agents/backends/vllm_memory.py

class VLLMMemoryBackend(VLLMBackend):
    def __init__(
        self,
        vllm_url: str,
        memory_engine: MemoryEngine,
        enable_prefix_caching: bool = True,
    ):
        self.vllm_url = vllm_url
        self.memory_engine = memory_engine
        self.enable_prefix_caching = enable_prefix_caching
        self.user_prefix_cache: dict[str, str] = {}

    async def generate(self, user_id: str, messages: list[dict], **kwargs):
        # Get or compute memory prefix
        prefix = await self._get_memory_prefix(user_id, messages)

        # Prepend to messages
        messages_with_memory = [
            {"role": "system", "content": prefix + messages[0]["content"]}
        ] + messages[1:]

        # Call vLLM with prefix caching enabled
        return await self._call_vllm(messages_with_memory, **kwargs)
```

#### 4.2 Prefix Cache Warming
```python
# Warm cache for active users

class PrefixCacheWarmer:
    async def warm_cache(self, user_ids: list[str]):
        """Pre-compute and cache memory prefixes for active users"""
        for user_id in user_ids:
            prefix = await self.memory_engine.generate_prefix(
                scope=MemoryScope.USER,
                scope_id=user_id,
                current_context="",  # Generic warm-up
            )
            self.prefix_cache[user_id] = prefix
```

#### 4.3 Memory-Aware Attention (Experimental)
```python
# Future: Custom attention backend

# vllm/attention/backends/memory_attn.py

class MemoryAttentionImpl(AttentionImpl):
    """
    Attention with cross-attention to external memory.

    This is experimental and requires vLLM modifications.
    """

    def forward(self, query, key, value, memory_keys=None, memory_values=None):
        # Self-attention
        self_out = self.self_attention(query, key, value)

        if memory_keys is not None:
            # Cross-attention to memory
            memory_out = self.cross_attention(query, memory_keys, memory_values)
            # Gated combination
            gate = torch.sigmoid(self.gate(query))
            return gate * self_out + (1 - gate) * memory_out

        return self_out
```

### Deliverables
- [ ] VLLMMemoryBackend with prefix caching
- [ ] Prefix cache warming
- [ ] Benchmark: throughput with memory
- [ ] Documentation: vLLM integration guide
- [ ] (Stretch) Memory attention prototype

---

## Phase 5: Production Hardening (Week 15-18)

### Goals
- Multi-tenant isolation
- Security and compliance
- Performance optimization

### Tasks

#### 5.1 Multi-Tenant Isolation
- Scope-based access control
- Resource limits per tenant
- Data encryption at rest

#### 5.2 Security
- API key authentication
- Rate limiting
- Audit logging
- Memory redaction API

#### 5.3 Performance
- Connection pooling
- Query optimization
- Embedding cache
- Memory compression

#### 5.4 Reliability
- Health checks
- Graceful degradation
- Backup and recovery
- Monitoring and alerting

### Deliverables
- [ ] Multi-tenant support
- [ ] Security features
- [ ] Performance benchmarks
- [ ] Operations runbook
- [ ] Production deployment guide

---

## Milestone Summary

| Phase | Duration | Key Deliverable |
|-------|----------|-----------------|
| 0: Foundation | 2 weeks | Project structure, core types |
| 1: Memory Engine | 3 weeks | PostgreSQL-backed memory store |
| 2: Agent SDK | 3 weeks | MemoryAgent, MemoryGraph |
| 3: Observability | 2 weeks | Analytics, dashboard |
| 4: vLLM Integration | 4 weeks | Prefix caching, benchmarks |
| 5: Production | 4 weeks | Security, reliability |

**Total: ~18 weeks** to production-ready Memory-First Agent SDK

---

## Success Metrics

### Phase 1-2 (MVP)
- Memory write/retrieve latency < 100ms p99
- 80%+ test coverage
- Working example: support bot with memory

### Phase 3 (Observability)
- Dashboard showing memory stats
- Event tracing for debugging
- Memory browser with edit capability

### Phase 4 (vLLM)
- < 10% throughput overhead with memory
- Prefix cache hit rate > 80%
- 50ms p99 for cached memory retrieval

### Phase 5 (Production)
- 99.9% uptime SLA
- SOC2 compliance ready
- Horizontal scaling to 1M users

---

## Team Requirements

| Role | Phase 1-2 | Phase 3-5 |
|------|-----------|-----------|
| Backend Engineer | 1 | 1-2 |
| ML/Inference Engineer | 0 | 1 |
| Frontend Engineer | 0 | 0.5 |
| DevOps/SRE | 0.5 | 0.5 |

**Minimum viable team:** 1-2 engineers for MVP (Phase 1-2)

---

## Open Questions

1. **Storage backend:** Start with Postgres+pgvector or go straight to Qdrant/Pinecone?
2. **LLM for reflection:** Use same model as agent or smaller model?
3. **vLLM fork:** Maintain our fork or contribute upstream?
4. **Pricing model:** Per-memory, per-user, or per-request?
5. **Open-source scope:** What's core vs. enterprise?
