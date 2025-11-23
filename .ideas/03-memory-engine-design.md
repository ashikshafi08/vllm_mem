# Memory Engine Design Specification

## Overview

The Memory Engine is the core service that manages long-term agent memory. It's responsible for:
- Storing and retrieving memories per user/project/org
- Summarizing and consolidating memories
- Relevance scoring for retrieval
- Memory lifecycle management (TTL, importance decay)

---

## 1. Memory Types

### 1.1 Memory Taxonomy

| Type | Description | Example | Persistence |
|------|-------------|---------|-------------|
| **Episodic** | Specific interaction events | "User asked about vLLM on Nov 23" | Medium-term |
| **Semantic** | Extracted facts and knowledge | "User prefers Python" | Long-term |
| **Procedural** | Learned skills/patterns | "User's code style uses type hints" | Long-term |
| **Working** | Current session context | "Currently discussing KV cache" | Session |

### 1.2 Memory Schema

```python
from dataclasses import dataclass
from datetime import datetime
from typing import Optional
from enum import Enum

class MemoryType(Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    WORKING = "working"

class MemoryScope(Enum):
    USER = "user"           # Per-user memory
    PROJECT = "project"     # Per-project memory
    ORG = "org"             # Organization-wide memory
    GLOBAL = "global"       # Cross-tenant (e.g., learned patterns)

@dataclass
class Memory:
    id: str
    scope: MemoryScope
    scope_id: str           # user_id, project_id, or org_id
    type: MemoryType
    content: str            # Natural language content
    embedding: list[float]  # Vector embedding
    importance: float       # 0.0 - 1.0
    created_at: datetime
    accessed_at: datetime
    expires_at: Optional[datetime]
    source: str             # "conversation", "reflection", "external"
    metadata: dict          # Additional structured data
```

---

## 2. Core Operations

### 2.1 Memory Write

```python
class MemoryEngine:

    async def write_memory(
        self,
        scope: MemoryScope,
        scope_id: str,
        content: str,
        memory_type: MemoryType = MemoryType.SEMANTIC,
        importance: float = 0.5,
        ttl: Optional[timedelta] = None,
        metadata: Optional[dict] = None,
    ) -> Memory:
        """
        Write a new memory to the store.

        Process:
        1. Generate embedding for content
        2. Check for duplicates/conflicts
        3. Merge with existing if similar (deduplication)
        4. Store in vector DB + relational DB
        5. Trigger consolidation if needed
        """

        # Generate embedding
        embedding = await self.embedder.embed(content)

        # Check for similar existing memories
        similar = await self.search_similar(
            scope, scope_id, embedding, threshold=0.9
        )

        if similar:
            # Merge with existing memory
            return await self._merge_memory(similar[0], content, importance)

        # Create new memory
        memory = Memory(
            id=generate_id(),
            scope=scope,
            scope_id=scope_id,
            type=memory_type,
            content=content,
            embedding=embedding,
            importance=importance,
            created_at=datetime.utcnow(),
            accessed_at=datetime.utcnow(),
            expires_at=datetime.utcnow() + ttl if ttl else None,
            source="conversation",
            metadata=metadata or {},
        )

        await self.store.insert(memory)
        return memory
```

### 2.2 Memory Retrieve

```python
    async def retrieve_memory(
        self,
        scope: MemoryScope,
        scope_id: str,
        query: str,
        k: int = 10,
        recency_weight: float = 0.3,
        importance_weight: float = 0.3,
        relevance_weight: float = 0.4,
        memory_types: Optional[list[MemoryType]] = None,
    ) -> list[Memory]:
        """
        Retrieve relevant memories using hybrid scoring.

        Scoring formula:
        score = (recency_weight × recency_score) +
                (importance_weight × importance) +
                (relevance_weight × cosine_similarity)
        """

        # Generate query embedding
        query_embedding = await self.embedder.embed(query)

        # Vector search
        candidates = await self.store.vector_search(
            scope=scope,
            scope_id=scope_id,
            embedding=query_embedding,
            k=k * 3,  # Over-fetch for reranking
            memory_types=memory_types,
        )

        # Hybrid scoring
        scored = []
        now = datetime.utcnow()

        for memory in candidates:
            # Recency score (exponential decay)
            age_hours = (now - memory.accessed_at).total_seconds() / 3600
            recency_score = math.exp(-age_hours / 168)  # 1-week half-life

            # Relevance score (cosine similarity already from vector search)
            relevance_score = cosine_similarity(query_embedding, memory.embedding)

            # Combined score
            score = (
                recency_weight * recency_score +
                importance_weight * memory.importance +
                relevance_weight * relevance_score
            )

            scored.append((memory, score))

        # Sort and return top k
        scored.sort(key=lambda x: x[1], reverse=True)

        # Update access times
        result = [m for m, _ in scored[:k]]
        await self._update_access_times(result)

        return result
```

### 2.3 Memory Consolidation

Inspired by human memory consolidation during sleep:

```python
    async def consolidate_memories(
        self,
        scope: MemoryScope,
        scope_id: str,
    ) -> ConsolidationResult:
        """
        Periodic consolidation process:
        1. Summarize similar episodic memories → semantic memories
        2. Decay importance of unused memories
        3. Remove expired memories
        4. Generate reflections from patterns
        """

        # Get all memories for this scope
        memories = await self.store.get_all(scope, scope_id)

        # Cluster similar episodic memories
        episodic = [m for m in memories if m.type == MemoryType.EPISODIC]
        clusters = self._cluster_memories(episodic, threshold=0.8)

        # Summarize each cluster into semantic memory
        new_semantic = []
        for cluster in clusters:
            if len(cluster) >= 3:  # Only consolidate if enough examples
                summary = await self._summarize_cluster(cluster)
                new_semantic.append(Memory(
                    type=MemoryType.SEMANTIC,
                    content=summary,
                    importance=max(m.importance for m in cluster),
                    # ... other fields
                ))

                # Mark episodic as consolidated (can be archived)
                for m in cluster:
                    m.metadata["consolidated"] = True

        # Importance decay for unaccessed memories
        for memory in memories:
            days_since_access = (datetime.utcnow() - memory.accessed_at).days
            if days_since_access > 7:
                decay = 0.95 ** (days_since_access - 7)
                memory.importance *= decay

        # Remove expired memories
        expired = [m for m in memories if m.expires_at and m.expires_at < datetime.utcnow()]
        await self.store.delete_batch([m.id for m in expired])

        # Generate reflections
        reflections = await self._generate_reflections(scope, scope_id, memories)

        return ConsolidationResult(
            consolidated_count=len(new_semantic),
            decayed_count=len([m for m in memories if days_since_access > 7]),
            expired_count=len(expired),
            reflections=reflections,
        )
```

---

## 3. Reflection System

Inspired by Generative Agents (Stanford):

```python
    async def _generate_reflections(
        self,
        scope: MemoryScope,
        scope_id: str,
        memories: list[Memory],
    ) -> list[Memory]:
        """
        Generate higher-level insights from memories.

        Example:
        - Input memories: "User asked about vLLM", "User asked about KV cache",
                         "User asked about attention"
        - Reflection: "User is deeply interested in LLM inference optimization"
        """

        # Get recent important memories
        recent_important = sorted(
            memories,
            key=lambda m: m.importance * (1 - (datetime.utcnow() - m.accessed_at).days / 30),
            reverse=True
        )[:20]

        # Generate reflection prompt
        memory_texts = "\n".join([f"- {m.content}" for m in recent_important])

        reflection_prompt = f"""
        Based on these memories about a user/project:

        {memory_texts}

        What are 2-3 higher-level insights or patterns you can extract?
        Focus on:
        - Recurring themes or interests
        - Preferences and working styles
        - Goals and objectives

        Format as bullet points.
        """

        # Call LLM for reflection
        reflections_text = await self.llm.generate(reflection_prompt)

        # Parse and store as semantic memories with high importance
        reflection_memories = []
        for line in reflections_text.strip().split("\n"):
            if line.strip().startswith("-"):
                content = line.strip()[1:].strip()
                reflection_memories.append(Memory(
                    type=MemoryType.SEMANTIC,
                    content=content,
                    importance=0.8,  # High importance
                    source="reflection",
                    # ... other fields
                ))

        return reflection_memories
```

---

## 4. Memory Prefix Generation

For integration with vLLM:

```python
    async def generate_memory_prefix(
        self,
        scope: MemoryScope,
        scope_id: str,
        current_context: str,
        max_tokens: int = 500,
    ) -> str:
        """
        Generate a compact memory prefix for injection into prompts.

        Returns structured text like:
        <memory>
        ## Key Facts
        - User: Python developer working on LLM inference
        - Project: Memory-first agent SDK
        - Preferences: Prefers concise code, uses type hints

        ## Recent Context
        - Last discussed: vLLM attention backends
        - Current focus: KV cache optimization

        ## Relevant History
        - Previously explored: RAG architectures, semantic caching
        </memory>
        """

        # Retrieve relevant memories
        memories = await self.retrieve_memory(
            scope=scope,
            scope_id=scope_id,
            query=current_context,
            k=15,
        )

        # Categorize memories
        facts = [m for m in memories if m.type == MemoryType.SEMANTIC]
        recent = sorted(
            [m for m in memories if m.type == MemoryType.EPISODIC],
            key=lambda m: m.accessed_at,
            reverse=True
        )[:5]

        # Format prefix
        prefix_parts = ["<memory>"]

        if facts:
            prefix_parts.append("## Key Facts")
            for m in facts[:5]:
                prefix_parts.append(f"- {m.content}")

        if recent:
            prefix_parts.append("\n## Recent Context")
            for m in recent[:3]:
                prefix_parts.append(f"- {m.content}")

        prefix_parts.append("</memory>")

        # Truncate if needed
        prefix = "\n".join(prefix_parts)
        if len(prefix) > max_tokens * 4:  # Rough char estimate
            prefix = await self._compress_prefix(prefix, max_tokens)

        return prefix
```

---

## 5. Storage Backend

### 5.1 Hybrid Storage Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Memory Engine                                │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                   Query Router                           │   │
│  └─────────────────────────────────────────────────────────┘   │
│           │                    │                    │           │
│           ▼                    ▼                    ▼           │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐ │
│  │   Vector DB     │  │  Relational DB  │  │  Graph DB       │ │
│  │  (Embeddings)   │  │  (Metadata)     │  │  (Relations)    │ │
│  │                 │  │                 │  │                 │ │
│  │  - pgvector     │  │  - PostgreSQL   │  │  - Neo4j        │ │
│  │  - Qdrant       │  │  - SQLite       │  │  - Graphiti     │ │
│  │  - Pinecone     │  │                 │  │                 │ │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2 Storage Interface

```python
from abc import ABC, abstractmethod

class MemoryStore(ABC):
    """Abstract storage backend"""

    @abstractmethod
    async def insert(self, memory: Memory) -> None:
        """Insert a new memory"""
        pass

    @abstractmethod
    async def update(self, memory: Memory) -> None:
        """Update existing memory"""
        pass

    @abstractmethod
    async def delete(self, memory_id: str) -> None:
        """Delete a memory"""
        pass

    @abstractmethod
    async def get(self, memory_id: str) -> Optional[Memory]:
        """Get memory by ID"""
        pass

    @abstractmethod
    async def vector_search(
        self,
        scope: MemoryScope,
        scope_id: str,
        embedding: list[float],
        k: int,
        memory_types: Optional[list[MemoryType]] = None,
    ) -> list[Memory]:
        """Search by vector similarity"""
        pass

    @abstractmethod
    async def get_all(
        self,
        scope: MemoryScope,
        scope_id: str,
    ) -> list[Memory]:
        """Get all memories for a scope"""
        pass


class PostgresMemoryStore(MemoryStore):
    """PostgreSQL + pgvector implementation"""

    def __init__(self, connection_string: str):
        self.conn = asyncpg.connect(connection_string)

    async def vector_search(self, ...):
        query = """
        SELECT * FROM memories
        WHERE scope = $1 AND scope_id = $2
        ORDER BY embedding <=> $3
        LIMIT $4
        """
        return await self.conn.fetch(query, scope, scope_id, embedding, k)
```

---

## 6. API Design

### 6.1 REST API

```yaml
openapi: 3.0.0
info:
  title: Memory Engine API
  version: 1.0.0

paths:
  /memory/write:
    post:
      summary: Write a memory
      requestBody:
        content:
          application/json:
            schema:
              type: object
              properties:
                scope:
                  type: string
                  enum: [user, project, org]
                scope_id:
                  type: string
                content:
                  type: string
                type:
                  type: string
                  enum: [episodic, semantic, procedural]
                importance:
                  type: number
                ttl_seconds:
                  type: integer

  /memory/retrieve:
    post:
      summary: Retrieve relevant memories
      requestBody:
        content:
          application/json:
            schema:
              type: object
              properties:
                scope:
                  type: string
                scope_id:
                  type: string
                query:
                  type: string
                k:
                  type: integer
                  default: 10

  /memory/prefix:
    post:
      summary: Generate memory prefix for prompt injection
      requestBody:
        content:
          application/json:
            schema:
              type: object
              properties:
                scope:
                  type: string
                scope_id:
                  type: string
                current_context:
                  type: string
                max_tokens:
                  type: integer
                  default: 500
```

### 6.2 Python SDK

```python
from memory_engine import MemoryClient, MemoryScope, MemoryType

# Initialize client
client = MemoryClient(
    endpoint="http://localhost:8000",
    api_key="..."
)

# Write a memory
await client.write(
    scope=MemoryScope.USER,
    scope_id="user_123",
    content="User prefers Python over JavaScript",
    memory_type=MemoryType.SEMANTIC,
    importance=0.8,
)

# Retrieve memories
memories = await client.retrieve(
    scope=MemoryScope.USER,
    scope_id="user_123",
    query="What programming languages does the user like?",
    k=5,
)

# Generate prefix for prompt
prefix = await client.generate_prefix(
    scope=MemoryScope.USER,
    scope_id="user_123",
    current_context="Help me write a web scraper",
    max_tokens=300,
)
```

---

## 7. Performance Considerations

### 7.1 Caching Layers

```
Request → Redis Cache (hot memories) → Vector DB → Storage
              ↑
         Per-user LRU cache
         TTL: 5 minutes
```

### 7.2 Benchmarks (Target)

| Operation | Target Latency | Target Throughput |
|-----------|---------------|-------------------|
| Write | < 50ms p99 | 1000/s |
| Retrieve (k=10) | < 100ms p99 | 500/s |
| Generate Prefix | < 200ms p99 | 200/s |
| Consolidation | < 5s per user | Background |

### 7.3 Scaling Strategy

- **Horizontal**: Shard by `scope_id` hash
- **Vertical**: Separate read/write replicas
- **Caching**: Redis cluster for hot users
