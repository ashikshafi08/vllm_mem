# Memory-First Agent SDK: API Design

## Design Philosophy

1. **Memory is a primitive, not a plugin** - Every agent has memory by default
2. **Familiar patterns** - LangGraph-style graphs, Claude SDK-style simplicity
3. **Progressive disclosure** - Simple defaults, advanced when needed
4. **Type-safe** - Full typing for IDE support

---

## 1. Core Abstractions

### 1.1 MemoryAgent

The fundamental agent class with built-in memory:

```python
from memory_agents import MemoryAgent, MemoryProfile, Tool

class MemoryAgent:
    """
    An agent with integrated long-term memory.

    Unlike LangChain agents, memory is not bolted on—it's core.
    """

    def __init__(
        self,
        name: str,
        model: str = "claude-sonnet-4-5-20250929",
        system_prompt: str | None = None,
        tools: list[Tool] | None = None,
        memory_profile: MemoryProfile | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ):
        self.name = name
        self.model = model
        self.system_prompt = system_prompt
        self.tools = tools or []
        self.memory_profile = memory_profile or MemoryProfile.default()
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Built-in memory tools are always available
        self._inject_memory_tools()

    def _inject_memory_tools(self):
        """Add memory_read and memory_write as built-in tools"""
        self.tools.extend([
            self._memory_read_tool(),
            self._memory_write_tool(),
        ])


# Usage
agent = MemoryAgent(
    name="support-assistant",
    model="claude-sonnet-4-5-20250929",
    system_prompt="You are a helpful support assistant.",
    tools=[search_web, lookup_docs],
    memory_profile=MemoryProfile(
        short_term=ShortTermConfig(max_turns=20, summarize_after=10),
        long_term=LongTermConfig(
            track_entities=True,
            track_decisions=True,
            track_preferences=True,
        ),
        scopes=[MemoryScope.USER, MemoryScope.PROJECT],
    ),
)
```

### 1.2 MemoryProfile

Configuration for how memory behaves:

```python
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum

class MemoryScope(Enum):
    USER = "user"
    PROJECT = "project"
    ORG = "org"

@dataclass
class ShortTermConfig:
    """Working memory configuration"""
    max_turns: int = 20
    summarize_after: int = 10
    include_tool_results: bool = True

@dataclass
class LongTermConfig:
    """Persistent memory configuration"""
    track_entities: bool = True      # People, places, things
    track_decisions: bool = True     # Choices made
    track_preferences: bool = True   # User preferences
    track_procedures: bool = False   # Learned workflows
    auto_consolidate: bool = True    # Periodic summarization
    retention_days: int = 90         # Default TTL

@dataclass
class MemoryProfile:
    """Complete memory configuration"""
    short_term: ShortTermConfig = field(default_factory=ShortTermConfig)
    long_term: LongTermConfig = field(default_factory=LongTermConfig)
    scopes: list[MemoryScope] = field(default_factory=lambda: [MemoryScope.USER])
    max_memory_tokens: int = 500     # Max tokens for memory prefix
    retrieval_k: int = 10            # Number of memories to retrieve

    @classmethod
    def default(cls) -> "MemoryProfile":
        return cls()

    @classmethod
    def minimal(cls) -> "MemoryProfile":
        """Minimal memory for simple use cases"""
        return cls(
            short_term=ShortTermConfig(max_turns=5),
            long_term=LongTermConfig(
                track_entities=False,
                track_decisions=False,
                track_preferences=True,
            ),
        )

    @classmethod
    def comprehensive(cls) -> "MemoryProfile":
        """Full memory tracking"""
        return cls(
            short_term=ShortTermConfig(max_turns=50, summarize_after=20),
            long_term=LongTermConfig(
                track_entities=True,
                track_decisions=True,
                track_preferences=True,
                track_procedures=True,
                retention_days=365,
            ),
            scopes=[MemoryScope.USER, MemoryScope.PROJECT, MemoryScope.ORG],
            max_memory_tokens=1000,
            retrieval_k=20,
        )
```

### 1.3 MemoryGraph

LangGraph-style workflow with memory as first-class citizen:

```python
from memory_agents import MemoryGraph, Node, Edge
from typing import TypedDict

class AgentState(TypedDict):
    messages: list[dict]
    user_id: str
    memory_context: str  # Auto-populated
    current_intent: str

class MemoryGraph:
    """
    Graph-based agent workflow with integrated memory.

    Memory flows automatically:
    1. On entry: retrieve relevant memories → inject into state
    2. On each node: memories available via state.memory_context
    3. On exit: extract and persist new memories
    """

    def __init__(
        self,
        state_schema: type[TypedDict],
        memory_engine: MemoryEngine | None = None,
    ):
        self.state_schema = state_schema
        self.memory_engine = memory_engine or get_default_engine()
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self.entry_point: str | None = None

    def add_node(self, name: str, handler: Callable | MemoryAgent) -> "MemoryGraph":
        """Add a node to the graph"""
        self.nodes[name] = Node(name=name, handler=handler)
        return self

    def add_edge(self, from_node: str, to_node: str) -> "MemoryGraph":
        """Add a directed edge"""
        self.edges.append(Edge(from_node=from_node, to_node=to_node))
        return self

    def add_conditional_edges(
        self,
        from_node: str,
        condition: Callable[[AgentState], str],
        mapping: dict[str, str],
    ) -> "MemoryGraph":
        """Add conditional branching"""
        # ... implementation
        return self

    def set_entry_point(self, node: str) -> "MemoryGraph":
        """Set the entry node"""
        self.entry_point = node
        return self

    async def run(
        self,
        user_id: str,
        input: str,
        project_id: str | None = None,
        **kwargs,
    ) -> AgentState:
        """
        Execute the graph with memory integration.

        Flow:
        1. Retrieve relevant memories for user
        2. Inject into initial state
        3. Execute graph nodes
        4. Extract new memories from conversation
        5. Persist to memory engine
        """
        # Retrieve memories
        memory_context = await self.memory_engine.generate_prefix(
            scope=MemoryScope.USER,
            scope_id=user_id,
            current_context=input,
        )

        # Initialize state
        state: AgentState = {
            "messages": [{"role": "user", "content": input}],
            "user_id": user_id,
            "memory_context": memory_context,
            "current_intent": "",
            **kwargs,
        }

        # Execute graph
        state = await self._execute(state)

        # Extract and persist new memories
        await self._persist_memories(user_id, state)

        return state


# Usage
graph = MemoryGraph(state_schema=AgentState)

graph.add_node("classify", intent_classifier)
graph.add_node("support", support_agent)
graph.add_node("sales", sales_agent)

graph.add_edge("classify", "route")
graph.add_conditional_edges(
    "route",
    lambda s: s["current_intent"],
    {"support": "support", "sales": "sales"}
)

graph.set_entry_point("classify")

# Run with memory
result = await graph.run(
    user_id="user_123",
    input="I need help with my subscription",
)
```

---

## 2. Built-in Memory Tools

Every MemoryAgent gets these tools automatically:

### 2.1 memory_read

```python
@tool
async def memory_read(
    query: str,
    scope: MemoryScope = MemoryScope.USER,
    k: int = 5,
) -> list[dict]:
    """
    Retrieve relevant memories.

    Use this when you need to recall:
    - User preferences or history
    - Previous decisions or context
    - Project-specific information

    Args:
        query: What to search for in memory
        scope: Where to search (user, project, org)
        k: Number of memories to retrieve

    Returns:
        List of relevant memories with content and metadata
    """
    memories = await memory_engine.retrieve(
        scope=scope,
        scope_id=context.scope_id,
        query=query,
        k=k,
    )

    return [
        {
            "content": m.content,
            "type": m.type.value,
            "importance": m.importance,
            "created_at": m.created_at.isoformat(),
        }
        for m in memories
    ]
```

### 2.2 memory_write

```python
@tool
async def memory_write(
    content: str,
    memory_type: str = "semantic",
    importance: float = 0.5,
    scope: MemoryScope = MemoryScope.USER,
) -> dict:
    """
    Store a new memory.

    Use this when you learn something important about:
    - User preferences ("User prefers Python")
    - Decisions made ("User chose monthly billing")
    - Facts to remember ("User's company is Acme Corp")

    Args:
        content: What to remember (natural language)
        memory_type: episodic, semantic, or procedural
        importance: How important (0.0 to 1.0)
        scope: Where to store (user, project, org)

    Returns:
        Confirmation of stored memory
    """
    memory = await memory_engine.write(
        scope=scope,
        scope_id=context.scope_id,
        content=content,
        memory_type=MemoryType(memory_type),
        importance=importance,
    )

    return {
        "id": memory.id,
        "content": memory.content,
        "stored": True,
    }
```

### 2.3 memory_forget (optional)

```python
@tool
async def memory_forget(
    query: str,
    scope: MemoryScope = MemoryScope.USER,
    confirm: bool = False,
) -> dict:
    """
    Forget/delete memories matching a query.

    Use when:
    - User explicitly asks to forget something
    - Information is outdated or incorrect
    - Privacy concerns

    Args:
        query: What memories to forget
        scope: Where to delete from
        confirm: Must be True to actually delete

    Returns:
        List of deleted memories (if confirmed)
    """
    if not confirm:
        # Preview what would be deleted
        memories = await memory_engine.retrieve(scope, scope_id, query, k=10)
        return {
            "preview": [m.content for m in memories],
            "message": "Set confirm=True to delete these memories",
        }

    # Actually delete
    deleted = await memory_engine.delete_matching(scope, scope_id, query)
    return {
        "deleted_count": len(deleted),
        "message": f"Deleted {len(deleted)} memories",
    }
```

---

## 3. Decorators & Shortcuts

### 3.1 @memory_agent Decorator

```python
from memory_agents import memory_agent, MemoryProfile

@memory_agent(
    name="support-bot",
    model="claude-sonnet-4-5-20250929",
    memory_profile=MemoryProfile.default(),
)
async def support_handler(state: AgentState) -> AgentState:
    """
    Handle support requests with memory.

    Memory context is automatically injected.
    """
    # state.memory_context contains relevant memories
    response = await llm.generate(
        system=f"""You are a support assistant.

{state.memory_context}

Use the above context about this user to personalize your response.""",
        messages=state.messages,
    )

    state.messages.append({"role": "assistant", "content": response})
    return state
```

### 3.2 Quick Start Helpers

```python
from memory_agents import quick_agent, quick_chat

# One-liner for simple agents
agent = quick_agent("helper", model="claude-sonnet-4-5-20250929")

# One-liner for chat with memory
response = await quick_chat(
    user_id="user_123",
    message="What did we discuss last time?",
)
```

---

## 4. Integration Patterns

### 4.1 With Existing LangChain/LangGraph

```python
from langchain_core.runnables import RunnablePassthrough
from memory_agents import MemoryMiddleware

# Wrap existing chain with memory
memory_middleware = MemoryMiddleware(memory_engine)

chain_with_memory = (
    memory_middleware.inject_memory()  # Add memory to input
    | existing_chain
    | memory_middleware.extract_memory()  # Persist new memories
)

# Or as a LangGraph integration
from memory_agents.integrations import LangGraphMemoryStore

# Use as LangGraph checkpointer
memory_store = LangGraphMemoryStore(memory_engine)

graph = StateGraph(AgentState)
graph.compile(checkpointer=memory_store)
```

### 4.2 With vLLM Backend

```python
from memory_agents import MemoryAgent
from memory_agents.backends import VLLMMemoryBackend

# Configure vLLM backend with memory optimization
backend = VLLMMemoryBackend(
    model="meta-llama/Llama-3-70b",
    vllm_url="http://localhost:8000",
    enable_memory_prefix_caching=True,  # Cache user memory prefixes
    enable_memory_attention=False,      # Future: decoder-level integration
)

agent = MemoryAgent(
    name="assistant",
    backend=backend,
    memory_profile=MemoryProfile.comprehensive(),
)
```

### 4.3 Multi-Agent with Shared Memory

```python
from memory_agents import MemoryAgent, SharedMemoryScope

# Create agents that share project memory
research_agent = MemoryAgent(
    name="researcher",
    memory_profile=MemoryProfile(
        scopes=[MemoryScope.USER, MemoryScope.PROJECT],
    ),
)

writer_agent = MemoryAgent(
    name="writer",
    memory_profile=MemoryProfile(
        scopes=[MemoryScope.USER, MemoryScope.PROJECT],
    ),
)

# Both agents share project-level memories
# User-level memories are isolated
```

---

## 5. Observability

### 5.1 Memory Events

```python
from memory_agents import MemoryAgent, on_memory_event

agent = MemoryAgent(name="assistant")

@agent.on_memory_event
async def log_memory_access(event: MemoryEvent):
    """Log all memory operations"""
    print(f"[Memory] {event.type}: {event.content[:50]}...")

# Event types:
# - memory_retrieved
# - memory_written
# - memory_consolidated
# - memory_expired
```

### 5.2 Memory Dashboard

```python
from memory_agents import MemoryDashboard

dashboard = MemoryDashboard(memory_engine)

# Get memory stats
stats = await dashboard.get_stats(user_id="user_123")
# {
#     "total_memories": 150,
#     "by_type": {"semantic": 80, "episodic": 60, "procedural": 10},
#     "avg_importance": 0.65,
#     "retrieval_hit_rate": 0.78,
#     "avg_retrieval_latency_ms": 45,
# }

# Memory timeline visualization
timeline = await dashboard.get_timeline(user_id="user_123", days=30)
```

---

## 6. Complete Example

```python
from memory_agents import (
    MemoryAgent,
    MemoryGraph,
    MemoryProfile,
    MemoryScope,
    tool,
)
from typing import TypedDict

# Define state
class SupportState(TypedDict):
    messages: list[dict]
    user_id: str
    memory_context: str
    issue_type: str
    resolved: bool

# Define tools
@tool
async def lookup_account(user_id: str) -> dict:
    """Look up account information"""
    # ... implementation
    return {"plan": "pro", "status": "active"}

@tool
async def create_ticket(issue: str, priority: str) -> dict:
    """Create a support ticket"""
    # ... implementation
    return {"ticket_id": "T-12345"}

# Create agent
support_agent = MemoryAgent(
    name="support-assistant",
    model="claude-sonnet-4-5-20250929",
    system_prompt="""You are a helpful support assistant.

Use the memory context to personalize your responses.
Remember important details about users for future interactions.

When you learn something new about the user, use memory_write to save it.
""",
    tools=[lookup_account, create_ticket],
    memory_profile=MemoryProfile(
        short_term=ShortTermConfig(max_turns=20),
        long_term=LongTermConfig(
            track_entities=True,
            track_decisions=True,
            track_preferences=True,
        ),
        scopes=[MemoryScope.USER, MemoryScope.ORG],
    ),
)

# Create workflow
graph = MemoryGraph(state_schema=SupportState)
graph.add_node("support", support_agent)
graph.set_entry_point("support")

# Run
async def handle_support_request(user_id: str, message: str):
    result = await graph.run(
        user_id=user_id,
        input=message,
    )
    return result["messages"][-1]["content"]

# Example interaction
response = await handle_support_request(
    user_id="user_123",
    input="Hi, I'm having trouble with my subscription again",
)

# The agent will:
# 1. Retrieve memories about this user's previous issues
# 2. See that they've had subscription problems before
# 3. Proactively address recurring issues
# 4. Remember any new information for next time
```
