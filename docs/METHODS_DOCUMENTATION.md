# Methods Documentation: RAG-MCP Tool Selection Approaches

This document provides extensive documentation on the **7 different methods** implemented in the RAG-MCP project for intelligent tool selection in Large Language Models. Each method is explained in detail with its underlying algorithms, implementation specifics, and practical examples from the codebase.

---

## Table of Contents

1. [Overview](#overview)
2. [Pure Retrieval Methods](#pure-retrieval-methods)
   - [Method 1: Dense Retrieval Only](#method-1-dense-retrieval-only)
   - [Method 2: BM25 Only](#method-2-bm25-only)
   - [Method 3: Hybrid Retrieval (BM25 + Dense with RRF)](#method-3-hybrid-retrieval-bm25--dense-with-rrf)
3. [LLM-Based Methods](#llm-based-methods)
   - [Method 4: LLM Only (Full Context)](#method-4-llm-only-full-context)
   - [Method 5: Dense Retrieval + LLM](#method-5-dense-retrieval--llm)
   - [Method 6: BM25 + LLM](#method-6-bm25--llm)
   - [Method 7: Hybrid Retrieval + LLM](#method-7-hybrid-retrieval--llm)
4. [Core Components](#core-components)
   - [Dense Retriever (FAISS + Embeddings)](#dense-retriever-faiss--embeddings)
   - [BM25 Retriever (Lexical Search)](#bm25-retriever-lexical-search)
   - [Reciprocal Rank Fusion (RRF)](#reciprocal-rank-fusion-rrf)
   - [LLM Tool Selector](#llm-tool-selector)
5. [Evaluation Metrics](#evaluation-metrics)
6. [Comparison Summary](#comparison-summary)

---

## Overview

The RAG-MCP project addresses the **prompt bloat problem** in Large Language Models when dealing with large toolsets. As LLMs integrate with growing numbers of external tools (via protocols like MCP - Model Context Protocol), including all tool descriptions in prompts becomes impractical:

- **Context window overflow**: Hundreds of tool descriptions exceed context limits
- **Accuracy degradation**: Tool selection accuracy drops from ~90% to ~13% as tools scale
- **Increased latency and cost**: More tokens = more processing time and API costs

### The 7 Approaches at a Glance

| # | Method | Type | Retrieval | LLM | Selection Strategy |
|---|--------|------|-----------|-----|-------------------|
| 1 | Dense Only | Pure Retrieval | Semantic (FAISS) | No | Top-1 by similarity |
| 2 | BM25 Only | Pure Retrieval | Lexical (BM25) | No | Top-1 by BM25 score |
| 3 | Hybrid (RRF) | Pure Retrieval | Both + RRF | No | Top-1 by RRF score |
| 4 | LLM Only | LLM-Based | None (all tools) | Yes | LLM chooses from all |
| 5 | Dense + LLM | LLM-Based | Semantic | Yes | LLM chooses from top-k |
| 6 | BM25 + LLM | LLM-Based | Lexical | Yes | LLM chooses from top-k |
| 7 | Hybrid + LLM | LLM-Based | Both + RRF | Yes | LLM chooses from top-k |

---

## Pure Retrieval Methods

These methods use only retrieval algorithms to select tools, without any LLM reasoning. They are **fast** and **cost-effective** but may lack the semantic understanding that LLMs provide.

---

### Method 1: Dense Retrieval Only

**File:** `src/approaches/dense_only.py`
**Class:** `DenseOnlyApproach`

#### Concept

Dense retrieval uses **neural embeddings** to capture semantic meaning. Tool descriptions and queries are converted into high-dimensional vectors, and the most relevant tool is found by measuring **cosine similarity** between vectors.

#### How It Works

```
Query: "Find recent papers about climate change"
         ↓
    Encode with SentenceTransformer
         ↓
    Query Vector: [0.12, -0.34, 0.56, ...]
         ↓
    FAISS Similarity Search
         ↓
    Top-1 Tool (highest cosine similarity)
```

#### Algorithm Details

1. **Embedding Model**: `all-MiniLM-L6-v2` (SentenceTransformer)
   - Dimension: 384
   - Fast inference, good quality for retrieval tasks

2. **Vector Index**: FAISS (Facebook AI Similarity Search)
   - Pre-built index containing all tool embeddings
   - Uses L2 distance on normalized vectors (equivalent to cosine similarity)

3. **Similarity Metric**: Cosine Similarity
   ```
   cosine_similarity = 1 - (L2_distance / 2)
   ```

4. **Selection**: Return the tool with highest similarity score

#### Implementation Example

```python
# From src/retrieval/dense_retriever.py

class ToolRetriever:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)

    def encode_query(self, query: str) -> np.ndarray:
        # Add prefix for certain models (e.g., E5 requires "query: ")
        if self.query_prefix:
            query = self.query_prefix + query

        # Generate embedding
        embedding = self.model.encode(query, convert_to_numpy=True)

        # Normalize for cosine similarity
        embedding = embedding.reshape(1, -1).astype('float32')
        faiss.normalize_L2(embedding)
        return embedding

    def retrieve(self, query: str, k: int = 5) -> List[Dict]:
        query_embedding = self.encode_query(query)

        # FAISS search returns distances and indices
        distances, indices = self.index.search(query_embedding, k)

        # Convert L2 distances to similarity scores
        similarity_scores = 1.0 - (distances[0] / 2.0)

        results = []
        for idx, (tool_idx, score) in enumerate(zip(indices[0], similarity_scores)):
            tool = self.tool_metadata[tool_idx].copy()
            tool['similarity_score'] = float(score)
            tool['rank'] = idx + 1
            results.append(tool)
        return results
```

#### Usage in the Project

```python
# From src/approaches/dense_only.py

class DenseOnlyApproach:
    def __init__(self, index_path: str, metadata_path: str):
        self.retriever = ToolRetriever(model_name="all-MiniLM-L6-v2")
        self.retriever.load_index(index_path, metadata_path)

    def select_tool(self, query: str):
        # Retrieve top-1 tool based on semantic similarity
        top_tools = self.retriever.retrieve(query, k=1, return_scores=True)
        return top_tools[0]
```

#### Strengths & Weaknesses

| Strengths | Weaknesses |
|-----------|------------|
| Very fast inference | May miss lexical matches |
| Captures semantic meaning | No reasoning capability |
| Zero LLM tokens needed | Top-1 may not be correct |
| Works offline | Depends on embedding quality |

#### Example Output

```
Query: "get weather information for New York"

Result:
  Tool: weather_api
  Similarity Score: 0.847
  Description: "Retrieve current weather data for any location"
```

---

### Method 2: BM25 Only

**File:** `src/approaches/bm25_only.py`
**Class:** `BM25OnlyApproach`

#### Concept

BM25 (Best Matching 25) is a **lexical search algorithm** based on term frequency and inverse document frequency. Unlike dense retrieval, BM25 looks for exact keyword matches rather than semantic similarity.

#### How It Works

```
Query: "execute SQL database query"
         ↓
    Tokenize query → ["execute", "SQL", "database", "query"]
         ↓
    BM25 Scoring against all tool descriptions
         ↓
    Top-1 Tool (highest BM25 score)
```

#### Algorithm Details

The BM25 scoring function:

```
BM25(D, Q) = Σ IDF(qi) · (f(qi, D) · (k1 + 1)) / (f(qi, D) + k1 · (1 - b + b · |D|/avgdl))
```

Where:
- `f(qi, D)` = frequency of term qi in document D
- `|D|` = length of document D
- `avgdl` = average document length
- `k1` = term frequency saturation parameter (typically 1.2-2.0)
- `b` = length normalization parameter (typically 0.75)
- `IDF(qi)` = inverse document frequency of term qi

#### Implementation Example

```python
# From src/retrieval/bm25_retriever.py

class BM25Retriever:
    def __init__(self, index_path: str = None):
        self.indexer = BM25Indexer()
        if index_path:
            self.load_index(index_path)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        # Tokenize the query
        tokenized_query = self.indexer.tokenize(query)

        # Get BM25 scores for all tools
        scores = self.indexer.bm25.get_scores(tokenized_query)

        # Get top-k indices (sorted by score descending)
        top_k = min(top_k, len(scores))
        top_indices = np.argsort(scores)[::-1][:top_k]

        # Build results
        results = []
        for idx in top_indices:
            tool = self.indexer.tools[idx].copy()
            tool["bm25_score"] = float(scores[idx])
            tool["rank"] = len(results) + 1
            results.append(tool)

        return results
```

#### Usage in the Project

```python
# From src/approaches/bm25_only.py

class BM25OnlyApproach:
    def __init__(self, index_path: str):
        self.retriever = BM25Retriever(index_path)

    def select_tool(self, query: str, k: int = 7):
        top_k_tools = self.retriever.retrieve(query, top_k=k)
        top_tool = top_k_tools[0]  # Select top-1
        return {
            "selected_tool": top_tool,
            "bm25_score": top_tool.get("bm25_score", 0),
            "latency_ms": ...,
        }
```

#### Strengths & Weaknesses

| Strengths | Weaknesses |
|-----------|------------|
| Excellent for exact keyword matches | Misses semantic similarity |
| Very fast (no neural network) | Vocabulary mismatch issues |
| Zero LLM tokens needed | Sensitive to query phrasing |
| Interpretable scoring | No contextual understanding |

#### Example Output

```
Query: "execute SQL query on the database"

Result:
  Tool: sql_executor
  BM25 Score: 15.432
  Description: "Execute SQL queries on PostgreSQL databases"
```

---

### Method 3: Hybrid Retrieval (BM25 + Dense with RRF)

**File:** `src/approaches/bm25_plus_dense.py`
**Class:** `BM25PlusDenseApproach`

#### Concept

Hybrid retrieval combines the strengths of both **lexical (BM25)** and **semantic (Dense)** retrieval using **Reciprocal Rank Fusion (RRF)**. This method ranks tools that appear in both retrieval systems higher than those appearing in only one.

#### How It Works

```
Query: "find recent AI research papers"
         ↓
    ┌────────────────┬────────────────┐
    │                │                │
    ▼                ▼
  BM25 Search    Dense Search
    │                │
    ▼                ▼
  Rankings       Rankings
    │                │
    └───────┬────────┘
            │
    Reciprocal Rank Fusion
            │
            ▼
    Combined Rankings
            │
            ▼
        Top-1 Tool
```

#### Reciprocal Rank Fusion (RRF) Algorithm

RRF combines rankings from multiple retrieval systems:

```
RRF_score(d) = Σ 1 / (k + rank_i(d))
```

Where:
- `d` = document/tool
- `rank_i(d)` = rank of document d in retrieval system i
- `k` = smoothing constant (default: 60)

**Why k = 60?**
- Reduces the impact of very high rankings
- Balances contribution from both systems
- Empirically proven in information retrieval research

#### Implementation Example

```python
# From src/retrieval/bm25_plus_dense_retriever.py

class HybridRetriever:
    def __init__(self, bm25_index_path, dense_index_path,
                 dense_metadata_path, rrf_k=60):
        self.rrf_k = rrf_k
        self.bm25_retriever = BM25Retriever(index_path=bm25_index_path)
        self.dense_retriever = ToolRetriever(model_name='all-MiniLM-L6-v2')
        self.dense_retriever.load_index(dense_index_path, dense_metadata_path)

    def _reciprocal_rank_fusion(self, bm25_results, dense_results, k):
        """Combine results using RRF algorithm."""
        rrf_scores = {}
        tool_lookup = {}

        # Process BM25 results
        for rank, tool in enumerate(bm25_results, start=1):
            tool_id = tool['tool_id']
            rrf_score = 1.0 / (k + rank)
            rrf_scores[tool_id] = rrf_scores.get(tool_id, 0.0) + rrf_score

            if tool_id not in tool_lookup:
                tool_lookup[tool_id] = tool.copy()
                tool_lookup[tool_id]['bm25_rank'] = rank

        # Process Dense results
        for rank, tool in enumerate(dense_results, start=1):
            tool_id = tool['tool_id']
            rrf_score = 1.0 / (k + rank)
            rrf_scores[tool_id] = rrf_scores.get(tool_id, 0.0) + rrf_score

            if tool_id not in tool_lookup:
                tool_lookup[tool_id] = tool.copy()
            tool_lookup[tool_id]['dense_rank'] = rank

        # Sort by combined RRF score
        sorted_tools = sorted(rrf_scores.items(),
                            key=lambda x: x[1], reverse=True)

        # Build final results
        fused_results = []
        for new_rank, (tool_id, rrf_score) in enumerate(sorted_tools, start=1):
            tool = tool_lookup[tool_id].copy()
            tool['rank'] = new_rank
            tool['rrf_score'] = rrf_score
            fused_results.append(tool)

        return fused_results

    def retrieve(self, query: str, top_k: int = 5):
        # Retrieve from both systems (get more than needed)
        bm25_k = max(top_k * 2, 10)
        dense_k = max(top_k * 2, 10)

        bm25_results = self.bm25_retriever.retrieve(query, top_k=bm25_k)
        dense_results = self.dense_retriever.retrieve(query, k=dense_k)

        # Apply RRF fusion
        fused_results = self._reciprocal_rank_fusion(
            bm25_results, dense_results, k=self.rrf_k
        )

        return fused_results[:top_k]
```

#### RRF Calculation Example

Consider a query where:
- **BM25 Results**: [Tool_A (rank 1), Tool_B (rank 2), Tool_C (rank 3)]
- **Dense Results**: [Tool_B (rank 1), Tool_A (rank 2), Tool_D (rank 3)]

With k = 60:

| Tool | BM25 Rank | Dense Rank | BM25 RRF | Dense RRF | Total RRF |
|------|-----------|------------|----------|-----------|-----------|
| Tool_A | 1 | 2 | 1/(60+1) = 0.0164 | 1/(60+2) = 0.0161 | **0.0325** |
| Tool_B | 2 | 1 | 1/(60+2) = 0.0161 | 1/(60+1) = 0.0164 | **0.0325** |
| Tool_C | 3 | - | 1/(60+3) = 0.0159 | 0 | **0.0159** |
| Tool_D | - | 3 | 0 | 1/(60+3) = 0.0159 | **0.0159** |

**Final Ranking**: Tool_A = Tool_B > Tool_C = Tool_D

Tools appearing in both systems get boosted to the top!

#### Strengths & Weaknesses

| Strengths | Weaknesses |
|-----------|------------|
| Best of both worlds | Slightly slower than single method |
| Robust to vocabulary mismatch | No LLM reasoning |
| Handles diverse query types | Top-1 still may miss |
| Zero LLM tokens needed | RRF parameter tuning needed |

---

## LLM-Based Methods

These methods incorporate a Large Language Model to make the final tool selection decision. The LLM adds **reasoning capability** but introduces **latency and token costs**.

---

### Method 4: LLM Only (Full Context)

**File:** `src/approaches/llm_only.py`
**Class:** `LLMOnlyApproach`

#### Concept

This is the **naive baseline** approach where ALL tool descriptions are included in the LLM prompt. The LLM reads through every tool and selects the most appropriate one.

#### How It Works

```
Query: "Find papers about AI"
         ↓
    Build prompt with ALL 280 tools
         ↓
    Send to LLM (Mistral 7B)
         ↓
    LLM selects 1-3 tools
```

#### The Problem: Prompt Bloat

With 280 tools, each with descriptions averaging 100 tokens, the prompt becomes:
- **~28,000+ tokens** just for tool descriptions
- Exceeds context window limits
- Causes accuracy degradation
- Increases costs significantly

#### Implementation Example

```python
# From src/approaches/llm_only.py

class LLMOnlyApproach:
    def __init__(self, tools, server_url, model_name, backend):
        self.tools = tools  # ALL tools loaded
        self.llm_selector = LLMToolSelector(
            server_url=server_url,
            model_name=model_name,
            backend=backend
        )

    def select_tool(self, query: str):
        # Pass ALL tools to LLM - this is the bottleneck!
        result = self.llm_selector.select_tool(
            query=query,
            candidate_tools=self.tools  # All 280 tools
        )
        return result
```

#### Why This Method Fails at Scale

| Tool Count | Token Usage | Accuracy | Status |
|------------|-------------|----------|--------|
| 10 tools | ~1,000 tokens | ~90% | Works |
| 50 tools | ~5,000 tokens | ~60% | Degraded |
| 200 tools | ~20,000 tokens | ~13% | Poor |
| 280 tools | ~28,000 tokens | Fails | Context overflow |

#### Strengths & Weaknesses

| Strengths | Weaknesses |
|-----------|------------|
| Full tool visibility | Context window overflow |
| LLM reasoning capability | Extremely high token cost |
| Simple implementation | Accuracy degradation at scale |
| | Slow inference |

---

### Method 5: Dense Retrieval + LLM

**File:** `src/approaches/dense_llm.py`
**Class:** `DenseLLMApproach`

#### Concept

This is the **RAG-MCP** approach from the Gan & Sun (2025) paper. It uses a **two-stage pipeline**:
1. **Stage 1**: Dense retrieval narrows down to top-k candidates
2. **Stage 2**: LLM selects from the filtered candidates

This drastically reduces token usage while maintaining LLM reasoning capability.

#### How It Works

```
Query: "Find recent papers about climate change"
         ↓
    ┌─────────────────────────────┐
    │    Stage 1: Dense Retrieval │
    │    (FAISS + Embeddings)     │
    └─────────────────────────────┘
         ↓
    Top-k Candidates (e.g., k=5)
         ↓
    ┌─────────────────────────────┐
    │    Stage 2: LLM Selection   │
    │    (Mistral 7B)             │
    └─────────────────────────────┘
         ↓
    Final Tool Selection (1-3 tools)
```

#### Implementation Example

```python
# From src/approaches/dense_llm.py

class DenseLLMApproach:
    def __init__(self, index_path, metadata_path, server_url,
                 model_name, backend, embedding_model, k=5):
        # Stage 1: Dense Retriever
        self.retriever = ToolRetriever(model_name=embedding_model)
        self.retriever.load_index(index_path, metadata_path)

        # Stage 2: LLM Selector
        self.llm_selector = LLMToolSelector(server_url, model_name, backend)
        self.k = k  # Number of candidates to retrieve

    def select_tool(self, query: str):
        # Stage 1: Dense Retrieval
        retrieval_start = time.perf_counter()
        candidate_tools = self.retriever.retrieve(
            query, k=self.k, return_scores=True
        )
        retrieval_latency = time.perf_counter() - retrieval_start

        # Stage 2: LLM Selection from candidates
        llm_start = time.perf_counter()
        llm_result = self.llm_selector.select_tool(query, candidate_tools)
        llm_latency = time.perf_counter() - llm_start

        return {
            "selected_tools": llm_result["selected_tools"],
            "candidate_tools": candidate_tools,
            "retrieval_latency_ms": retrieval_latency * 1000,
            "llm_latency_ms": llm_latency * 1000,
            "prompt_tokens": llm_result["usage"]["prompt_tokens"],
            "completion_tokens": llm_result["usage"]["completion_tokens"],
        }
```

#### Token Reduction Analysis

| Scenario | All Tools | Dense + LLM (k=5) | Reduction |
|----------|-----------|-------------------|-----------|
| 280 tools @ 100 tokens each | 28,000 | 500 | **98%** |
| Query overhead | 50 | 50 | 0% |
| **Total prompt tokens** | 28,050 | 550 | **98%** |

#### Strengths & Weaknesses

| Strengths | Weaknesses |
|-----------|------------|
| Massive token reduction | Two-stage latency |
| Maintains LLM reasoning | Retrieval errors propagate |
| Semantic understanding | May miss lexical matches |
| Scalable to 1000s of tools | Depends on k value |

---

### Method 6: BM25 + LLM

**File:** `src/approaches/bm25_llm.py`
**Class:** `BM25LLMApproach`

#### Concept

Similar to Method 5, but uses **BM25 lexical retrieval** instead of dense retrieval for the first stage. This is better suited for queries with specific keywords or technical terms.

#### How It Works

```
Query: "execute PostgreSQL database migration"
         ↓
    ┌─────────────────────────────┐
    │    Stage 1: BM25 Retrieval  │
    │    (Keyword matching)       │
    └─────────────────────────────┘
         ↓
    Top-k Candidates (e.g., k=5)
         ↓
    ┌─────────────────────────────┐
    │    Stage 2: LLM Selection   │
    │    (Mistral 7B)             │
    └─────────────────────────────┘
         ↓
    Final Tool Selection
```

#### Implementation Example

```python
# From src/approaches/bm25_llm.py

class BM25LLMApproach:
    def __init__(self, index_path, server_url, model_name, backend, k=5):
        # Stage 1: BM25 Retriever
        self.retriever = BM25Retriever(index_path=index_path)

        # Stage 2: LLM Selector
        self.llm_selector = LLMToolSelector(server_url, model_name, backend)
        self.k = k

    def select_tool(self, query: str):
        # Stage 1: BM25 Retrieval
        candidate_tools = self.retriever.retrieve(query, top_k=self.k)

        # Stage 2: LLM Selection
        llm_result = self.llm_selector.select_tool(query, candidate_tools)

        return {
            "selected_tools": llm_result["selected_tools"],
            "candidate_tools": candidate_tools,
            ...
        }
```

#### When to Use BM25 + LLM

Best for queries with:
- Specific technical terms (e.g., "PostgreSQL", "MQTT")
- Exact product names (e.g., "Slack", "GitHub")
- API or function names
- Domain-specific vocabulary

#### Strengths & Weaknesses

| Strengths | Weaknesses |
|-----------|------------|
| Great for keyword queries | Misses semantic queries |
| Fast retrieval stage | Vocabulary mismatch issues |
| Handles technical terms well | Less robust than hybrid |
| Token reduction benefits | BM25 errors propagate to LLM |

---

### Method 7: Hybrid Retrieval + LLM

**File:** `src/approaches/llm_hybrid.py`
**Class:** `LLMHybridApproach`

#### Concept

This is the **most comprehensive approach**, combining:
1. **BM25** for lexical matching
2. **Dense retrieval** for semantic understanding
3. **RRF** for rank fusion
4. **LLM** for final reasoning

This method aims to achieve the **highest accuracy** by leveraging all available signals.

#### How It Works

```
Query: "find recent machine learning papers on arxiv"
         ↓
    ┌────────────────┬────────────────┐
    │                │                │
    ▼                ▼
  BM25 Search    Dense Search
    │                │
    ▼                ▼
  Rankings       Rankings
    │                │
    └───────┬────────┘
            │
    Reciprocal Rank Fusion
            │
            ▼
    Top-k Candidates (fused)
            │
            ▼
    ┌─────────────────────────────┐
    │    LLM Selection            │
    │    (Mistral 7B)             │
    └─────────────────────────────┘
            │
            ▼
    Final Tool Selection
```

#### Implementation Example

```python
# From src/approaches/llm_hybrid.py

class LLMHybridApproach:
    def __init__(self, bm25_index_path, dense_index_path, dense_metadata_path,
                 server_url, model_name, backend, embedding_model,
                 rrf_k=60, retrieval_k=5):
        # Stage 1: Hybrid Retriever (BM25 + Dense + RRF)
        self.retriever = HybridRetriever(
            bm25_index_path=bm25_index_path,
            dense_index_path=dense_index_path,
            dense_metadata_path=dense_metadata_path,
            model_name=embedding_model,
            rrf_k=rrf_k
        )

        # Stage 2: LLM Selector
        self.llm_selector = LLMToolSelector(server_url, model_name, backend)
        self.retrieval_k = retrieval_k

    def select_tool(self, query: str):
        # Stage 1: Hybrid Retrieval with RRF fusion
        retrieval_start = time.perf_counter()
        candidate_tools = self.retriever.retrieve(
            query, top_k=self.retrieval_k
        )
        retrieval_latency = time.perf_counter() - retrieval_start

        # Stage 2: LLM Selection from fused candidates
        llm_start = time.perf_counter()
        llm_result = self.llm_selector.select_tool(query, candidate_tools)
        llm_latency = time.perf_counter() - llm_start

        return {
            "selected_tools": llm_result["selected_tools"],
            "candidate_tools": candidate_tools,
            "retrieval_latency_ms": retrieval_latency * 1000,
            "llm_latency_ms": llm_latency * 1000,
            ...
        }
```

#### Why Hybrid + LLM Works Best

| Query Type | BM25 | Dense | Hybrid | Hybrid + LLM |
|------------|------|-------|--------|--------------|
| "PostgreSQL query" | Excellent | Good | Excellent | Best |
| "database operations" | Poor | Excellent | Good | Best |
| "run SQL on postgres" | Good | Excellent | Excellent | Best |

The combination handles:
- **Exact keywords** (BM25 strength)
- **Semantic meaning** (Dense strength)
- **Complex reasoning** (LLM strength)

#### Strengths & Weaknesses

| Strengths | Weaknesses |
|-----------|------------|
| Highest expected accuracy | Most complex pipeline |
| Robust to query variations | Longest latency |
| Best of all approaches | Multiple components to tune |
| Handles diverse queries | Higher computational cost |

---

## Core Components

### Dense Retriever (FAISS + Embeddings)

**File:** `src/retrieval/dense_retriever.py`

The dense retriever converts text into numerical vectors using a neural network, then finds similar vectors using FAISS.

#### Key Components

1. **Embedding Model**: SentenceTransformer
   - Default: `all-MiniLM-L6-v2` (fast, 384 dimensions)
   - Alternative: `all-mpnet-base-v2` (better quality, 768 dimensions)

2. **Vector Index**: FAISS
   - Supports billions of vectors
   - GPU-accelerated search available
   - L2 distance on normalized vectors = cosine similarity

3. **Query Prefixes**: Model-specific
   - E5 models require "query: " prefix
   - MiniLM models need no prefix

#### Key Methods

```python
# Load pre-built index
retriever.load_index("index.faiss", "metadata.json")

# Retrieve top-k tools
results = retriever.retrieve("find weather data", k=5)

# Threshold-based retrieval
results = retriever.retrieve_with_threshold("query", threshold=0.5)

# Quality analysis
analysis = retriever.analyze_retrieval_quality(
    query="...",
    ground_truth_tool_id="weather_api",
    k_values=[1, 3, 5, 10]
)
```

---

### BM25 Retriever (Lexical Search)

**File:** `src/retrieval/bm25_retriever.py`

BM25 uses term frequency-inverse document frequency (TF-IDF) concepts with saturation and length normalization.

#### Key Components

1. **Tokenizer**: Custom tokenization
   - Lowercasing
   - Punctuation removal
   - Stop word handling

2. **BM25 Index**: `rank_bm25` library
   - Pre-computed IDF values
   - Fast scoring

#### Key Methods

```python
# Load index
retriever = BM25Retriever(index_path="bm25_index.pkl")

# Retrieve top-k
results = retriever.retrieve("SQL database query", top_k=5)

# Get top-1 only
top1 = retriever.retrieve_top1("query")

# Get all scores
scores = retriever.get_scores("query")  # List of (tool_id, score)
```

---

### Reciprocal Rank Fusion (RRF)

**File:** `src/retrieval/bm25_plus_dense_retriever.py`

RRF is a late fusion technique that combines rankings from multiple retrieval systems.

#### Algorithm

```python
def reciprocal_rank_fusion(rankings_list, k=60):
    """
    Combine multiple ranking lists using RRF.

    Args:
        rankings_list: List of ranked results from different systems
        k: Smoothing constant (default 60)

    Returns:
        Combined ranking sorted by RRF score
    """
    rrf_scores = defaultdict(float)

    for rankings in rankings_list:
        for rank, item in enumerate(rankings, start=1):
            rrf_scores[item] += 1.0 / (k + rank)

    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
```

#### Why k = 60?

The constant k controls how much weight high-ranked items get:
- **Small k (e.g., 10)**: Top ranks dominate
- **Large k (e.g., 100)**: Ranks are more evenly weighted
- **k = 60**: Empirically good balance (from Cormack et al., 2009)

---

### LLM Tool Selector

**File:** `src/llm/llm_selector.py`

The LLM selector sends candidate tools to an LLM for final selection.

#### Supported Backends

1. **vLLM**: High-performance LLM serving
   - URL: `http://localhost:8000`
   - Model: `mistralai/Mistral-7B-Instruct-v0.3`
   - Best for: Production, GPU servers

2. **Ollama**: Local LLM running
   - URL: `http://localhost:11434`
   - Model: `mistral:7b-instruct-q4_0`
   - Best for: Development, CPU machines

#### Key Parameters

```python
LLMToolSelector(
    server_url="http://localhost:8000",
    model_name="mistralai/Mistral-7B-Instruct-v0.3",
    backend="vllm",           # or "ollama"
    timeout=30,               # seconds
    temperature=0.1,          # low = deterministic
    max_tokens=100            # response length limit
)
```

#### Prompt Format

The selector formats prompts to:
1. Present the user query
2. List candidate tools with descriptions
3. Ask LLM to select 1-3 minimum necessary tools

```
System: You are a tool selection assistant. Given a user query and
candidate tools, select the MINIMUM number of tools needed (1-3 max).

User: Query: "Find recent papers about AI"

Available Tools:
1. arxiv_search - Search for academic papers on arXiv
2. google_scholar - Search Google Scholar for papers
3. weather_api - Get weather information
...

Select the best tool(s) for this query.
```

---

## Evaluation Metrics

The project uses several metrics to evaluate and compare methods:

### Accuracy Metrics

1. **Accuracy@1**: Is the top-1 selection correct?
   ```python
   accuracy = correct_predictions / total_predictions
   ```

2. **Recall@k**: Is the correct tool in top-k candidates?
   ```python
   recall_at_k = 1 if correct_tool in top_k else 0
   ```

3. **Mean Reciprocal Rank (MRR)**: Average of reciprocal ranks
   ```python
   MRR = mean([1/rank for rank in correct_tool_ranks])
   ```

### Efficiency Metrics

1. **Token Usage**:
   - Prompt tokens
   - Completion tokens
   - Total tokens
   - Token reduction vs baseline

2. **Latency**:
   - Retrieval latency (ms)
   - LLM inference latency (ms)
   - Total latency (ms)

### Implementation

**File:** `src/retrieval/retrieval_metrics.py`

```python
def calculate_accuracy_at_1(retrieved, ground_truth):
    """Top-1 accuracy."""
    return 1.0 if retrieved[0] == ground_truth else 0.0

def calculate_recall_at_k(retrieved, ground_truth, k):
    """Recall at k."""
    return 1.0 if ground_truth in retrieved[:k] else 0.0

def calculate_reciprocal_rank(retrieved, ground_truth):
    """Reciprocal rank."""
    try:
        rank = retrieved.index(ground_truth) + 1
        return 1.0 / rank
    except ValueError:
        return 0.0
```

---

## Comparison Summary

### Performance Expectations

| Method | Accuracy | Tokens | Latency | Best For |
|--------|----------|--------|---------|----------|
| 1. Dense Only | ~25% | 0 LLM | Fastest | Quick semantic lookup |
| 2. BM25 Only | ~20% | 0 LLM | Fastest | Keyword-heavy queries |
| 3. Hybrid (RRF) | ~30% | 0 LLM | Fast | Ablation study |
| 4. LLM Only | Fails | Max | Context overflow | <50 tools only |
| 5. Dense + LLM | ~43% | ~50% reduction | Medium | Semantic queries |
| 6. BM25 + LLM | ~38% | ~50% reduction | Medium | Technical terms |
| 7. Hybrid + LLM | **>50%** | ~50% reduction | Medium | All query types |

### When to Use Each Method

| Scenario | Recommended Method |
|----------|-------------------|
| Speed critical, no LLM available | Method 1 or 2 |
| Small toolset (<50 tools) | Method 4 |
| General purpose | Method 7 (Hybrid + LLM) |
| Keyword-heavy domain | Method 6 (BM25 + LLM) |
| Semantic understanding needed | Method 5 (Dense + LLM) |
| Resource constrained | Method 3 (Hybrid, no LLM) |

### Trade-off Analysis

```
                    Accuracy
                       ↑
                       │      ★ Hybrid+LLM (7)
                       │    ★ Dense+LLM (5)
                       │   ★ BM25+LLM (6)
                       │  ★ Hybrid (3)
                       │ ★ Dense (1)
                       │★ BM25 (2)
                       │
                       │                    ✗ LLM Only (4) [Fails]
                       └──────────────────────────→ Token Cost
```

---

## References

1. Gan, T., & Sun, Q. (2025). RAG-MCP: Mitigating Prompt Bloat in LLM Tool Selection via Retrieval-Augmented Generation. *arXiv preprint arXiv:2505.03275*.

2. Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*.

3. Cormack, G. V., Clarke, C. L., & Buettcher, S. (2009). Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods. *SIGIR*.

4. Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP-IJCNLP*.

---

*Last Updated: November 2024*
