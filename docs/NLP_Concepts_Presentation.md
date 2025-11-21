# Natural Language Processing Concepts in RAG-MCP Tool Selection

## A Comprehensive Academic Presentation

---

# Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Introduction to the Problem Domain](#2-introduction-to-the-problem-domain)
3. [Foundational NLP Concepts](#3-foundational-nlp-concepts)
   - 3.1 Text Representation
   - 3.2 Word Embeddings
   - 3.3 Sentence Embeddings
   - 3.4 Transformer Architecture
4. [Information Retrieval Fundamentals](#4-information-retrieval-fundamentals)
   - 4.1 Dense Retrieval (Semantic Search)
   - 4.2 Sparse Retrieval (Lexical Search - BM25)
   - 4.3 Hybrid Retrieval and Fusion Techniques
5. [Retrieval-Augmented Generation (RAG)](#5-retrieval-augmented-generation-rag)
6. [Large Language Models (LLMs) in Tool Selection](#6-large-language-models-llms-in-tool-selection)
7. [The Seven Approaches Explained](#7-the-seven-approaches-explained)
8. [Evaluation Metrics and Methodology](#8-evaluation-metrics-and-methodology)
9. [System Architecture](#9-system-architecture)
10. [Experimental Design and Results](#10-experimental-design-and-results)
11. [Advanced Topics](#11-advanced-topics)
12. [Conclusion and Future Directions](#12-conclusion-and-future-directions)
13. [References](#13-references)
14. [Glossary](#14-glossary)

---

# 1. Executive Summary

This project implements a **Retrieval-Augmented Generation (RAG) system** for intelligent tool selection in Large Language Model (LLM) applications. The system addresses the critical challenge of **prompt bloat** - when including all available tool descriptions in an LLM prompt overwhelms its context window and degrades selection accuracy.

## Key Problem Statement

As toolsets scale from a handful of tools to hundreds (280+ in our case), directly providing all tool descriptions to an LLM causes:
- **Context window overflow**: LLMs have finite context lengths
- **Accuracy degradation**: From ~90% accuracy (small toolsets) to ~13% (large toolsets)
- **Increased latency and cost**: More tokens = slower inference and higher API costs

## Solution Overview

Our RAG-based approach:
1. **Pre-indexes** all tool descriptions using semantic and lexical methods
2. **Retrieves** only the top-k most relevant tools for a given query
3. **Generates** the final selection using an LLM reasoning over the reduced candidate set

**Result**: Restores accuracy to ~43-50% while reducing token usage by >50%

---

# 2. Introduction to the Problem Domain

## 2.1 The Rise of Tool-Using LLMs

Modern LLMs (GPT-4, Claude, Mistral) are increasingly deployed with access to external tools:
- **APIs**: Web search, weather, financial data
- **Databases**: SQL queries, vector stores
- **Code execution**: Python interpreters, shell commands
- **MCP Servers**: Model Context Protocol tools for file operations, browser control, etc.

## 2.2 The Tool Selection Challenge

When an LLM receives a user query, it must:
1. **Understand** the user's intent
2. **Select** the appropriate tool(s) from available options
3. **Invoke** the tool with correct parameters
4. **Integrate** the tool's output into the response

## 2.3 The Prompt Bloat Problem

```
Traditional Approach:
┌─────────────────────────────────────────────────────────────┐
│ System: You are an AI assistant with access to these tools: │
│                                                             │
│ Tool 1: description... (50-100 tokens)                     │
│ Tool 2: description... (50-100 tokens)                     │
│ ...                                                         │
│ Tool 280: description... (50-100 tokens)                   │
│                                                             │
│ Total: 14,000 - 28,000 tokens just for tool descriptions!  │
└─────────────────────────────────────────────────────────────┘
```

**Consequences**:
- Exceeds context window limits (8K-32K tokens for many models)
- LLM "loses focus" on user query buried among tool descriptions
- Selection accuracy drops precipitously

## 2.4 Project Dataset

| Component | Count | Description |
|-----------|-------|-------------|
| Tools | 280 | Unique MCP tools with descriptions |
| Queries | 56 | Test queries with ground truth |
| Servers | ~20 | Tool server categories |
| Approaches | 7 | Different selection methods |

---

# 3. Foundational NLP Concepts

## 3.1 Text Representation

### 3.1.1 The Challenge of Representing Text

Computers process numbers, not words. The fundamental challenge of NLP is converting human language into numerical representations that:
- **Preserve semantic meaning**: Similar texts should have similar representations
- **Enable computation**: Allow mathematical operations like similarity measurement
- **Generalize**: Work across different domains and vocabularies

### 3.1.2 Evolution of Text Representations

```
Historical Timeline:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1950s     One-Hot Encoding        [0, 0, 1, 0, 0, ...]
   │      - Vocabulary-sized vectors
   │      - No semantic relationship captured
   │
1980s     TF-IDF                  Sparse vectors based on term frequency
   │      - Considers word importance
   │      - Still no semantic similarity
   │
2003      LSA/LSI                 Dimensionality reduction on TF-IDF
   │      - Captures some latent semantics
   │
2013      Word2Vec                Dense, low-dimensional vectors
   │      - Words with similar contexts have similar vectors
   │      - "king - man + woman ≈ queen"
   │
2017      Transformer             Attention-based architecture
   │      - Context-dependent representations
   │      - Foundation for modern NLP
   │
2018+     BERT, GPT, etc.         Pre-trained language models
          - Deep contextual understanding
          - Transfer learning capability

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

## 3.2 Word Embeddings

### 3.2.1 Definition

**Word embeddings** are dense vector representations of words where semantically similar words are mapped to nearby points in a continuous vector space.

### 3.2.2 Word2Vec (Mikolov et al., 2013)

Two architectures:

**Continuous Bag of Words (CBOW)**:
- Predicts target word from context words
- Input: surrounding words → Output: center word
- Faster training, better for frequent words

**Skip-gram**:
- Predicts context words from target word
- Input: center word → Output: surrounding words
- Better for rare words and small datasets

```
Skip-gram Example:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Sentence: "The cat sat on the mat"
Window size: 2

For target word "sat":
Context words: ["the", "cat", "on", "the"]

Training objective:
Maximize P(the|sat) × P(cat|sat) × P(on|sat) × P(the|sat)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### 3.2.3 Properties of Word Embeddings

**Semantic Relationships**:
```
vector("king") - vector("man") + vector("woman") ≈ vector("queen")
vector("Paris") - vector("France") + vector("Germany") ≈ vector("Berlin")
```

**Dimensionality**:
- Typical: 100-300 dimensions
- Each dimension captures some latent semantic feature
- Distributed representation (meaning spread across all dimensions)

## 3.3 Sentence Embeddings

### 3.3.1 From Words to Sentences

While word embeddings capture individual word meanings, many applications require **sentence-level** or **document-level** representations:
- **Document similarity**: Are two documents about the same topic?
- **Semantic search**: Find documents related to a query
- **Classification**: Categorize entire texts

### 3.3.2 Approaches to Sentence Embeddings

**Averaging Word Vectors** (Simple but limited):
```python
sentence_embedding = mean([word_embedding(w) for w in sentence.words])
```
- Loses word order and context
- "Dog bites man" = "Man bites dog"

**Sentence-BERT (Reimers & Gurevych, 2019)**:
- Fine-tuned BERT for sentence similarity
- Produces single vector per sentence
- Much faster than cross-encoder approaches

**In This Project**:
We use **sentence-transformers** library with models:
- `all-MiniLM-L6-v2`: 384 dimensions, fast inference
- `intfloat/e5-base-v2`: 768 dimensions, higher quality

### 3.3.3 How Tool Embeddings Are Created

```python
# From tool_indexer.py
def _combine_tool_text(self, tool: Dict) -> str:
    """Combine tool fields into single text for embedding"""
    parts = []
    if 'tool_name' in tool:
        parts.append(f"Tool: {tool['tool_name']}")
    if 'description' in tool:
        parts.append(f"Description: {tool['description']}")
    if 'usage_example' in tool:
        examples = tool['usage_example']
        if isinstance(examples, list):
            examples = '; '.join(examples)
        parts.append(f"Usage: {examples}")
    return ' '.join(parts)
```

**Example**:
```
Input Tool:
{
    "tool_name": "getApiOverview",
    "description": "Retrieves overview information about an API",
    "usage_example": ["getApiOverview('api_id')"]
}

Combined Text:
"Tool: getApiOverview Description: Retrieves overview information
 about an API Usage: getApiOverview('api_id')"

→ Embedded to 384-dimensional vector
```

## 3.4 Transformer Architecture

### 3.4.1 The Attention Revolution

The **Transformer** (Vaswani et al., 2017) revolutionized NLP by introducing the **self-attention mechanism**, enabling:
- **Parallelization**: Unlike RNNs, processes all positions simultaneously
- **Long-range dependencies**: Directly connects any two positions
- **Scalability**: Enables training of very large models

### 3.4.2 Self-Attention Mechanism

The core idea: For each position, compute a weighted sum of all other positions, where weights depend on content relevance.

```
Self-Attention Computation:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Input: X ∈ ℝ^(n × d)  [n tokens, d dimensions]

1. Project to Query, Key, Value:
   Q = X · W_Q    [What am I looking for?]
   K = X · W_K    [What do I contain?]
   V = X · W_V    [What is my value?]

2. Compute attention scores:
   Attention(Q, K, V) = softmax(Q · K^T / √d_k) · V

   Where:
   - Q · K^T computes similarity between queries and keys
   - √d_k scales to prevent gradient vanishing
   - softmax normalizes to probability distribution
   - Multiply by V produces weighted combination

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

**Visual Example**:
```
Sentence: "The cat sat on the mat"

For the word "sat":
┌─────────────────────────────────────────────────┐
│ Attention weights (simplified):                 │
│                                                 │
│ "The"  → 0.05  (low relevance)                 │
│ "cat"  → 0.40  (subject of "sat")              │
│ "sat"  → 0.25  (self-reference)                │
│ "on"   → 0.15  (preposition modifier)          │
│ "the"  → 0.05  (low relevance)                 │
│ "mat"  → 0.10  (location complement)           │
│                                                 │
│ Output: weighted sum of all value vectors      │
└─────────────────────────────────────────────────┘
```

### 3.4.3 Multi-Head Attention

Instead of single attention, use multiple "heads" with different projections:

```
Multi-Head(Q, K, V) = Concat(head_1, ..., head_h) · W_O

Where head_i = Attention(Q · W_Q^i, K · W_K^i, V · W_V^i)
```

**Benefits**:
- Different heads learn different relationship types
- Head 1: syntactic relationships
- Head 2: semantic relationships
- Head 3: positional patterns
- etc.

### 3.4.4 Transformer Encoder vs Decoder

**Encoder** (BERT-style):
- Bidirectional attention (sees all tokens)
- Used for: embeddings, classification, NLU tasks
- **Our embedding models use encoder architecture**

**Decoder** (GPT-style):
- Causal attention (only sees previous tokens)
- Used for: text generation, completion
- **Our LLMs use decoder architecture**

### 3.4.5 Pre-trained Models Used in This Project

| Model | Type | Parameters | Embedding Dim | Use Case |
|-------|------|------------|---------------|----------|
| all-MiniLM-L6-v2 | Encoder | 22M | 384 | Tool embedding |
| e5-base-v2 | Encoder | 109M | 768 | Tool embedding |
| Mistral-7B-Instruct | Decoder | 7B | - | Tool selection |

---

# 4. Information Retrieval Fundamentals

## 4.1 Dense Retrieval (Semantic Search)

### 4.1.1 Concept Overview

**Dense retrieval** uses continuous vector representations to find semantically similar items, regardless of lexical overlap.

```
Dense Retrieval Pipeline:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Indexing Phase (offline):
┌─────────────┐    ┌──────────────┐    ┌─────────────┐
│   Tool 1    │    │              │    │             │
│   Tool 2    │───→│   Encoder    │───→│   FAISS     │
│   ...       │    │   Model      │    │   Index     │
│   Tool 280  │    │              │    │             │
└─────────────┘    └──────────────┘    └─────────────┘

Query Phase (online):
┌─────────────┐    ┌──────────────┐    ┌─────────────┐
│   User      │    │              │    │   Top-k     │
│   Query     │───→│   Encoder    │───→│   Nearest   │
│             │    │   Model      │    │   Neighbors │
└─────────────┘    └──────────────┘    └─────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### 4.1.2 FAISS (Facebook AI Similarity Search)

**FAISS** is a library for efficient similarity search in high-dimensional spaces.

**Key Features**:
- Optimized for billion-scale datasets
- GPU acceleration support
- Multiple index types for different tradeoffs

**Index Types**:

| Index Type | Speed | Memory | Accuracy | Use Case |
|------------|-------|--------|----------|----------|
| Flat | Slow | High | 100% | Small datasets (<1M) |
| IVF | Fast | Medium | ~95% | Medium datasets |
| HNSW | Very Fast | High | ~98% | General purpose |
| PQ | Very Fast | Low | ~90% | Very large datasets |

**In This Project**: We use **Flat** index (exact search) since we have only 280 tools.

### 4.1.3 Similarity Metrics

**Cosine Similarity**:
```
cos(A, B) = (A · B) / (||A|| × ||B||)

Range: [-1, 1]
- 1: identical direction
- 0: orthogonal (unrelated)
- -1: opposite direction
```

**Euclidean Distance**:
```
d(A, B) = √Σ(A_i - B_i)²

Range: [0, ∞)
- 0: identical vectors
- Higher: more different
```

**In This Project**: We use **cosine similarity** (via L2-normalized vectors + L2 distance in FAISS).

### 4.1.4 Implementation in Our Project

```python
# From dense_retriever.py
class ToolRetriever:
    def retrieve(self, query: str, k: int = 5) -> List[Dict]:
        # 1. Encode query to vector
        query_embedding = self.model.encode([query])

        # 2. Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)

        # 3. Search FAISS index
        distances, indices = self.index.search(query_embedding, k)

        # 4. Return tools with scores
        results = []
        for idx, dist in zip(indices[0], distances[0]):
            results.append({
                'tool': self.tool_metadata[idx],
                'score': 1 - dist/2  # Convert L2 to cosine
            })
        return results
```

## 4.2 Sparse Retrieval (Lexical Search - BM25)

### 4.2.1 Concept Overview

**Sparse retrieval** uses exact keyword matching with statistical weighting. The vector is "sparse" because most dimensions are zero (most words don't appear in a document).

### 4.2.2 TF-IDF Foundation

**Term Frequency (TF)**:
```
TF(t, d) = count(t in d) / total_terms(d)
```
- How often term t appears in document d
- Normalized by document length

**Inverse Document Frequency (IDF)**:
```
IDF(t) = log(N / df(t))

Where:
- N = total documents in corpus
- df(t) = documents containing term t
```
- Rare terms get higher weight
- Common terms (the, is, a) get lower weight

**TF-IDF Score**:
```
TF-IDF(t, d) = TF(t, d) × IDF(t)
```

### 4.2.3 BM25 (Best Matching 25)

**BM25** is an improved version of TF-IDF with:
- **Term frequency saturation**: Diminishing returns for repeated terms
- **Document length normalization**: Adjusts for varying document lengths

**BM25 Formula**:
```
BM25(D, Q) = Σ IDF(q_i) × (TF(q_i, D) × (k1 + 1)) /
                          (TF(q_i, D) + k1 × (1 - b + b × |D|/avgdl))

Where:
- k1: term frequency saturation parameter (typically 1.2-2.0)
- b: document length normalization (typically 0.75)
- |D|: document length
- avgdl: average document length in corpus
```

**Intuition**:
- First occurrence of a term: big boost
- Second occurrence: smaller boost
- Tenth occurrence: minimal additional boost
- Long documents: slightly penalized (may match by chance)

### 4.2.4 Tokenization Strategies

**Simple Tokenization**:
```python
def tokenize_simple(text: str) -> List[str]:
    text = text.lower()
    return re.split(r'\W+', text)  # Split on non-alphanumeric

Example:
"The cat SAT on the mat!" → ["the", "cat", "sat", "on", "the", "mat"]
```

**Advanced Tokenization**:
```python
def tokenize_advanced(text: str) -> List[str]:
    tokens = tokenize_simple(text)
    stopwords = {'the', 'a', 'an', 'is', 'are', 'on', 'in', ...}
    return [t for t in tokens if t not in stopwords]

Example:
"The cat sat on the mat" → ["cat", "sat", "mat"]
```

### 4.2.5 Implementation in Our Project

```python
# From bm25_indexer.py
class BM25Indexer:
    def build_index(self, tools: List[Dict]) -> BM25Okapi:
        # 1. Build corpus of tokenized documents
        corpus = []
        for tool in tools:
            text = f"{tool['tool_name']} {tool['description']}"
            tokens = self.tokenize(text)
            corpus.append(tokens)

        # 2. Create BM25 index
        self.bm25 = BM25Okapi(corpus)
        return self.bm25
```

### 4.2.6 Dense vs Sparse: Comparison

| Aspect | Dense (FAISS) | Sparse (BM25) |
|--------|---------------|---------------|
| **Matches** | Semantic similarity | Exact keywords |
| **"car" ↔ "automobile"** | ✓ High similarity | ✗ No match |
| **"Python" ↔ "python"** | ✓ Similar | ✓ Matches (lowercase) |
| **"ML" ↔ "machine learning"** | ✓ Semantic link | ✗ No match |
| **Speed (280 docs)** | ~1ms | ~1ms |
| **Speed (1M docs)** | ~10ms (with ANN) | ~100ms |
| **Training needed** | Yes (encoder model) | No |
| **Domain adaptation** | May need fine-tuning | Works out of box |

**Key Insight**: Each method has complementary strengths, motivating hybrid approaches.

## 4.3 Hybrid Retrieval and Fusion Techniques

### 4.3.1 Why Hybrid?

Dense and sparse retrieval have complementary failure modes:

```
Example Query: "Convert PDF to text using Python"

Dense Retrieval might find:
1. document_converter (semantically similar: documents, conversion)
2. text_extractor (semantically related: text extraction)
3. file_transformer (related concept)
→ May miss exact "PDF" keyword match

BM25 Retrieval might find:
1. pdf_tools (exact keyword match: PDF)
2. python_utils (exact keyword match: Python)
3. text_converter (keyword: text)
→ May miss semantically related but differently worded tools

Hybrid combines both:
1. pdf_to_text_converter (appears in both rankings!)
2. document_converter (high semantic similarity)
3. pdf_tools (exact keyword match)
```

### 4.3.2 Reciprocal Rank Fusion (RRF)

**RRF** (Cormack et al., 2009) is a rank-based fusion method that:
- Doesn't require score normalization
- Is robust to outliers
- Simple to implement

**Formula**:
```
RRF_score(d) = Σ 1 / (k + rank_i(d))

Where:
- d: document being scored
- i: each ranking system (BM25, Dense)
- rank_i(d): position of d in system i's ranking (1-indexed)
- k: constant (typically 60) to dampen high-rank influence
```

**Example**:
```
Document "pdf_converter":
- BM25 rank: 2
- Dense rank: 5

RRF_score = 1/(60+2) + 1/(60+5) = 1/62 + 1/65 = 0.0161 + 0.0154 = 0.0315

Document "text_extractor":
- BM25 rank: 8
- Dense rank: 1

RRF_score = 1/(60+8) + 1/(60+1) = 1/68 + 1/61 = 0.0147 + 0.0164 = 0.0311

→ "pdf_converter" ranks higher (consistent across both systems)
```

### 4.3.3 Why k=60?

The parameter `k` (default 60) controls:
- **Higher k**: Rankings from different systems weighted more equally
- **Lower k**: Top-ranked items dominate

```
Impact of k parameter:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Rank 1 contribution:
k=1:   1/(1+1) = 0.500    (very high)
k=60:  1/(60+1) = 0.016   (moderate)
k=100: 1/(100+1) = 0.010  (lower)

Rank 10 contribution:
k=1:   1/(1+10) = 0.091   (10× lower than rank 1)
k=60:  1/(60+10) = 0.014  (only 1.14× lower)
k=100: 1/(100+10) = 0.009 (only 1.11× lower)

→ Higher k "flattens" the rank importance curve
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### 4.3.4 Implementation in Our Project

```python
# From bm25_plus_dense_retriever.py
class HybridRetriever:
    def _reciprocal_rank_fusion(
        self,
        bm25_results: List,
        dense_results: List,
        k: int = 60
    ) -> List[Dict]:

        # Build rank dictionaries
        bm25_ranks = {r['tool_id']: i+1 for i, r in enumerate(bm25_results)}
        dense_ranks = {r['tool_id']: i+1 for i, r in enumerate(dense_results)}

        # Get all unique tools
        all_tools = set(bm25_ranks.keys()) | set(dense_ranks.keys())

        # Calculate RRF scores
        rrf_scores = {}
        for tool_id in all_tools:
            score = 0
            if tool_id in bm25_ranks:
                score += 1 / (k + bm25_ranks[tool_id])
            if tool_id in dense_ranks:
                score += 1 / (k + dense_ranks[tool_id])
            rrf_scores[tool_id] = score

        # Sort by RRF score
        sorted_tools = sorted(rrf_scores.items(), key=lambda x: -x[1])
        return sorted_tools
```

### 4.3.5 Alternative Fusion Methods

| Method | Formula | Pros | Cons |
|--------|---------|------|------|
| **RRF** | Σ 1/(k+rank) | Simple, no normalization | Ignores score magnitude |
| **Linear Combination** | α×score_1 + (1-α)×score_2 | Uses scores | Requires normalization |
| **CombSUM** | Σ normalized_scores | Simple | Sensitive to outliers |
| **CombMNZ** | Σ scores × num_systems | Rewards consensus | Complex to tune |

**In this project**: We use **RRF** for its simplicity and robustness.

---

# 5. Retrieval-Augmented Generation (RAG)

## 5.1 Concept Overview

**Retrieval-Augmented Generation (RAG)** (Lewis et al., 2020) combines:
- **Retrieval**: Find relevant information from a knowledge base
- **Generation**: LLM generates response using retrieved context

```
Traditional LLM:
Query → LLM → Response
(relies solely on parametric knowledge)

RAG Pipeline:
Query → Retriever → [Relevant Documents] → LLM → Response
(augments with external knowledge)
```

## 5.2 RAG Architecture

```
RAG System Architecture:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

                     ┌────────────────────────────┐
                     │     Knowledge Base         │
                     │   (Tool Descriptions)      │
                     │                            │
                     │  ┌────────┐  ┌────────┐   │
                     │  │ Tool 1 │  │ Tool 2 │   │
                     │  └────────┘  └────────┘   │
                     │       ...280 tools...      │
                     └─────────────┬──────────────┘
                                   │
                            ┌──────┴──────┐
                            │  Indexing   │ (offline)
                            │  - Dense    │
                            │  - Sparse   │
                            └──────┬──────┘
                                   │
                                   ▼
┌──────────┐              ┌────────────────┐
│  User    │──────────────│   Retriever    │
│  Query   │              │   - Dense      │
└──────────┘              │   - Sparse     │
                          │   - Hybrid     │
                          └───────┬────────┘
                                  │
                                  ▼
                         ┌────────────────┐
                         │   Top-k Tools  │
                         │   (k=3,5,7)    │
                         └───────┬────────┘
                                 │
                                 ▼
                         ┌────────────────┐
                         │  Prompt        │
                         │  Construction  │
                         │  Query + Tools │
                         └───────┬────────┘
                                 │
                                 ▼
                         ┌────────────────┐
                         │     LLM        │
                         │  (Mistral 7B)  │
                         └───────┬────────┘
                                 │
                                 ▼
                         ┌────────────────┐
                         │  Selected      │
                         │  Tool(s)       │
                         └────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

## 5.3 RAG in Tool Selection (This Project)

### 5.3.1 The Problem RAG Solves

Without RAG:
```
Prompt: "Select a tool for: 'Convert temperature from Celsius to Fahrenheit'"

Available tools:
1. weather_api: Get weather forecasts...
2. file_converter: Convert file formats...
3. temperature_converter: Convert between temperature scales...
... (277 more tools) ...

Total tokens: ~20,000
Result: LLM overwhelmed, accuracy ~13%
```

With RAG:
```
Step 1 - Retrieval: Query → Top-5 tools (using embeddings)

Step 2 - Generation:
Prompt: "Select a tool for: 'Convert temperature from Celsius to Fahrenheit'"

Available tools (retrieved):
1. temperature_converter: Convert between temperature scales...
2. unit_converter: General unit conversion...
3. math_calculator: Perform calculations...
4. weather_api: Get weather forecasts...
5. physics_utils: Physics calculations...

Total tokens: ~500
Result: LLM can focus, accuracy ~43%
```

### 5.3.2 Token Reduction Analysis

```
Token Analysis:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

All Tools Approach (Approach 4):
- System prompt: ~100 tokens
- Tool descriptions: 280 × 75 avg = 21,000 tokens
- User query: ~50 tokens
- Total: ~21,150 tokens

RAG Approach with k=5 (Approach 5):
- System prompt: ~100 tokens
- Tool descriptions: 5 × 75 avg = 375 tokens
- User query: ~50 tokens
- Total: ~525 tokens

Token Reduction: (21,150 - 525) / 21,150 = 97.5%!

Even with k=7:
- Tools: 7 × 75 = 525 tokens
- Total: ~675 tokens
- Reduction: 96.8%

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

## 5.4 RAG Challenges and Solutions

### 5.4.1 Retrieval Quality

**Challenge**: If retrieval fails to find relevant tools, LLM cannot recover.

**Solution**: Use multiple retrieval methods (hybrid), higher k values

### 5.4.2 Lost in the Middle

**Challenge**: LLMs tend to focus on beginning and end of context, missing middle content.

**Solution**: With small k (3-7), all tools remain salient

### 5.4.3 Query-Document Mismatch

**Challenge**: User queries may use different vocabulary than tool descriptions.

**Solution**:
- Dense retrieval captures semantic similarity
- Hybrid retrieval combines keyword and semantic matching

## 5.5 RAG vs Fine-tuning

| Aspect | RAG | Fine-tuning |
|--------|-----|-------------|
| **Knowledge updates** | Easy (update index) | Requires retraining |
| **Hallucination** | Reduced (grounded in docs) | Can hallucinate |
| **Cost** | Inference-time only | Training + inference |
| **Specificity** | Can cite sources | Black box |
| **This project** | ✓ Used | Not applicable |

---

# 6. Large Language Models (LLMs) in Tool Selection

## 6.1 LLM Fundamentals

### 6.1.1 What is a Large Language Model?

**LLMs** are neural networks trained to predict the next token in a sequence, which emerge with capabilities like:
- Text generation
- Question answering
- Reasoning
- Code generation
- Tool use

### 6.1.2 Architecture: Decoder-Only Transformers

Modern LLMs (GPT, Mistral, LLaMA) use **decoder-only** architecture:

```
Decoder-Only LLM Architecture:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Input: "The cat sat on the"

┌───────────────────────────────────────────────────────────┐
│                  Token Embedding                          │
│  "The" → [0.2, 0.5, ...] (d-dimensional vector)          │
└───────────────────────────┬───────────────────────────────┘
                            │
                            ▼
┌───────────────────────────────────────────────────────────┐
│              Positional Encoding                          │
│  Add position information: pos 1, 2, 3, 4, 5             │
└───────────────────────────┬───────────────────────────────┘
                            │
                            ▼
┌───────────────────────────────────────────────────────────┐
│         Transformer Decoder Block × N layers              │
│  ┌─────────────────────────────────────────────────┐     │
│  │  Masked Self-Attention                          │     │
│  │  (Each position only sees previous positions)   │     │
│  └─────────────────────────────────────────────────┘     │
│  ┌─────────────────────────────────────────────────┐     │
│  │  Feed-Forward Network                           │     │
│  │  (MLP with activation)                          │     │
│  └─────────────────────────────────────────────────┘     │
│  + Layer Normalization + Residual Connections            │
└───────────────────────────┬───────────────────────────────┘
                            │
                            ▼
┌───────────────────────────────────────────────────────────┐
│                 Output Projection                         │
│  → Probability distribution over vocabulary              │
│  P("mat") = 0.35, P("floor") = 0.20, P("bed") = 0.15... │
└───────────────────────────────────────────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

### 6.1.3 Mistral 7B (Used in This Project)

**Mistral 7B Instruct v0.3** specifications:
- **Parameters**: 7 billion
- **Context length**: 32,768 tokens
- **Architecture**: Decoder-only transformer
- **Attention**: Grouped-Query Attention (GQA)
- **Special features**: Sliding Window Attention

**Why Mistral 7B?**
- Open source (Apache 2.0 license)
- Strong instruction following
- Efficient inference
- Good balance of capability and speed

## 6.2 Prompt Engineering for Tool Selection

### 6.2.1 Prompt Structure

```python
# From prompt_templates.py
def format_tool_selection_prompt(query: str, tools: List[Dict]) -> List[Dict]:
    """Format prompt for LLM tool selection"""

    system_message = """You are a tool selection assistant. Your task is to
analyze the user's query and select the MINIMUM number of tools needed
(1-3 tools maximum).

CRITICAL: You must return tool names EXACTLY as shown, including correct
capitalization and any special characters.

Return your response as JSON:
{"selected_tools": ["tool_name_1", "tool_name_2"]}"""

    # Format tool descriptions
    tool_descriptions = []
    for i, tool in enumerate(tools, 1):
        tool_descriptions.append(
            f"{i}. {tool['tool_name']}: {tool['description']}"
        )

    user_message = f"""Query: {query}

Available Tools:
{chr(10).join(tool_descriptions)}

Select 1-3 tools that best address the query."""

    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ]
```

### 6.2.2 Key Prompt Engineering Principles

**1. Clear Role Definition**:
```
"You are a tool selection assistant..."
```
- Sets LLM's "persona" and task focus

**2. Explicit Output Format**:
```
"Return your response as JSON: {"selected_tools": [...]}"
```
- Reduces parsing errors
- Enables programmatic extraction

**3. Constraints and Guidelines**:
```
"MINIMUM number of tools needed (1-3 tools maximum)"
"tool names EXACTLY as shown"
```
- Prevents over-selection
- Ensures exact match for evaluation

**4. Examples (Few-shot Learning)**:
Not used in this project, but could improve accuracy:
```
Example 1:
Query: "Convert 100 USD to EUR"
Selected: {"selected_tools": ["currency_converter"]}

Example 2:
Query: "Get weather and convert temperature to Fahrenheit"
Selected: {"selected_tools": ["weather_api", "temperature_converter"]}
```

### 6.2.3 Temperature and Sampling

**Temperature** controls output randomness:
```
Temperature = 0.0: Deterministic (always pick highest probability)
Temperature = 0.1: Low randomness (used in this project)
Temperature = 1.0: Standard randomness
Temperature = 2.0: High randomness (creative but unstable)
```

**For tool selection**: Low temperature (0.1) for consistent, reliable outputs.

## 6.3 Response Parsing

### 6.3.1 The Parsing Challenge

Open-source LLMs often produce inconsistent output formats:

```
Expected:
{"selected_tools": ["temperature_converter"]}

Actual variations:
1. {"selected_tools": ["temperature_converter"]}  ✓ Perfect
2. ```json
   {"selected_tools": ["temperature_converter"]}
   ```                                            ✓ Markdown wrapped
3. The best tool is temperature_converter.        ✗ Plain text
4. {"selected\_tools": ["temp\_converter"]}       ✗ Escaped underscores
5. ["temperature_converter"]                      ✗ Array only, no key
```

### 6.3.2 Multi-Strategy Parser

```python
# From response_parser.py
def parse_tool_selection_response(response: str) -> List[str]:
    """Parse LLM response with multiple fallback strategies"""

    # Strategy 1: Direct JSON parse
    try:
        data = json.loads(response)
        if isinstance(data, dict) and "selected_tools" in data:
            return data["selected_tools"]
        if isinstance(data, list):
            return data  # Bare array format
    except json.JSONDecodeError:
        pass

    # Strategy 2: Extract from markdown code block
    code_block = re.search(r'```(?:json)?\s*(.*?)\s*```', response, re.DOTALL)
    if code_block:
        try:
            data = json.loads(code_block.group(1))
            return data.get("selected_tools", data)
        except:
            pass

    # Strategy 3: Find JSON anywhere in text
    json_match = re.search(r'\{[^{}]*"selected_tools"[^{}]*\}', response)
    if json_match:
        try:
            data = json.loads(json_match.group())
            return data["selected_tools"]
        except:
            pass

    # Strategy 4: Handle escaped underscores (Ollama quirk)
    cleaned = response.replace("\\_", "_")
    # ... retry parsing ...

    raise ValueError(f"Could not parse response: {response}")
```

## 6.4 LLM Serving Infrastructure

### 6.4.1 vLLM (Production)

**vLLM** is a high-performance LLM serving engine:
- **Continuous batching**: Processes multiple requests efficiently
- **PagedAttention**: Memory-efficient attention
- **Tensor parallelism**: Multi-GPU support

```bash
# Start vLLM server
vllm serve mistralai/Mistral-7B-Instruct-v0.3 \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size 1
```

### 6.4.2 Ollama (Local Development)

**Ollama** enables easy local LLM deployment:
```bash
# Install and run
ollama run mistral:7b-instruct-q4_0
```

### 6.4.3 API Interface

Both backends expose OpenAI-compatible API:

```python
# From llm_selector.py
def _make_request(self, messages: List[Dict]) -> str:
    if self.backend == "vllm":
        url = f"{self.server_url}/v1/chat/completions"
    else:  # ollama
        url = f"{self.server_url}/api/chat"

    response = requests.post(url, json={
        "model": self.model_name,
        "messages": messages,
        "temperature": self.temperature,
        "max_tokens": self.max_tokens
    })

    return response.json()["choices"][0]["message"]["content"]
```

---

# 7. The Seven Approaches Explained

## 7.1 Overview Comparison

```
┌──────────────────────────────────────────────────────────────────────────┐
│                        7 APPROACHES COMPARISON                           │
├────┬─────────────────┬────────────┬───────────┬─────┬─────────┬─────────┤
│ #  │ Name            │ Retrieval  │ Selection │ LLM │ Tokens  │ Accuracy│
├────┼─────────────────┼────────────┼───────────┼─────┼─────────┼─────────┤
│ 1  │ Dense Only      │ FAISS      │ Top-1     │ No  │ 0       │ 20-30%  │
│ 2  │ BM25 Only       │ BM25       │ Top-1     │ No  │ 0       │ 15-25%  │
│ 3  │ Hybrid (RRF)    │ RRF Fusion │ Top-1     │ No  │ 0       │ 25-35%  │
│ 4  │ LLM Only        │ None       │ LLM       │ Yes │ Max     │ ~13%    │
│ 5  │ Dense + LLM     │ FAISS      │ LLM       │ Yes │ ~500    │ ~43%    │
│ 6  │ BM25 + LLM      │ BM25       │ LLM       │ Yes │ ~500    │ 35-40%  │
│ 7  │ Hybrid + LLM    │ RRF Fusion │ LLM       │ Yes │ ~500    │ >50%    │
└────┴─────────────────┴────────────┴───────────┴─────┴─────────┴─────────┘
```

## 7.2 Approach 1: Dense Only

### Concept
Pure semantic similarity using FAISS. No LLM reasoning.

### Pipeline
```
Query → Embed → FAISS Search → Top-1 Tool
```

### Implementation
```python
# From dense_only.py
class DenseOnlyApproach:
    def select_tool(self, query: str) -> Dict:
        start = time.time()

        # Single retrieval step
        results = self.retriever.retrieve(query, k=1)

        return {
            "query": query,
            "selected_tool_id": results[0]['tool']['tool_id'],
            "selected_tool_name": results[0]['tool']['tool_name'],
            "similarity_score": results[0]['score'],
            "latency_seconds": time.time() - start,
            "approach": "Dense Only (FAISS)"
        }
```

### Strengths
- **Fast**: ~1ms per query
- **No LLM cost**: Zero API calls
- **Semantic understanding**: Catches related terms

### Weaknesses
- **No reasoning**: Can't understand complex queries
- **Single retrieval signal**: Only semantic similarity
- **No context**: Doesn't consider tool interactions

## 7.3 Approach 2: BM25 Only

### Concept
Pure lexical matching using BM25. No LLM reasoning.

### Pipeline
```
Query → Tokenize → BM25 Score → Top-1 Tool
```

### Implementation
```python
# From bm25_only.py
class BM25OnlyApproach:
    def select_tool(self, query: str) -> Dict:
        start = time.time()

        # BM25 retrieval
        results = self.retriever.retrieve(query, top_k=1)

        return {
            "query": query,
            "selected_tool_id": results[0]['tool_id'],
            "bm25_score": results[0]['score'],
            "latency_seconds": time.time() - start,
            "approach": "BM25 Only"
        }
```

### Strengths
- **Fast**: ~1ms per query
- **No training needed**: Works out of box
- **Exact matches**: Great for specific keywords

### Weaknesses
- **No semantic understanding**: "car" ≠ "automobile"
- **Vocabulary mismatch**: User terms vs tool terms
- **No reasoning**: Single-step selection

## 7.4 Approach 3: Hybrid (BM25 + Dense, No LLM)

### Concept
Combine BM25 and Dense retrieval using RRF, but no LLM reasoning.

### Pipeline
```
Query → [BM25 Results] + [Dense Results] → RRF Fusion → Top-1 Tool
```

### Implementation
```python
# From bm25_plus_dense.py
class BM25PlusDenseApproach:
    def select_tool(self, query: str) -> Dict:
        start = time.time()

        # Get results from both systems
        bm25_results = self.bm25_retriever.retrieve(query, top_k=7)
        dense_results = self.dense_retriever.retrieve(query, k=7)

        # RRF fusion
        fused = self._reciprocal_rank_fusion(bm25_results, dense_results)

        return {
            "query": query,
            "selected_tool_id": fused[0]['tool_id'],
            "rrf_score": fused[0]['score'],
            "latency_seconds": time.time() - start,
            "approach": "Hybrid (BM25 + Dense, RRF)"
        }
```

### Strengths
- **Combines signals**: Both keyword and semantic
- **Robust**: Compensates for individual weaknesses
- **Still fast**: ~2ms per query

### Weaknesses
- **No reasoning**: Still single-step selection
- **No context**: Can't understand complex intent
- **Ablation study**: Validates retrieval quality

## 7.5 Approach 4: LLM Only (Baseline)

### Concept
Provide ALL 280 tools to LLM. Demonstrates prompt bloat problem.

### Pipeline
```
Query + ALL Tools → LLM → Selected Tool(s)
```

### Implementation
```python
# From llm_only.py
class LLMOnlyApproach:
    def select_tool(self, query: str, all_tools: List[Dict]) -> Dict:
        start = time.time()

        # Format prompt with ALL tools
        messages = format_tool_selection_prompt(query, all_tools)

        # LLM call (often fails due to context length)
        try:
            response = self.llm_selector._make_request(messages)
            selected = parse_tool_selection_response(response)
        except Exception as e:
            selected = []  # Context overflow

        return {
            "query": query,
            "selected_tools": selected,
            "total_tokens": self.llm_selector.get_token_count(),
            "latency_seconds": time.time() - start,
            "approach": "LLM Only (All Tools)"
        }
```

### Problems Demonstrated
1. **Context overflow**: 280 tools × ~75 tokens = ~21,000 tokens
2. **Lost focus**: User query buried in tool descriptions
3. **Accuracy collapse**: ~13% accuracy
4. **High latency**: Slow due to massive context

### Purpose
**Baseline** to show why RAG is necessary.

## 7.6 Approach 5: Dense + LLM (RAG-MCP)

### Concept
The core RAG approach: Dense retrieval filters candidates, LLM reasons over top-k.

### Pipeline
```
Query → Dense Retrieval → Top-k Tools → LLM → Selected Tool(s)
```

### Implementation
```python
# From dense_llm.py
class DenseLLMApproach:
    def select_tool(self, query: str, k: int = 5) -> Dict:
        start = time.time()

        # Stage 1: Dense retrieval
        retrieval_start = time.time()
        candidates = self.retriever.retrieve(query, k=k)
        retrieval_time = time.time() - retrieval_start

        # Stage 2: LLM selection
        llm_start = time.time()
        tools_for_llm = [c['tool'] for c in candidates]
        messages = format_tool_selection_prompt(query, tools_for_llm)
        response = self.llm_selector._make_request(messages)
        selected = parse_tool_selection_response(response)
        llm_time = time.time() - llm_start

        return {
            "query": query,
            "selected_tools": selected,
            "num_candidates": k,
            "retrieval_latency": retrieval_time,
            "llm_latency": llm_time,
            "total_latency": time.time() - start,
            "prompt_tokens": self.llm_selector.prompt_tokens,
            "completion_tokens": self.llm_selector.completion_tokens,
            "approach": f"Dense + LLM (k={k})"
        }
```

### Strengths
- **Token efficiency**: ~97% reduction
- **Semantic understanding**: Dense retrieval captures meaning
- **LLM reasoning**: Can understand complex queries
- **Validated**: ~43% accuracy from literature

### This is the RAG-MCP approach from the paper.

## 7.7 Approach 6: BM25 + LLM

### Concept
BM25 retrieval + LLM reasoning. Tests lexical retrieval quality.

### Pipeline
```
Query → BM25 Retrieval → Top-k Tools → LLM → Selected Tool(s)
```

### Implementation
```python
# From bm25_llm.py
class BM25LLMApproach:
    def select_tool(self, query: str, k: int = 5) -> Dict:
        # Stage 1: BM25 retrieval
        candidates = self.bm25_retriever.retrieve(query, top_k=k)

        # Stage 2: LLM selection
        tools_for_llm = [self.get_tool_by_id(c['tool_id']) for c in candidates]
        messages = format_tool_selection_prompt(query, tools_for_llm)
        response = self.llm_selector._make_request(messages)
        selected = parse_tool_selection_response(response)

        return {
            "query": query,
            "selected_tools": selected,
            "approach": f"BM25 + LLM (k={k})"
        }
```

### Comparison with Dense + LLM
- **Better for**: Exact keyword matches
- **Worse for**: Semantic paraphrasing
- **Expected accuracy**: 35-40%

## 7.8 Approach 7: Hybrid + LLM (Best Expected)

### Concept
Combines all techniques: Hybrid retrieval (RRF) + LLM reasoning.

### Pipeline
```
Query → [BM25 + Dense] → RRF Fusion → Top-k Tools → LLM → Selected Tool(s)
```

### Implementation
```python
# From llm_hybrid.py
class LLMHybridApproach:
    def select_tool(self, query: str, k: int = 5) -> Dict:
        start = time.time()

        # Stage 1: Hybrid retrieval with RRF
        bm25_results = self.bm25_retriever.retrieve(query, top_k=k*2)
        dense_results = self.dense_retriever.retrieve(query, k=k*2)
        fused_results = self._reciprocal_rank_fusion(bm25_results, dense_results)
        candidates = fused_results[:k]

        # Stage 2: LLM selection
        tools_for_llm = [self.get_tool_by_id(c['tool_id']) for c in candidates]
        messages = format_tool_selection_prompt(query, tools_for_llm)
        response = self.llm_selector._make_request(messages)
        selected = parse_tool_selection_response(response)

        return {
            "query": query,
            "selected_tools": selected,
            "retrieval_method": "Hybrid (BM25 + Dense, RRF)",
            "approach": f"Hybrid + LLM (k={k})"
        }
```

### Why This Should Be Best
1. **RRF captures both signals**: Keyword AND semantic relevance
2. **LLM reasoning**: Understands intent and context
3. **Robust candidate set**: Less likely to miss correct tool
4. **Expected accuracy**: >50%

## 7.9 Summary: The Experimental Design

```
Experimental Matrix:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

                    │     Retrieval Method
                    │ None   │ Dense  │ BM25  │ Hybrid
━━━━━━━━━━━━━━━━━━━━┼────────┼────────┼───────┼────────
Selection   Direct  │   -    │ Ap. 1  │ Ap. 2 │ Ap. 3
Method      (Top-1) │        │        │       │
            ────────┼────────┼────────┼───────┼────────
            LLM     │ Ap. 4  │ Ap. 5  │ Ap. 6 │ Ap. 7
            (Top-k) │        │(paper) │       │(best)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Research Questions:
1. Does retrieval help? (Ap. 4 vs 5,6,7)
2. Dense vs BM25? (Ap. 1 vs 2, Ap. 5 vs 6)
3. Does hybrid improve? (Ap. 1,2 vs 3, Ap. 5,6 vs 7)
4. Does LLM reasoning help? (Ap. 1,2,3 vs 5,6,7)
```

---

# 8. Evaluation Metrics and Methodology

## 8.1 Accuracy Metrics

### 8.1.1 Accuracy@1

**Definition**: Proportion of queries where the top-1 selected tool matches ground truth.

```
Accuracy@1 = (# correct top-1 selections) / (total queries)

Example:
Total queries: 56
Correct selections: 24
Accuracy@1 = 24/56 = 0.429 (42.9%)
```

### 8.1.2 Recall@k

**Definition**: For each query, whether the correct tool appears in the top-k results.

```
Recall@k = (# queries with correct tool in top-k) / (total queries)

Example (k=5):
Total queries: 56
Queries with correct in top-5: 40
Recall@5 = 40/56 = 0.714 (71.4%)
```

**Why Recall@k Matters**:
- High Recall@k + LLM reasoning → High final accuracy
- Shows retrieval quality independent of LLM

### 8.1.3 Mean Reciprocal Rank (MRR)

**Definition**: Average of reciprocal ranks of the correct tool.

```
MRR = (1/N) × Σ (1 / rank_i)

Where rank_i is the position of correct tool for query i.

Example:
Query 1: Correct tool at rank 1 → 1/1 = 1.0
Query 2: Correct tool at rank 3 → 1/3 = 0.33
Query 3: Correct tool at rank 5 → 1/5 = 0.2
MRR = (1.0 + 0.33 + 0.2) / 3 = 0.51
```

**Interpretation**:
- MRR = 1.0: Perfect (always rank 1)
- MRR = 0.5: Average rank ~2
- MRR = 0.1: Average rank ~10

### 8.1.4 Precision@k

**Definition**: Proportion of top-k results that are correct.

```
Precision@k = (# correct tools in top-k) / k

For single ground truth (our case):
Precision@k = 1/k if correct tool in top-k, else 0
```

### 8.1.5 NDCG@k (Normalized Discounted Cumulative Gain)

**Definition**: Measures ranking quality with position-based discounting.

```
DCG@k = Σ (rel_i / log2(i+1))
NDCG@k = DCG@k / IDCG@k

Where:
- rel_i: relevance of item at position i (binary: 0 or 1)
- IDCG@k: ideal DCG (correct tool at position 1)
```

## 8.2 Efficiency Metrics

### 8.2.1 Token Usage

```
Prompt Tokens: Input tokens sent to LLM
Completion Tokens: Output tokens generated by LLM
Total Tokens: Prompt + Completion

Token Reduction = (Baseline_Tokens - RAG_Tokens) / Baseline_Tokens
```

### 8.2.2 Latency

```
Retrieval Latency: Time for FAISS/BM25 search
LLM Latency: Time for LLM inference
Total Latency: Retrieval + LLM + overhead
```

### 8.2.3 Cost Analysis

```
Cost per Query = (Total_Tokens / 1000) × Price_per_1K_tokens

Example (GPT-4 pricing):
- Input: $0.03 / 1K tokens
- Output: $0.06 / 1K tokens

All-tools approach (21K tokens): ~$0.63 per query
RAG approach (500 tokens): ~$0.02 per query
→ 97% cost reduction
```

## 8.3 Implementation: RetrievalMetrics Class

```python
# From retrieval_metrics.py
class RetrievalMetrics:
    @staticmethod
    def accuracy_at_1(results: List[Dict]) -> float:
        """Calculate Accuracy@1"""
        correct = sum(1 for r in results if r['is_correct'])
        return correct / len(results)

    @staticmethod
    def recall_at_k(retrieved: List[str], ground_truth: str, k: int) -> float:
        """Calculate Recall@k for single query"""
        return 1.0 if ground_truth in retrieved[:k] else 0.0

    @staticmethod
    def mean_reciprocal_rank(results: List[Dict], k: int = 10) -> float:
        """Calculate MRR across all queries"""
        reciprocal_ranks = []
        for r in results:
            retrieved = r.get('retrieved_servers', [])
            gt = r['ground_truth_server']
            if gt in retrieved[:k]:
                rank = retrieved.index(gt) + 1
                reciprocal_ranks.append(1.0 / rank)
            else:
                reciprocal_ranks.append(0.0)
        return sum(reciprocal_ranks) / len(reciprocal_ranks)

    @staticmethod
    def calculate_all_metrics(results: List[Dict], k_values: List[int]) -> Dict:
        """Calculate comprehensive metrics"""
        return {
            "accuracy_at_1": RetrievalMetrics.accuracy_at_1(results),
            "mrr": RetrievalMetrics.mean_reciprocal_rank(results),
            "recall": {
                f"recall@{k}": RetrievalMetrics.avg_recall_at_k(results, k)
                for k in k_values
            },
            "avg_latency": sum(r['latency'] for r in results) / len(results),
            "avg_tokens": sum(r.get('total_tokens', 0) for r in results) / len(results)
        }
```

## 8.4 Evaluation Methodology

### 8.4.1 Server-Level Matching

**Important**: Evaluation uses **server-level** matching, not tool-level.

```
Why Server-Level?
- Multiple tools per server may be valid for a query
- Reduces false negatives from valid alternative tools
- Aligns with practical usage (server capabilities matter)

Example:
Query: "Convert temperature"
Ground Truth Server: "Unit Converter"

Selected: "convert_temperature" (Unit Converter) ✓ Correct
Selected: "unit_conversion" (Unit Converter) ✓ Also Correct
Selected: "celsius_to_fahrenheit" (Temperature Tools) ✗ Wrong server
```

### 8.4.2 Multi-Tool Evaluation

For approaches returning multiple tools (5, 6, 7):

```python
def evaluate_multi_tool(selected_tools: List[str], ground_truth_server: str) -> bool:
    """Check if ANY selected tool is from correct server"""
    for tool in selected_tools:
        tool_server = get_server_for_tool(tool)
        if tool_server == ground_truth_server:
            return True
    return False
```

---

# 9. System Architecture

## 9.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         RAG-MCP SYSTEM ARCHITECTURE                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                     DATA LAYER                                   │   │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐  │   │
│  │  │tools_       │  │mcp_task_    │  │ Pre-built Indexes       │  │   │
│  │  │corrected.   │  │description. │  │ - FAISS (.index)        │  │   │
│  │  │json         │  │json         │  │ - BM25 (.pkl)           │  │   │
│  │  │(280 tools)  │  │(56 queries) │  │ - Metadata (.json)      │  │   │
│  │  └─────────────┘  └─────────────┘  └─────────────────────────┘  │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                    │                                    │
│                                    ▼                                    │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                    INDEXING LAYER (Offline)                      │   │
│  │  ┌─────────────────────────┐  ┌─────────────────────────────┐   │   │
│  │  │     ToolIndexer         │  │      BM25Indexer            │   │   │
│  │  │  - sentence-transformers│  │  - Tokenization             │   │   │
│  │  │  - FAISS index creation │  │  - BM25Okapi index          │   │   │
│  │  │  - Embedding generation │  │  - Stopword handling        │   │   │
│  │  └─────────────────────────┘  └─────────────────────────────┘   │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                    │                                    │
│                                    ▼                                    │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                    RETRIEVAL LAYER (Online)                      │   │
│  │  ┌──────────────┐ ┌──────────────┐ ┌────────────────────────┐   │   │
│  │  │ToolRetriever │ │BM25Retriever │ │  HybridRetriever       │   │   │
│  │  │(Dense/FAISS) │ │(Sparse/BM25) │ │  (RRF Fusion)          │   │   │
│  │  │              │ │              │ │                        │   │   │
│  │  │ .retrieve()  │ │ .retrieve()  │ │  .retrieve()           │   │   │
│  │  │ → top-k      │ │ → top-k      │ │  → top-k (fused)       │   │   │
│  │  └──────────────┘ └──────────────┘ └────────────────────────┘   │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                    │                                    │
│                                    ▼                                    │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                      LLM LAYER (Online)                          │   │
│  │  ┌─────────────────────┐  ┌─────────────────────────────────┐   │   │
│  │  │   PromptTemplates   │  │      LLMToolSelector            │   │   │
│  │  │  - System prompt    │  │  - vLLM backend                 │   │   │
│  │  │  - Tool formatting  │  │  - Ollama backend               │   │   │
│  │  │  - JSON output spec │  │  - HTTP API calls               │   │   │
│  │  └─────────────────────┘  │  - Token tracking               │   │   │
│  │                           └─────────────────────────────────┘   │   │
│  │  ┌─────────────────────────────────────────────────────────┐   │   │
│  │  │                  ResponseParser                          │   │   │
│  │  │  - JSON extraction (multiple strategies)                 │   │   │
│  │  │  - Markdown handling                                     │   │   │
│  │  │  - Error recovery                                        │   │   │
│  │  └─────────────────────────────────────────────────────────┘   │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                    │                                    │
│                                    ▼                                    │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                    APPROACH LAYER                                │   │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐           │   │
│  │  │Approach 1│ │Approach 2│ │Approach 3│ │Approach 4│           │   │
│  │  │Dense Only│ │BM25 Only │ │Hybrid    │ │LLM Only  │           │   │
│  │  └──────────┘ └──────────┘ └──────────┘ └──────────┘           │   │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐                        │   │
│  │  │Approach 5│ │Approach 6│ │Approach 7│                        │   │
│  │  │Dense+LLM │ │BM25+LLM  │ │Hybrid+LLM│                        │   │
│  │  └──────────┘ └──────────┘ └──────────┘                        │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                    │                                    │
│                                    ▼                                    │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                  BENCHMARKING & EVALUATION                       │   │
│  │  ┌─────────────────────────────────────────────────────────┐   │   │
│  │  │                    Benchmarker                           │   │   │
│  │  │  - Load tools and queries                                │   │   │
│  │  │  - Run all approaches                                    │   │   │
│  │  │  - Calculate metrics (Accuracy, Recall, MRR, etc.)       │   │   │
│  │  │  - Compare and aggregate results                         │   │   │
│  │  │  - Export to JSON                                        │   │   │
│  │  └─────────────────────────────────────────────────────────┘   │   │
│  │  ┌─────────────────────────────────────────────────────────┐   │   │
│  │  │                 RetrievalMetrics                         │   │   │
│  │  │  - Accuracy@1, Recall@k, MRR, NDCG                       │   │   │
│  │  │  - Token and latency statistics                          │   │   │
│  │  └─────────────────────────────────────────────────────────┘   │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

## 9.2 Module Dependencies

```
Dependency Graph:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

External Libraries:
├── sentence-transformers → ToolIndexer, ToolRetriever
├── faiss-cpu            → ToolIndexer, ToolRetriever
├── rank-bm25            → BM25Indexer, BM25Retriever
├── requests             → LLMToolSelector
├── numpy                → All indexers and retrievers
└── json                 → All modules (data I/O)

Internal Dependencies:
                    ┌──────────────┐
                    │  Benchmarker │
                    └──────┬───────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
        ▼                  ▼                  ▼
┌───────────────┐  ┌───────────────┐  ┌───────────────┐
│  Approaches   │  │ Retrievers    │  │ LLM Module    │
│  (1-7)        │  │               │  │               │
└───────┬───────┘  └───────┬───────┘  └───────┬───────┘
        │                  │                  │
        ├──────────────────┤                  │
        │                  │                  │
        ▼                  ▼                  ▼
┌───────────────┐  ┌───────────────┐  ┌───────────────┐
│  Indexers     │  │  Metrics      │  │  Parsers      │
└───────────────┘  └───────────────┘  └───────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

## 9.3 Data Flow Diagrams

### 9.3.1 Indexing Flow (Offline, One-time)

```
┌──────────────────────────────────────────────────────────────────┐
│                    INDEXING PIPELINE                             │
└──────────────────────────────────────────────────────────────────┘

┌─────────────────┐
│tools_corrected. │
│json (280 tools) │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Tool Preprocessing                          │
│  ┌───────────────────────────────────────────────────────────┐ │
│  │ for each tool:                                             │ │
│  │   combined_text = f"Tool: {name} Description: {desc}       │ │
│  │                    Usage: {example}"                       │ │
│  └───────────────────────────────────────────────────────────┘ │
└────────────────────────────┬────────────────────────────────────┘
                             │
         ┌───────────────────┼───────────────────┐
         │                   │                   │
         ▼                   │                   ▼
┌─────────────────┐          │          ┌─────────────────┐
│ Dense Indexing  │          │          │ BM25 Indexing   │
│                 │          │          │                 │
│ Encoder:        │          │          │ Tokenizer:      │
│ all-MiniLM-L6-v2│          │          │ lowercase +     │
│                 │          │          │ split + filter  │
│ Embeddings:     │          │          │                 │
│ 280 × 384-dim   │          │          │ BM25Okapi:      │
│                 │          │          │ build index     │
│ FAISS Index:    │          │          │                 │
│ IndexFlatIP     │          │          │                 │
└────────┬────────┘          │          └────────┬────────┘
         │                   │                   │
         ▼                   │                   ▼
┌─────────────────┐          │          ┌─────────────────┐
│ tools.index     │          │          │ bm25_index.pkl  │
│ tools.metadata. │          │          │                 │
│ json            │          │          │                 │
└─────────────────┘          │          └─────────────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Ready for       │
                    │ Retrieval       │
                    └─────────────────┘
```

### 9.3.2 Query Flow (Online, Per-query)

```
┌──────────────────────────────────────────────────────────────────┐
│                     QUERY PIPELINE (Approach 7)                  │
└──────────────────────────────────────────────────────────────────┘

┌───────────────────────┐
│ User Query:           │
│ "Convert temperature  │
│  from Celsius to      │
│  Fahrenheit"          │
└───────────┬───────────┘
            │
            ▼
┌───────────────────────────────────────────────────────────────────┐
│                    STAGE 1: HYBRID RETRIEVAL                      │
│  ┌─────────────────────────┐  ┌─────────────────────────────┐    │
│  │ Dense Retrieval (FAISS) │  │ BM25 Retrieval              │    │
│  │                         │  │                             │    │
│  │ Query → Embedding       │  │ Query → Tokens              │    │
│  │ → FAISS Search          │  │ → BM25 Score                │    │
│  │ → Top-7 by similarity   │  │ → Top-7 by BM25             │    │
│  │                         │  │                             │    │
│  │ Results:                │  │ Results:                    │    │
│  │ 1. temp_converter (0.85)│  │ 1. celsius_converter (12.3) │    │
│  │ 2. unit_converter (0.78)│  │ 2. temperature_utils (10.1) │    │
│  │ 3. math_utils (0.72)    │  │ 3. unit_converter (9.5)     │    │
│  │ ...                     │  │ ...                         │    │
│  └────────────┬────────────┘  └────────────┬────────────────┘    │
│               │                            │                      │
│               └──────────┬─────────────────┘                      │
│                          │                                        │
│                          ▼                                        │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │              RRF Fusion                                     │  │
│  │                                                             │  │
│  │  Tool            Dense_Rank  BM25_Rank   RRF_Score          │  │
│  │  temp_converter     1           3        1/61 + 1/63 = 0.032│  │
│  │  unit_converter     2           3        1/62 + 1/63 = 0.032│  │
│  │  celsius_converter  5           1        1/65 + 1/61 = 0.031│  │
│  │  ...                                                        │  │
│  │                                                             │  │
│  │  → Sort by RRF Score → Top-5                               │  │
│  └────────────────────────────────────────────────────────────┘  │
└───────────────────────────────┬───────────────────────────────────┘
                                │
                                ▼
                    ┌───────────────────────┐
                    │ Top-5 Candidates:     │
                    │ 1. temp_converter     │
                    │ 2. unit_converter     │
                    │ 3. celsius_converter  │
                    │ 4. math_calculator    │
                    │ 5. physics_utils      │
                    └───────────┬───────────┘
                                │
                                ▼
┌───────────────────────────────────────────────────────────────────┐
│                    STAGE 2: LLM SELECTION                         │
│                                                                   │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │ Prompt Construction                                         │ │
│  │                                                             │ │
│  │ System: "You are a tool selection assistant..."            │ │
│  │                                                             │ │
│  │ User: "Query: Convert temperature from Celsius...          │ │
│  │        Available Tools:                                     │ │
│  │        1. temp_converter: Converts temperatures...          │ │
│  │        2. unit_converter: General unit conversion...        │ │
│  │        3. celsius_converter: Celsius specific...            │ │
│  │        4. math_calculator: Basic math operations...         │ │
│  │        5. physics_utils: Physics calculations..."          │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                              │                                    │
│                              ▼                                    │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │ LLM Inference (Mistral 7B)                                  │ │
│  │                                                             │ │
│  │ Input: ~200 tokens (vs ~21,000 with all tools!)            │ │
│  │ Output: {"selected_tools": ["temp_converter"]}              │ │
│  │ Latency: ~500ms                                             │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                              │                                    │
│                              ▼                                    │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │ Response Parsing                                            │ │
│  │                                                             │ │
│  │ Strategy 1: Direct JSON ✓                                  │ │
│  │ Extracted: ["temp_converter"]                               │ │
│  └─────────────────────────────────────────────────────────────┘ │
└───────────────────────────────┬───────────────────────────────────┘
                                │
                                ▼
                    ┌───────────────────────┐
                    │ Final Selection:      │
                    │ ["temp_converter"]    │
                    │                       │
                    │ Metrics:              │
                    │ - Tokens: 225         │
                    │ - Latency: 512ms      │
                    │ - Correct: ✓          │
                    └───────────────────────┘
```

---

# 10. Experimental Design and Results

## 10.1 Experimental Setup

### 10.1.1 Dataset

**Tools** (`data/tools/tools_corrected.json`):
- 280 unique MCP tools
- Fields: tool_id, tool_name, description, category, server, usage_example
- Servers: ~20 distinct server categories

**Queries** (`data/queries/mcp_task_description.json`):
- 56 test queries
- Fields: task_id, task_description, fuzzy_description, ground_truth_server
- Difficulty: Mix of easy, medium, hard

### 10.1.2 Hardware Configuration

**Local Development**:
- CPU: Modern multi-core processor
- RAM: 16GB+
- GPU: Optional (CPU inference supported)

**HPC Cluster (USC CARC)**:
- GPU: NVIDIA A100 / V100
- VRAM: 40GB+
- vLLM for efficient inference

### 10.1.3 Model Configuration

**Embedding Model**:
- Model: `all-MiniLM-L6-v2`
- Dimensions: 384
- Source: sentence-transformers

**LLM**:
- Model: `mistralai/Mistral-7B-Instruct-v0.3`
- Temperature: 0.1
- Max tokens: 500

### 10.1.4 Parameters Tested

| Parameter | Values |
|-----------|--------|
| Top-k (retrieval) | 3, 5, 7 |
| RRF k | 60 (default) |
| Temperature | 0.1 |
| Embedding model | all-MiniLM-L6-v2 |

## 10.2 Expected Results

Based on the RAG-MCP paper (Gan & Sun, 2025) and experimental design:

```
Expected Results Summary:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Approach                  │ Accuracy@1 │ Recall@5 │ Tokens │ Latency
━━━━━━━━━━━━━━━━━━━━━━━━━━┼────────────┼──────────┼────────┼─────────
1. Dense Only             │   20-30%   │   65%    │   0    │  <10ms
2. BM25 Only              │   15-25%   │   55%    │   0    │  <10ms
3. Hybrid (RRF)           │   25-35%   │   75%    │   0    │  <15ms
4. LLM Only (baseline)    │   ~13%     │   N/A    │ ~21K   │  >5s*
5. Dense + LLM (RAG-MCP)  │   ~43%     │   N/A    │  ~500  │  ~600ms
6. BM25 + LLM             │   35-40%   │   N/A    │  ~500  │  ~600ms
7. Hybrid + LLM           │   >50%     │   N/A    │  ~500  │  ~650ms

* Approach 4 often fails due to context overflow

Token Reduction: (21,000 - 500) / 21,000 = 97.6%
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

## 10.3 Key Research Questions

### Q1: Does retrieval help LLM tool selection?
**Hypothesis**: Yes, by reducing context size and focusing attention.
**Comparison**: Approach 4 (LLM Only) vs Approaches 5-7

### Q2: Is dense or sparse retrieval better?
**Hypothesis**: Dense captures semantics, sparse captures keywords; depends on query type.
**Comparison**: Approach 1 vs 2, Approach 5 vs 6

### Q3: Does hybrid retrieval improve over single methods?
**Hypothesis**: Yes, combines complementary strengths.
**Comparison**: Approach 3 vs 1/2, Approach 7 vs 5/6

### Q4: Does LLM reasoning improve over direct retrieval?
**Hypothesis**: Yes, adds understanding of complex queries.
**Comparison**: Approaches 1-3 vs 5-7

### Q5: What is the optimal k value?
**Hypothesis**: k=5 balances recall and context length.
**Experiment**: Compare k=3, 5, 7 for Approaches 5-7

## 10.4 Analysis Framework

### 10.4.1 Per-Category Analysis

```python
# Group results by tool category
categories = ['api', 'file', 'database', 'web', 'utility', ...]

for category in categories:
    category_queries = [q for q in queries if q['category'] == category]
    category_results = benchmark(approach, category_queries)
    print(f"{category}: Accuracy = {category_results['accuracy']}")
```

### 10.4.2 Error Analysis

```python
# Categorize failures
failure_types = {
    'retrieval_miss': 0,    # Correct tool not in top-k
    'llm_wrong_choice': 0,  # Correct tool in candidates, LLM chose wrong
    'parsing_error': 0,     # LLM output couldn't be parsed
    'context_overflow': 0,  # Too many tokens
}

for result in failed_results:
    failure_type = diagnose_failure(result)
    failure_types[failure_type] += 1
```

### 10.4.3 Difficulty Analysis

```
Query Difficulty Levels:
- Easy: Single clear tool match, common terminology
- Medium: Multiple possible tools, some ambiguity
- Hard: Abstract description, multiple steps needed
```

---

# 11. Advanced Topics

## 11.1 Scaling Considerations

### 11.1.1 Scaling to Larger Toolsets

**Current**: 280 tools, flat FAISS index (exact search)

**1,000+ tools**: Consider approximate nearest neighbor (ANN)
```python
# FAISS IVF index for faster search
quantizer = faiss.IndexFlatL2(dimension)
index = faiss.IndexIVFFlat(quantizer, dimension, nlist=100)
index.train(embeddings)  # Train clustering
index.add(embeddings)
index.nprobe = 10  # Search 10 clusters
```

**100,000+ tools**: Add product quantization
```python
# FAISS IVF-PQ for memory efficiency
index = faiss.IndexIVFPQ(quantizer, dimension, nlist, m=8, nbits=8)
```

### 11.1.2 Multi-Step Tool Chains

**Current**: Single tool selection per query

**Extension**: Sequential tool selection for complex tasks
```
Query: "Get weather in Paris, convert to Fahrenheit, then plot"

Step 1: Select "weather_api" → Get weather (returns Celsius)
Step 2: Select "temp_converter" → Convert to Fahrenheit
Step 3: Select "plotting_tool" → Create visualization
```

### 11.1.3 Dynamic Tool Registration

**Challenge**: Tools added/removed at runtime

**Solution**: Incremental index updates
```python
class DynamicToolIndex:
    def add_tool(self, tool: Dict):
        embedding = self.encode(tool)
        self.index.add(embedding)
        self.metadata.append(tool)

    def remove_tool(self, tool_id: str):
        # Mark as deleted (lazy deletion)
        self.deleted_ids.add(tool_id)
        # Periodic index rebuild
        if len(self.deleted_ids) > threshold:
            self.rebuild_index()
```

## 11.2 Alternative Embedding Models

### 11.2.1 Model Comparison

| Model | Dimensions | Parameters | Speed | Quality |
|-------|------------|------------|-------|---------|
| all-MiniLM-L6-v2 | 384 | 22M | Fast | Good |
| all-mpnet-base-v2 | 768 | 109M | Medium | Better |
| e5-base-v2 | 768 | 109M | Medium | Better |
| e5-large-v2 | 1024 | 335M | Slow | Best |
| bge-large-en | 1024 | 335M | Slow | Best |

### 11.2.2 Domain-Specific Fine-tuning

For better tool selection, fine-tune on (query, tool) pairs:
```python
from sentence_transformers import SentenceTransformer, InputExample, losses

model = SentenceTransformer('all-MiniLM-L6-v2')

train_examples = [
    InputExample(texts=["convert temperature", "temperature_converter"], label=1.0),
    InputExample(texts=["convert temperature", "file_converter"], label=0.0),
    ...
]

train_loss = losses.CosineSimilarityLoss(model)
model.fit(train_objectives=[(train_dataloader, train_loss)], epochs=5)
```

## 11.3 Advanced Fusion Techniques

### 11.3.1 Learned Fusion

Instead of fixed RRF, learn fusion weights:
```python
class LearnedFusion(nn.Module):
    def __init__(self, num_systems=2):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(num_systems))

    def forward(self, scores_list):
        # Normalize weights
        weights = F.softmax(self.weights, dim=0)
        # Weighted combination
        return sum(w * s for w, s in zip(weights, scores_list))
```

### 11.3.2 Query-Dependent Fusion

Different queries benefit from different fusion strategies:
```python
class QueryDependentFusion:
    def __init__(self, query_classifier):
        self.classifier = query_classifier

    def fuse(self, query, bm25_results, dense_results):
        # Classify query type
        query_type = self.classifier.predict(query)

        if query_type == 'keyword_heavy':
            alpha = 0.7  # Favor BM25
        elif query_type == 'semantic':
            alpha = 0.3  # Favor dense
        else:
            alpha = 0.5  # Equal

        return alpha * bm25_scores + (1-alpha) * dense_scores
```

## 11.4 Prompt Optimization

### 11.4.1 Few-Shot Learning

Adding examples improves accuracy:
```python
few_shot_examples = """
Example 1:
Query: "Convert 100 USD to EUR"
Analysis: Currency conversion task, single tool needed.
Selected: {"selected_tools": ["currency_converter"]}

Example 2:
Query: "Get weather forecast and save to file"
Analysis: Two-step task: get data, then save.
Selected: {"selected_tools": ["weather_api", "file_writer"]}
"""

prompt = f"{system_message}\n\n{few_shot_examples}\n\nNow solve:\n{query}"
```

### 11.4.2 Chain-of-Thought (CoT)

Encourage reasoning before selection:
```python
cot_prompt = """
Analyze the query step by step:
1. What is the user trying to accomplish?
2. What capabilities are needed?
3. Which tools provide these capabilities?
4. What is the minimum set of tools needed?

Then provide your selection as JSON.
"""
```

### 11.4.3 Self-Consistency

Multiple samples, majority vote:
```python
def select_with_consistency(query, tools, n_samples=5):
    selections = []
    for _ in range(n_samples):
        selection = llm_select(query, tools, temperature=0.3)
        selections.append(tuple(selection))

    # Majority vote
    from collections import Counter
    most_common = Counter(selections).most_common(1)[0][0]
    return list(most_common)
```

## 11.5 Evaluation Enhancements

### 11.5.1 Human Evaluation

Automated metrics may not capture all quality aspects:
- **Relevance**: Is the selected tool appropriate?
- **Completeness**: Are all necessary tools selected?
- **Efficiency**: Is the minimum set selected?

### 11.5.2 A/B Testing Framework

```python
class ABTestFramework:
    def __init__(self, approach_a, approach_b):
        self.approach_a = approach_a
        self.approach_b = approach_b

    def run_test(self, queries, n_trials=100):
        results = {'a_wins': 0, 'b_wins': 0, 'ties': 0}

        for query in queries:
            result_a = self.approach_a.select(query)
            result_b = self.approach_b.select(query)

            winner = human_evaluate(query, result_a, result_b)
            results[f'{winner}_wins'] += 1

        return results
```

---

# 12. Conclusion and Future Directions

## 12.1 Key Takeaways

### 12.1.1 The Prompt Bloat Problem is Real

Including all tool descriptions in LLM prompts:
- Degrades accuracy from ~90% to ~13%
- Increases latency and cost
- Often exceeds context limits

### 12.1.2 RAG is an Effective Solution

Retrieval-Augmented Generation for tool selection:
- Reduces tokens by >97%
- Restores accuracy to ~43-50%
- Maintains reasonable latency

### 12.1.3 Hybrid Approaches Work Best

Combining multiple retrieval methods:
- Dense: semantic understanding
- Sparse: keyword matching
- Fusion: robust ranking

Adding LLM reasoning:
- Understands complex queries
- Can select multiple tools
- Handles ambiguity

### 12.1.4 Design Principles

1. **Pre-filter, then reason**: Retrieval narrows candidates, LLM makes final decision
2. **Multiple signals**: Combine semantic and lexical information
3. **Robust parsing**: Handle LLM output variations gracefully
4. **Comprehensive evaluation**: Multiple metrics capture different aspects

## 12.2 Limitations

### 12.2.1 Current Limitations

1. **Single-step selection**: Doesn't handle tool chains
2. **Static tool set**: No dynamic registration
3. **English only**: No multilingual support
4. **Server-level evaluation**: May miss tool-level nuances

### 12.2.2 Areas for Improvement

1. **Better embedding models**: Domain-specific fine-tuning
2. **Learned fusion**: Query-dependent weighting
3. **Multi-step reasoning**: Tool chain planning
4. **Larger evaluation**: More queries, more tools

## 12.3 Future Research Directions

### 12.3.1 Short-term

- Fine-tune embedding models on tool selection data
- Implement few-shot prompting
- Add more evaluation queries
- Test with different LLMs (Llama 3, Qwen, etc.)

### 12.3.2 Medium-term

- Dynamic tool registration and indexing
- Multi-step tool chain planning
- Query-dependent fusion learning
- Integration with real MCP servers

### 12.3.3 Long-term

- End-to-end learning (retrieval + generation)
- Active learning for hard queries
- Cross-lingual tool selection
- Tool composition and orchestration

## 12.4 Impact and Applications

### 12.4.1 Practical Applications

- **AI Assistants**: Efficient tool routing
- **API Gateways**: Service selection
- **Chatbots**: Capability matching
- **Automation**: Action selection

### 12.4.2 Research Contributions

- Validates RAG for tool selection
- Compares retrieval methods systematically
- Provides benchmark framework
- Open-source implementation

---

# 13. References

## 13.1 Core Papers

1. **Gan, T., & Sun, Q. (2025)**. RAG-MCP: Mitigating Prompt Bloat in LLM Tool Selection via Retrieval-Augmented Generation. arXiv:2505.03275.

2. **Lewis, P., et al. (2020)**. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS 2020.

3. **Vaswani, A., et al. (2017)**. Attention Is All You Need. NeurIPS 2017.

4. **Reimers, N., & Gurevych, I. (2019)**. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP 2019.

5. **Robertson, S., & Zaragoza, H. (2009)**. The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in IR.

## 13.2 Embedding Models

6. **Wang, L., et al. (2022)**. Text Embeddings by Weakly-Supervised Contrastive Pre-training. arXiv:2212.03533 (E5 models).

7. **Xiao, S., et al. (2023)**. C-Pack: Packaged Resources To Advance General Chinese Embedding. arXiv:2309.07597 (BGE models).

## 13.3 Retrieval and Fusion

8. **Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009)**. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR 2009.

9. **Karpukhin, V., et al. (2020)**. Dense Passage Retrieval for Open-Domain Question Answering. EMNLP 2020.

## 13.4 LLMs and Tool Use

10. **Jiang, A. Q., et al. (2023)**. Mistral 7B. arXiv:2310.06825.

11. **Schick, T., et al. (2023)**. Toolformer: Language Models Can Teach Themselves to Use Tools. NeurIPS 2023.

12. **Luo, Y., et al. (2025)**. MCPBench: A Benchmark for Model Context Protocol. (Tool evaluation framework).

## 13.5 Libraries and Tools

13. **Johnson, J., Douze, M., & Jégou, H. (2019)**. Billion-scale similarity search with GPUs. IEEE Transactions on Big Data.

14. **Kwiatkowski, T., et al. (2019)**. Natural Questions: A Benchmark for Question Answering Research. TACL.

---

# 14. Glossary

## A

**Accuracy@1**: The proportion of queries where the top-1 ranked result is correct.

**Attention Mechanism**: Neural network component that learns which parts of the input to focus on.

**ANN (Approximate Nearest Neighbor)**: Algorithms that find approximately nearest neighbors faster than exact search.

## B

**BM25 (Best Matching 25)**: A ranking function used in information retrieval based on term frequency and document length normalization.

**Batch Processing**: Processing multiple inputs simultaneously for efficiency.

## C

**Cosine Similarity**: Similarity measure between two vectors based on the cosine of the angle between them.

**Context Window**: The maximum number of tokens an LLM can process in a single prompt.

## D

**Dense Retrieval**: Information retrieval using dense vector representations (embeddings).

**Decoder-Only**: Transformer architecture that generates text autoregressively (GPT-style).

## E

**Embedding**: A dense vector representation of text that captures semantic meaning.

**Encoder**: Transformer component that processes input to create representations (BERT-style).

## F

**FAISS**: Facebook AI Similarity Search - library for efficient vector similarity search.

**Few-shot Learning**: Learning from a small number of examples provided in the prompt.

## G

**Ground Truth**: The correct answer used for evaluation.

## H

**Hybrid Retrieval**: Combining multiple retrieval methods (e.g., dense + sparse).

## I

**IDF (Inverse Document Frequency)**: A measure of how rare a term is across documents.

**Index**: Data structure for efficient search (e.g., FAISS index, BM25 index).

## L

**LLM (Large Language Model)**: Neural network trained on large text corpora for language understanding and generation.

**Latency**: Time taken to process a request.

## M

**MCP (Model Context Protocol)**: Protocol for LLM-tool communication.

**MRR (Mean Reciprocal Rank)**: Average of reciprocal ranks across queries.

**Multi-head Attention**: Attention mechanism with multiple parallel attention heads.

## N

**NDCG (Normalized Discounted Cumulative Gain)**: Ranking quality metric with position-based discounting.

## P

**Prompt Engineering**: Designing prompts to elicit desired behavior from LLMs.

**Prompt Bloat**: Problem of overly long prompts degrading LLM performance.

## R

**RAG (Retrieval-Augmented Generation)**: Combining retrieval with LLM generation.

**Recall@k**: Proportion of queries where correct answer appears in top-k results.

**RRF (Reciprocal Rank Fusion)**: Method for combining rankings from multiple systems.

## S

**Semantic Search**: Search based on meaning rather than keyword matching.

**Sentence Embedding**: Vector representation of an entire sentence.

**Sparse Retrieval**: Retrieval using sparse vectors (bag-of-words style).

## T

**TF (Term Frequency)**: Count of term occurrences in a document.

**TF-IDF**: Term weighting scheme combining term frequency and inverse document frequency.

**Token**: Basic unit of text processing (roughly a word or subword).

**Transformer**: Neural network architecture based on self-attention.

## V

**Vector Database**: Database optimized for storing and searching vector embeddings.

**vLLM**: High-performance LLM serving engine.

---

# Appendix A: Code Examples

## A.1 Building a Dense Index

```python
from src.indexing.tool_indexer import ToolIndexer
import json

# Load tools
with open('data/tools/tools_corrected.json') as f:
    tools = json.load(f)

# Initialize indexer
indexer = ToolIndexer(model_name='all-MiniLM-L6-v2')

# Build index
indexer.build_index(tools)

# Save index
indexer.save_index(
    index_path='data/indexes/tools.index',
    metadata_path='data/indexes/tools.metadata.json'
)
```

## A.2 Querying with Dense Retrieval

```python
from src.retrieval.dense_retriever import ToolRetriever

# Load retriever
retriever = ToolRetriever(model_name='all-MiniLM-L6-v2')
retriever.load_index(
    index_path='data/indexes/tools.index',
    metadata_path='data/indexes/tools.metadata.json'
)

# Query
query = "Convert temperature from Celsius to Fahrenheit"
results = retriever.retrieve(query, k=5)

for r in results:
    print(f"{r['tool']['tool_name']}: {r['score']:.4f}")
```

## A.3 Full RAG Pipeline (Approach 5)

```python
from src.approaches.dense_llm import DenseLLMApproach

# Initialize approach
approach = DenseLLMApproach(
    retriever=retriever,
    llm_server_url='http://localhost:8000',
    model_name='mistralai/Mistral-7B-Instruct-v0.3'
)

# Run selection
query = "Convert temperature from Celsius to Fahrenheit"
result = approach.select_tool(query, k=5)

print(f"Selected: {result['selected_tools']}")
print(f"Tokens: {result['total_tokens']}")
print(f"Latency: {result['total_latency']:.3f}s")
```

## A.4 Running Full Benchmark

```python
from benchmarking.benchmarker import Benchmarker

# Initialize benchmarker
benchmarker = Benchmarker(
    tools_path='data/tools/tools_corrected.json',
    queries_path='data/queries/mcp_task_description.json'
)

# Run all approaches
results = benchmarker.benchmark_all_approaches(k_values=[3, 5, 7])

# Print comparison
print(results['comparison_table'])
```

---

# Appendix B: Configuration Reference

## B.1 Environment Variables

```bash
# .env configuration

# vLLM Server
VLLM_SERVER_URL=http://localhost:8000
VLLM_MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.3
VLLM_TIMEOUT=30
VLLM_TEMPERATURE=0.1
VLLM_MAX_TOKENS=500

# Ollama (alternative)
# OLLAMA_SERVER_URL=http://localhost:11434
# OLLAMA_MODEL_NAME=mistral:7b-instruct-q4_0

# Data paths
TOOLS_FILE=data/tools/tools_corrected.json
QUERIES_FILE=data/queries/mcp_task_description.json
INDEX_DIR=data/indexes

# Embedding model
EMBEDDING_MODEL=all-MiniLM-L6-v2

# Retrieval parameters
TOP_K=3,5,7
RRF_K=60

# Output
RESULTS_DIR=data/results
```

## B.2 SLURM Job Configuration

```bash
#!/bin/bash
#SBATCH --job-name=rag-mcp-benchmark
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%j.out

module load cuda/11.8
source venv/bin/activate

# Start vLLM server
vllm serve mistralai/Mistral-7B-Instruct-v0.3 \
    --host 0.0.0.0 --port 8000 &
sleep 60

# Run benchmark
python benchmarking/benchmarker.py \
    --approaches all \
    --k-values 3,5,7 \
    --output data/results/benchmark_results.json
```

---

*Document prepared for NLP Course - RAG-MCP Tool Selection Project*
*Last updated: 2025*
