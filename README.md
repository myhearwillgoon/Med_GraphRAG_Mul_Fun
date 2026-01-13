# Medical-Graph-RAG
We build a Graph RAG System specifically for the medical domain.

Check our paper here: https://arxiv.org/abs/2408.04187

## Installation

### Quick Start (Python 3.13 Compatible)

```bash
# Navigate to project directory
cd "D:\Meta Chip\Medical_Graphrag\Medical-Graph-RAG"

# Install in development mode (minimal dependencies)
pip install -e .

# Or install from requirements.txt (same minimal setup)
pip install -r requirements.txt

# Test the installation
python test_qwen_simple.py
```

### Using OpenRouter Qwen for Query Responses

```bash
# OpenRouter API is pre-configured with your API key
# Run with OpenRouter Qwen integration
python test_openrouter_simple.py

# Or use the simple mode (requires additional setup)
python run.py -simple True -use_qwen
```

**OpenRouter Configuration:**
- **API Key:** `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`
- **Chat Model:** `qwen/qwen3-30b-a3b` (for query responses)
- **Embedding Model:** `qwen/qwen3-embedding-4b` (for text embeddings)
- **Base URL:** `https://openrouter.ai/api/v1`

### Alternative Installation Methods

```bash
# With development dependencies (includes pytest, black, etc.)
pip install -e ".[dev]"

# Using conda (from existing environment file)
conda env create -f medgraphrag.yml
conda activate medgraphrag
```

### Detailed Installation Guide

For comprehensive installation instructions, troubleshooting, and configuration details, see [`INSTALLATION_GUIDE.md`](INSTALLATION_GUIDE.md).

### Testing Installation

```bash
# Quick functionality test (Python 3.13 compatible)
python test_qwen_simple.py

# Full integration test (requires additional dependencies)
python test_qwen_integration.py
```

## Demo
a docker demo is here: https://hub.docker.com/repository/docker/jundewu/medrag-post/general
 
Use it by: docker run -it --rm --storage-opt size=10G -p 7860:7860 \ -e OPENAI_API_KEY= your_key -e NCBI_API_KEY= your_key medrag-post

this demo used web-based searches on PubMed instead of locally storing medical papers and textbooks to detour the license wall.

## Quick Start (Baseline: a simple Graph RAG pipeline on medical data)
1. conda env create -f medgraphrag.yml

2. export OPENAI_API_KEY = your OPENAI_API_KEY

3. python run.py -simple True (now using ./dataset_ex/report_0.txt as RAG doc, "What is the main symptom of the patient?" as the prompt, change the prompt in run.py as you like.)

### Using Qwen 3-30B for Query Responses

The system now supports using Qwen 3-30B specifically for query responses while keeping OpenAI models for knowledge graph generation and embeddings:

1. Set Qwen environment variables:
```bash
export QWEN_API_BASE="http://your-qwen-server:8333"
export QWEN_API_KEY="your-qwen-api-key"
export QWEN_MODEL="qwen3-30b"  # optional, defaults to qwen3-30b
```

2. Run with Qwen for query responses:
```bash
python run.py -simple True -use_qwen
```

This configuration will:
- Use OpenAI GPT-4o/GPT-4o-mini for graph construction and entity extraction
- Use OpenAI text-embedding-3-small for embeddings
- Use Qwen 3-30B only for generating final query responses

### Testing the Integration

Run the integration tests to validate Qwen functionality:

```bash
python test_qwen_integration.py
```

The tests will validate:
- Qwen client initialization
- Error handling and fallback responses
- GraphRAG integration with Qwen
- OpenAI fallback for graph operations

## Build from scratch (Complete Graph RAG flow in the paper)

### About the dataset
#### Paper Datasets
**Top-level Private data (user-provided)**: we used [MIMIC IV dataset](https://physionet.org/content/mimiciv/3.0/) as the private data.

**Medium-level Books and Papers**: We used MedC-K as the medium-level data. The dataset sources from [S2ORC](https://github.com/allenai/s2orc). Only those papers with PubMed IDs are deemed as medical-related and used during pretraining. The book is listed in this repo as [MedicalBook.xlsx](https://github.com/MedicineToken/Medical-Graph-RAG/blob/main/MedicalBook.xlsx), due to licenses, we cannot release raw content. For reproducing, pls buy and process the books.

**Bottom-level Dictionary data**: We used [Unified Medical Language System (UMLS)](https://www.nlm.nih.gov/research/umls/index.html) as the bottom level data. To access it, you'll need to create an account and apply for usage. It is free and approval is typically fast.

In the code, we use the 'trinity' argument to enable the hierarchy graph linking function. If set to True, you must also provide a 'gid' (graph ID) to specify which graphs the top-level should link to. UMLS is largely structured as a graph, so minimal effort is required to construct it. However, MedC-K must be constructed as graph data. There are several methods you can use, such as the approach we used to process the top-level in this repo (open-source LLMs are recommended to keep costs down), or you can opt for non-learning-based graph construction algorithms (faster, cheaper, and generally noisier)

#### Example Datasets
Recognizing that accessing and processing all the data mentioned may be challenging, we are working to provide simpler example dataset to demonstrate functionality. Currently, we are using the mimic_ex [here](https://huggingface.co/datasets/Morson/mimic_ex) here as the Top-level data, which is the processed smaller dataset derived from MIMIC. For Medium-level and Bottom-level data, we are in the process of identifying suitable alternatives to simplify the implementation, welcome for any recommendations.

### 1. Prepare the environment, Neo4j and LLM
1. conda env create -f medgraphrag.yml


2. prepare neo4j and LLM (using ChatGPT here for an example), you need to export:

export OPENAI_API_KEY = your OPENAI_API_KEY

export NEO4J_URL= your NEO4J_URL

export NEO4J_USERNAME= your NEO4J_USERNAME

export NEO4J_PASSWORD= your NEO4J_PASSWORD

### 2. Construct the graph (use "mimic_ex" dataset as an example)
1. Download mimic_ex [here](https://huggingface.co/datasets/Morson/mimic_ex), put that under your data path, like ./dataset/mimic_ex

2. python run.py -dataset mimic_ex -data_path ./dataset/mimic_ex(where you put the dataset) -grained_chunk -ingraphmerge -construct_graph

### 3. Model Inference
1. put your prompt to ./prompt.txt

2. python run.py -dataset mimic_ex -data_path ./dataset/mimic_ex(where you put the dataset) -inference

## Acknowledgement
We are building on [CAMEL](https://github.com/camel-ai/camel), an awesome framework for construcing multi-agent pipeline.

## Cite
~~~
@article{wu2024medical,
  title={Medical Graph RAG: Towards Safe Medical Large Language Model via Graph Retrieval-Augmented Generation},
  author={Wu, Junde and Zhu, Jiayuan and Qi, Yunli},
  journal={arXiv preprint arXiv:2408.04187},
  year={2024}
}
~~~
