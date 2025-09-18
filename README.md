# 2025 ODSC West Workshop: Rethinking RAG: Building Smarter AI Agents with Agent2Agent and MCP

Welcome to the landing page for the workshop `Rethinking RAG: Building Smarter AI Agents with Agent2Agent and MCP` at the `2025 Open Data Science Conference (ODSC) West.

## What to Expect

This workshop intends to provide an introduction to:

- Introduction to using [Agent2Agent (A2A) Protocol](https://github.com/a2aproject/A2A) to connect multiple agents together
- Introduction to using [Model Context Protocol (MCP)](https://github.com/modelcontextprotocol) to use with an AI Agent
- How to Build an Alternative to a RAG Agent That Provides Similar Functionality
- How To Connect This Agent With a Traditional RAG Agent (Using OpenSearch)

All of this using Small Language Models (SLM) which require less resources at inference time.

## Software Prerequisites

- A Linux or Mac-based Developer’s Laptop with enough memory to run a database (ie OpenSearch) plus Intel's neural-chat SLM (below).
  - Windows Users should use a VM or Cloud Instance
- Python Installed: version 3.12 or higher
- (Recommended) Using a miniconda or venv virtual environment
- Docker (Linux or MacOS) Installed: for running a local OpenSearch instance
- Basic familiarity with shell operations

Docker images you should pre-pull in your environment:

- `docker image pull opensearchproject/opensearch:3`

### LLM to pre-download:

This is the official one used in today's workshop:

- Intel's [neural-chat-7B-v3-3-GGUF](https://huggingface.co/TheBloke/neural-chat-7B-v3-3-GGUF)

OR

- Huggingface [bartowski/Meta-Llama-3-8B-Instruct-GGUF](https://huggingface.co/bartowski/Meta-Llama-3-8B-Instruct-GGUF/resolve/main/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf)

OR

- Alternatively, using [ollama](https://ollama.com/)
  - Llama 3B: [https://ollama.com/library/llama3:8b](https://ollama.com/library/llama3:8b)

## Participation Options

There are 2 options available to participate in this workshop:

## Option 1: The Easy Way to Participate (NOT AVAILABLE YET)

If you are just looking to learn about RAG Agents, we will offer several [Google Colab Notebooks](https://colab.research.google.com/) where you can participate in the workshop without requiring any prerequisite software or configuration. You need a laptop and a browser.

If you choose this option, click [COLAB_INSTRUCTIONS.md](TODO).

## Option 2: A Full Production-like Experience (NOT AVAILABLE YET)

If you opt for the full experience, you need a Linux/MacOS-based operating system. You should have already installed the software components in the pre-workshop instructions. 

If you haven't set anything up yet and still want to choose this option, the link below will have all the software you need to install.

If you choose this option, click [LAPTOP_INSTRUCTIONS.md](TODO).


