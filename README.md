# Medi-Agent

Medi-Agent is an agentic AI system designed to ingest, understand, and reason over pharmaceutical data sourced from DailyMed. 

## Overview

The project was developed in a Linux environment using Python 3.13 and is deployed through Gradio Web app. Medi-Agent uses a locally hosted LLM served via Ollama.

## Installation

### Prerequisites

- Python 3.13 venv or Conda
- Ollama

### Setup

1. Install Ollama and ensure it is running.

2. Download the required model:

   ```bash
   ollama pull granite4.1:8b
   ```

3. Create and activate a Python virtual environment or Conda.

4. Navigate to the project directory and install the package:

   ```bash
   pip install -e .
   ```

## Usage

Launch Medi-Agent with:

```bash
medagent start
```

Once the application starts, open the URL displayed in the terminal.