# RAG System on Local System to consume PDF and chat



## Table of Contents

- [PROJECT NAME](#project-name)
  - [Table of Contents](#table-of-contents)
  - [Description](#description)
  - [Getting Started](#getting-started)
    - [Prerequisites](#prerequisites)
    - [Installation](#installation)
  - [Usage](#usage)
  - [Terminating Code](#terminatingcode)
  - [Directory Structure](#directory-structure)

## Description

RAG System on Local System to consume PDF and chat with the PDF content including chat history

## Getting Started

### Tested on

Ubuntu 20.04

Python 3.11

CPU Mode only

### Installation

Steps to install all the dependencies.
```bash
python3.11 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```


### Usage

```bash
python3 main.py
```

### Terminating Code

Ctrl+C on the terminal


### Directory Structure
```text
.
├── asset
│   └── sample.pdf                                                  # Testing PDF
├── config.py                                                       # Configuration for model and code
├── LICENSE
├── main.py                                                         # Is driver code
├── RAGSystem.py                                                    # File contains the logic for parsing PDF, LLM and everything
├── README.md
└── requirements.txt

1 directories, 7 files
```
