# MiniGPT

A small GPT-style language model built from scratch using Python and PyTorch, trained on the text of *Project Hail Mary*.

MiniGPT implements the core components of a decoder-only Transformer, including token and positional embeddings, causal self-attention, feed-forward networks, residual connections, and next-token prediction.

The goal of this project is to understand how GPT-like language models work by building one from the ground up, rather than relying on pretrained models or high-level language-modeling libraries.

## Features

- Character-level text tokenizer
- Custom PyTorch dataset and dataloader
- Token and positional embeddings
- Multi-head causal self-attention
- Feed-forward neural networks with GELU activation
- Transformer blocks with residual connections and layer normalization
- Autoregressive text generation
- Model checkpoint saving and loading
- GPU training support through CUDA

## Architecture

MiniGPT follows a decoder-only Transformer architecture.

```text
Input Text
    |
    v
Character Tokenizer
    |
    v
Token + Positional Embeddings
    |
    v
Transformer Blocks (x4)
    |
    +-- Layer Normalization
    +-- Multi-Head Causal Self-Attention
    +-- Residual Connection
    +-- Layer Normalization
    +-- Feed-Forward Network
    +-- Residual Connection
    |
    v
Final Layer Normalization
    |
    v
Linear Language Model Head
    |
    v
Next Character Prediction
```

The model predicts the next character at each position and generates text autoregressively, using previously generated characters as context.

## Model Configuration

| Parameter | Value |
|---|---:|
| Architecture | Decoder-only Transformer |
| Tokenization | Character-level |
| Vocabulary size | 186 |
| Embedding dimension | 128 |
| Context length | 128 |
| Attention heads | 4 |
| Transformer layers | 4 |
| Batch size | 8 |
| Learning rate | 0.0003 |
| Optimizer | AdamW |
| Loss function | Cross Entropy |
| Training epochs | 5 |

## Training

The model was trained on the text extracted from *Project Hail Mary*.

Training configuration:
- 90% training data
- 10% validation data
- AdamW optimizer
- Cross-entropy loss
- Gradient clipping
- CUDA-based training

### Training Results

Final reported training metrics:

| Metric | Loss |
|---|---:|
| Training Loss | 1.0075 |
| Validation Loss | 1.5844 |

Training was performed using Google Colab with GPU acceleration.

## Text Generation

After training, MiniGPT can generate text from a starting prompt.

Example:

```text
You: I see the airlock

MiniGPT:
wall with it.
I reply nearly back to tether star in the chair...
```

The generated text demonstrates that the model has learned some character patterns, punctuation, dialogue structure, and writing patterns from its training data.

Generation currently uses temperature-based sampling.

**Note:** MiniGPT is an experimental language model. It does not understand questions or behave like a conversational assistant. It learns statistical patterns in text and predicts likely continuations.

## Project Structure

```text
MiniGPT/
│
├── data/
│   ├── raw/
│   │   └── book.pdf
│   └── processed/
│       └── book.txt
│
├── tokenizer/
│   ├── __init__.py
│   └── tokenizer.py
│
├── training/
│   ├── __init__.py
│   ├── dataset.py
│   ├── dataloader.py
│   └── train.py
│
├── model/
│   ├── __init__.py
│   ├── embeddings.py
│   ├── attention.py
│   ├── feedforward.py
│   ├── transformer_block.py
│   └── gpt.py
│
├── checkpoints/
│   └── minigpt_book.pth
│
├── extract_book.py
├── prepare_book.py
└── generate.py
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/harshDhiman3344/MiniGPT.git
cd MiniGPT
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install torch pymupdf
```

### 4. Prepare the training data

Place your source PDF inside `data/raw/`, then extract its text:

```bash
python extract_book.py
```

This generates `data/processed/book.txt`.

### 5. Train the model

```bash
python -m training.train
```

The trained model checkpoint is saved to:

```text
checkpoints/minigpt_book.pth
```

### 6. Generate text

```bash
python generate.py
```

Enter a prompt and MiniGPT will generate a continuation.

**Note:** The generation script requires a trained checkpoint. The checkpoint is not necessarily included in the repository.

## Current Limitations

- Character-level tokenization makes training and generation less efficient.
- Small model size limits the complexity of patterns it can learn.
- Training on a single book provides a narrow training distribution.
- Generated text can contain misspellings, broken sentences, and incoherent passages.
- The model is a text continuation model, not an instruction-following chatbot.

## Future Improvements

- Implement temperature and top-k sampling controls.
- Experiment with longer training and hyperparameter tuning.
- Explore subword tokenization (BPE).
- Add learning-rate scheduling.
- Implement weight tying and dropout.
- Experiment with larger context windows and model dimensions.
- Evaluate generation quality across different prompts.
- Build a simple interactive interface for text generation.

## Learning Goals

This project is an exploration of the fundamentals behind modern language models:

- How tokenization converts text into numerical representations.
- How embeddings represent tokens and positions.
- How self-attention allows tokens to interact with earlier context.
- How causal masking prevents access to future tokens.
- How Transformer blocks process information.
- How backpropagation and gradient descent train a language model.
- How autoregressive generation works.

---

**Built from scratch with Python and PyTorch.**

*An ongoing experiment in understanding the mechanics behind GPT-style language models.*