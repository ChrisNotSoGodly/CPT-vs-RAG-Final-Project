# CPT vs. RAG Final Project

This project compares the Qwen base model, Continued Pre-Training (CPT) fine-tuned models, and Retrieval-Augmented Generation (RAG) using Amazon Beauty review tasks and general-purpose evaluation tasks.

## Project Overview

The project uses:

- **Base Model:** `Qwen/Qwen2.5-0.5B-Instruct`
- **Fine-Tuning Method:** Continued Pre-Training (CPT)
- **Fine-Tuned Models:** FT-A and FT-B
- **Dataset:** Amazon Beauty product reviews
- **RAG Retrieval Method:** Embedding-based retrieval
- **Environment:** Google Colab with GPU acceleration

The project evaluates whether CPT improves performance on Amazon Beauty tasks while preserving general-purpose capabilities. It also compares fine-tuning with RAG, which provides retrieved review evidence to the unchanged base model at inference time.

---

## Setup

The notebooks are designed to run in **Google Colab**.

1. Open the desired notebook in Google Colab.
2. Enable a GPU runtime.
3. Mount Google Drive when prompted.
4. Make sure the project files and datasets are stored in the expected project directory.
5. Run the setup cells at the beginning of the notebook to install/import dependencies and initialize file paths.

---

## Fine-Tuning

The fine-tuning notebook contains the workflow for:

1. Loading the Amazon Beauty dataset.
2. Loading the prepared CPT training and validation data.
3. Loading the original Qwen base model.
4. Training FT-A or FT-B.
5. Saving model checkpoints.
6. Evaluating the Base and fine-tuned models.

For a full experiment, use:

```python
QUICK_TEST = False
DATA_SOURCE = "prepared_files"
PROJECT_METHOD = "cpt"
```

For FT-A:

```python
RUN_ID = "A"
```

For FT-B:

```python
RUN_ID = "B"
```

Both FT-A and FT-B should start independently from the original Qwen base model. FT-B should **not** be trained from FT-A.

The final experiments use one epoch and select up to 1,000 training records.

---

## Loading the Base Model

The original Qwen model can be loaded with Hugging Face Transformers:

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
).to(DEVICE)

model.eval()
```

---

## Loading a Fine-Tuned Model

A fine-tuned model can be loaded directly from a saved Hugging Face checkpoint:

```python
import torch
from transformers import AutoModelForCausalLM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FT_PATH = "/path/to/checkpoint"

ft_model = AutoModelForCausalLM.from_pretrained(
    FT_PATH,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
).to(DEVICE)

ft_model.eval()
```

If a final `best_model` directory is unavailable, an existing `checkpoint-*` directory can be used instead.

When using an intermediate checkpoint, identify the specific checkpoint rather than describing it as the final trained model.

---

## RAG Setup

RAG is implemented in a separate notebook and does **not** fine-tune or modify the Qwen model weights.

To run the RAG notebook:

1. Run the initial setup and mount Google Drive.
2. Load the Amazon Beauty review data.
3. Run the retrieval setup.
4. Build the embedding index.
5. Load the original Qwen base model.
6. Run the RAG generation functions.
7. Submit a customer question to the RAG pipeline.

The final RAG configuration uses:

```python
RETRIEVAL_METHOD = "embedding"
TOP_K = 3
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
```

The RAG workflow is:

```text
Customer Question
        ↓
Embedding Retrieval
        ↓
Top 3 Relevant Reviews
        ↓
Retrieved Reviews Added to Prompt
        ↓
Original Qwen Base Model
        ↓
Generated Answer
```

Unlike CPT, RAG does not update the model's weights. Instead, relevant Amazon Beauty reviews are retrieved and provided to the base model as additional context.

---

## Running the Evaluation

The project evaluates the Base model, fine-tuned models, and RAG across Amazon Beauty and general-purpose tasks.

### Amazon Beauty Tasks

- Sentiment classification
- Evidence-based questions
- Rating comparison
- Abstention / insufficient evidence

### General-Purpose Tasks

- General knowledge
- Mathematics
- Python programming
- Reading comprehension

Additional small tests examine:

- Logic
- Instruction following
- Information extraction

The Base and fine-tuned models should be tested using the same evaluation questions and generation settings whenever possible.

---

## Live Demonstration

Retraining the models is **not required** for the live demonstration.

Before presenting, preload:

- The original Qwen Base model
- An available FT-A checkpoint
- The RAG retrieval system and Base model

The same realistic customer question can then be given to:

1. Base
2. FT-A
3. RAG

For RAG, the retrieved reviews can also be displayed to show the evidence supplied to the model.

A useful demonstration should include:

- A normal Amazon Beauty customer question
- A difficult question where the available reviews may contain insufficient evidence

This demonstrates whether the systems can answer using relevant information and whether they recognize when the available evidence is insufficient.

---

## Important Notes

- FT-A and FT-B should each start from the original Qwen base model.
- FT-B should not continue training from FT-A.
- Training, validation, and held-out evaluation data should remain separate.
- Increasing the validation-set size does not provide the model with additional training examples.
- Existing checkpoints can be loaded without rerunning the training process.
- If an intermediate checkpoint is used, clearly identify it as an intermediate checkpoint.
- CPT modifies the model through additional training.
- RAG keeps the original model unchanged and provides retrieved evidence at inference time.
- Fine-tuning and RAG should therefore be treated as two different approaches to adapting the model for the Amazon Beauty domain.
