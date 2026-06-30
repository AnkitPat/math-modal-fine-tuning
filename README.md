# math-modal-fine-tuning

A minimal fine-tuning workflow for a math-solving language model using low-rank adaptation (LoRA) with the `openai/gsm8k` dataset and a 4-bit quantized backbone.

## Repository Contents

- `Math_Models_Trained.ipynb` — Jupyter notebook that installs dependencies, loads the GSM8K dataset, prepares a 4-bit Mistral-7B model, fine-tunes it with LoRA, and saves the results locally or to Google Drive.

## What this project does

This notebook demonstrates how to:

1. Install and upgrade required Python packages.
2. Load a subset of the `openai/gsm8k` dataset.
3. Configure 4-bit quantization using `bitsandbytes`.
4. Load the `4bit/Mistral-7B-v0.2-hf` backbone model and tokenizer.
5. Format GSM8K examples into instruction-response prompts.
6. Define a LoRA adapter for causal language modeling.
7. Fine-tune the model using `trl`'s `SFTTrainer`.
8. Save the trained adapter and tokenizer locally.
9. Optionally save and load the model from Google Drive.
10. Run inference with the saved model.

## Requirements

The notebook relies on the following Python libraries:

- `transformers`
- `datasets`
- `peft`
- `trl`
- `bitsandbytes>=0.46.1`
- `accelerate`
- `torch`
- `torchao`
- `pyarrow`
- `pandas`

## Usage

### Install dependencies

Run the notebook cell that installs and upgrades dependencies:

```python
!pip install -q -U transformers datasets peft trl bitsandbytes>=0.46.1 accelerate
!pip install -U bitsandbytes>=0.46.1
!pip install --upgrade torchao
!pip install --upgrade --no-cache-dir pyarrow pandas datasets
```

### Load dataset

The notebook loads a small training subset of `openai/gsm8k`:

```python
dataset = load_dataset("openai/gsm8k", "main", split="train[:2000]")
```

### Prepare the model

It configures 4-bit quantization and loads the backbone:

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
)
```

### Format prompts

Dataset examples are converted to instruction/response text:

```python
text = f"### Instruction:\n{q}\n\n### Response:\n{a}</s>"
```

Then the dataset is split into train and test sets.

### Configure LoRA and training

LoRA configuration:

```python
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
```

Training configuration uses `SFTConfig` with:

- `per_device_train_batch_size=2`
- `gradient_accumulation_steps=4`
- `learning_rate=2e-4`
- `num_train_epochs=1`
- `max_length=512`
- `fp16=False`, `bf16=False`

### Train the model

The notebook constructs `SFTTrainer` and calls `trainer.train()`.

### Save the model

After training, the adapter and tokenizer are saved locally to `./openai-gsm8k`:

```python
trainer.model.save_pretrained("./openai-gsm8k")
tokenizer.save_pretrained("./openai-gsm8k")
```

### Google Drive support

The notebook also includes optional Google Drive mounting and saving instructions for Colab.

### Inference

To load the saved model and run inference:

```python
loaded_model = AutoModelForCausalLM.from_pretrained(
    model_load_path,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.float16,
)
loaded_tokenizer = AutoTokenizer.from_pretrained(model_load_path)
math_solver_from_drive = pipeline(
    "text-generation",
    model=loaded_model,
    tokenizer=loaded_tokenizer,
)
```

## Notes

- This notebook is optimized for low-cost GPU environments using 4-bit quantization.
- The current dataset subset is small for fast experimentation; increase the split to train on more data.
- The base model uses Mistral-7B and applies LoRA adapters to reduce fine-tuning cost.
- If running in Colab, restart the runtime after upgrading `pyarrow`, `pandas`, and `datasets` to avoid binary compatibility issues.
