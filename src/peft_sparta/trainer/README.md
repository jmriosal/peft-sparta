# SFT Trainer

`peft_sparta` includes a simple supervised fine-tuning trainer supporting the following SFT methods:

* SpaRTA
* LoRA
* Full Fine-Tuning

for both **sequence-classification (SEQ_CLS)** and **generation (CAUSAL_LM)** tasks.


## Install

The trainer needs extra dependencies:

```bash
pip install peft-sparta[trainer]

```

This adds them on top of the core install.


## Quickstart

### SEQ_CLS (sequence-classification) task

 ```python

from peft_sparta.trainer import SFT, SFT_Config
from datasets import load_dataset


# 1. Load a SEQ_CLS task dataset (see formats below)

ds = load_dataset('imdb')
train_ds = ds['train']
val_ds   = ds['test']


# 2. Choose and config the model to load and adapt for the SEQ_CLS task

model_config = {
    'task': 'SEQ_CLS',
    'name_or_fpath': 'google/gemma-2b',
    'num_classes': 2,
    'id2label': {0: 'negative', 1: 'positive'},
    'head_init': 'random',
    'new_tokens': None,
    'dtype': 'bfloat16',
}


# 3. Pick PEFT training method and configure it

peft_method = 'lora'

peft_config = {
    'task_type': 'SEQ_CLS',
    'inference_mode': False,
    'r': 16,
    'lora_alpha': 16
    }

# 4. Setup SFT trainer (see defaults in SFT_Config)

sft_config = SFT_Config()

sft_config['num_epochs']  = 1
sft_config['lr']          = 1e-4
sft_config['bs_train']    = 24
sft_config['output_dir']  = 'runs/exp1'  # logs / plots (required)

# optionally: sft_config.update_from_yaml('my_config.yaml')

sft_trainer = SFT(
    sft_config,
    model_config,
    train_ds,
    val_ds,
    peft_method,
    peft_config,
  )

# 5. Train

sft_trainer.train()

# 6. Save

sft_trainer.plot_stats()   # saves plots into PDFs to output_dir
sft_trainer.save_stats()   # saves TensorBoard logs in output_dir

sft_trainer.config['save_dir'] = 'runs/exp1/model'
sft_trainer.save_model()   # saves adapter/model to save_dir

```

#### SEQ_CLS head initialization

For `SEQ_CLS` tasks, `model_config` controls how the classification head of the model is initialized via `head_init`.

- `head_init: 'random'`: the classification head is randomly initialized (and rescaled so classes initially have near-equal probabilities).

- `head_init: 'from_pretrained'`: initialize the classification head from the pre-trained model's **vocabulary head**, using a corresponding token per class. Only for **instruction-tuned** models (which have a usable vocab head).
Provide `response_classes`: a list of length `num_classes` giving the word the model would produce (after the instruction) for each class, **in label-index order** (matching `id2label`). The first token of each response word is used. For example:


```python
model_config = {
    'task': 'SEQ_CLS',
    'name_or_fpath': 'google/gemma-2b-it',   # instruct model
    'num_classes': 2,
    'id2label': {0: 'negative', 1: 'positive'},
    'head_init': 'from_pretrained',
    'response_classes': ['negative', 'positive'],   # 0 -> 'negative', 1 -> 'positive'
  }
```


### CAUSAL_LM (generation) task

```python

from peft_sparta.trainer import SFT, SFT_Config
from datasets import load_dataset

# 1. Load a CAUSAL_LM task dataset (see formats below)

ds = load_dataset('trl-lib/Capybara')['train']   # has a 'messages' column (chat format)
train_ds, val_ds = ds.train_test_split(test_size=1000, shuffle=True).values()

# 2. Choose model to load and adapt to the CAUSAL_LM task

model_config = {
    'task': 'CAUSAL_LM',
    'name_or_fpath': 'google/gemma-2b-it',   # instruct model with chat template
    'new_tokens': None,
    'dtype': 'bfloat16',
}

# 3. PEFT method + config

peft_method = 'lora'
peft_config = {
    'task_type': 'CAUSAL_LM',
    'inference_mode': False,
    'r': 16,
    'lora_alpha': 16,
}

# 4. Setup SFT trainer config

sft_config = SFT_Config()
sft_config['output_dir'] = 'runs/exp1'

sft_trainer = SFT(
    sft_config,
    model_config,
    train_ds,
    val_ds,
    peft_method,
    peft_config,
)

# 5. Train

sft_trainer.train()

# 6. Save

sft_trainer.config['save_dir'] = 'runs/exp1/model'
sft_trainer.save_model(merged=True)

```

Pick the pre-trained model to be compatible with your dataset format: for example,
use an instruction-tuned model for the `messages` (chat) format;
a base model is fine for datasets with `prompt` + `completion` or plain `text` formats.

The chat template is not applied automatically for datasets with a `prompt` column. This allows the training of base models with customized templates using this dataset format. For conversational fine-tuned models, the `prompt` must already be formatted with its chat template, including the assistant turn header at the end so the model knows it is its turn to generate a response: use

```python
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

if tokenizer.bos_token and prompt.startswith(tokenizer.bos_token):
    prompt = prompt[len(tokenizer.bos_token):]
```

to build the `prompt` column. If the chat template starts with a BOS token, we strip it from the prompt string, since the tokenizer would also add one on its own during tokenization.

A `completion` can be e.g., the assistant's answer with a termination token appended, so the model learns to stop at the end of the completion; or a partial answer (first part only) without termination token so the model learns only how an assistant starts a reply.


## Supported dataset formats

The trainer auto-detects the dataset format from the dataset's columns.

### SEQ_CLS

- `text` + `label` columns.


### CAUSAL_LM

- `messages` column. Example messages must be in chat format for instruction tuning, i.e., a list of {"role", "content"} dicts, ending with an assistant turn. Loss is computed on the assistant's final response only. Use only with instruction-tuned models. The chat template is automatically applied during tokenization. These are typically referred to as single-turn conversational (chat) prompt-completion datasets.

- `prompt` + `completion` columns. Loss is computed on the completion only. No chat template is applied to the prompt and no termination (EOS or end-of-turn) token is appended to the completion automatically. To teach the model to stop at the end of the completion, a termination token must be already appended at the end of it. Prompt and completion are tokenized separately.

- `prompt` + `continuation` columns. Plain text continuation learning: the prompt is the context and the continuation is the text that follows it. Loss is computed on the continuation only (no termination token appended automatically). Prompt and continuation are tokenized jointly, so tokens may merge across the boundary, and the loss mask can shift by a token there.

- `text` column. Plain language modeling; loss is computed on all tokens.

In prompt-completion, it is assumed the model must learn how to respond to a user-provided prompt. In this case, the start of the completion corresponds with the first token the model must generate after the prompt. Thus, the tokenization of the completion should be independent of the prompt. For prompt-continuation, the prompt represents the given context (e.g., including any assistant prefix) the model must learn to continue. In this case, the tokenization of the prompt and the continuation is done jointly over prompt + continuation to reproduce the natural tokenization of the text.


## PEFT methods

We provide support for the following training methods by choosing `peft_method` to be

- `'sparse'` for SpaRTA. Use `peft_config = {'sparsity': 0.999}` to select the level of sparsity, in this case 99.9%; you can also use e.g. `peft_config['frozen_modules'] = ['embed_tokens', 'mlp', 'norm', 'self_attn.o']` to completely freeze specific model modules.
- `'lora'` for LoRA (uses HF PEFT). Make sure to add a `task_type` in `peft_config`.
- `'head_only'` to train only the classification head (SEQ_CLS tasks only).
- `'full_sft'` (default) for full parameter fine-tuning (FFT).

Except for Full Fine-Tuning (FFT), if you add new tokens, `peft_config` must also include `train_new_tokens` (True/False).


## SFT_Config

`SFT_Config` is a dict with SFT trainer defaults; you can override any key before constructing SFT.

If large batch sizes or long input sequences run out of GPU memory, enable **gradient checkpointing**:

```python
sft_config['grad_ckpt'] = True
```

Gradient checkpointing saves memory by recomputing layer activations during the backward pass instead of storing them. It trades ~20–30% extra compute time for a large reduction in activation memory. This often allows you to fit bigger batch sizes and longer input sequences on a single GPU.


## Saving

```python
sft_trainer.save_model(merged=False, save_tokenizer=True, sft_info=True, overwrite=False)
```
- `merged=True`: saves a standalone model with the adapter merged into the model (loads as a plain model, best for single-model serving and generation). For LoRA, this is an in-place merge that destroys the adapter: do not continue training after a merged save. For SpaRTA, the merge is non-destructive; you can keep training.

- `merged=False` (default): saves only the adapter. Best for merging adapters after training them, or saving disk space.

- `overwrite=False`: raises if `save_dir` already exists. If `overwrite=True`, it writes into the existing directory (files in it with the same name are replaced).

`save_dir` is an optional configuration parameter of the SFT trainer. If set before `train()`, the model is saved *automatically* at the end of training (and, with early stopping, the best checkpoint is saved during training). If not set, you can set it later and call `save_model()` yourself.

With `early_stopping: True` (requires a validation dataset), training *stops* after `es_patience` evaluations without a *validation loss* improvement (i.e., a decrease in the val loss greater than `es_min_delta`). If `save_dir` is set, the best model is saved as a checkpoint during training; otherwise training just stops and keeps the last model.
