# Text classification example

`train_classifier.py` fine-tunes a pre-trained language model as a text classifier with an SFT trainer provided by this library, using SpaRTA, LoRA, Head-Only or Full-Fine-Tuning.


## Install

```bash
pip install "peft-sparta[trainer]"
```
or, from the root of a clone of this repo: `pip install -e ".[trainer]"`


## Usage

```bash
python train_classifier.py <dataset-name> <model-name> <peft-method> [sparsity (only sparse)] [path/to/sft_config.yaml]
```

- `<dataset-name>`: one of `imdb`, `yelp_review_full`, `sst2`, `cola`, `mrpc`,
  `qqp`, `mnli`, `qnli`, `rte`, `boolq`, `mmlu` from the Hugging Face Hub.

- `<model-name>`: a Hugging Face model name or local path

- `<peft-method>`: `sparse` (SpaRTA), `lora` (LoRA), `head_only` or `full_sft`

- `[sparsity]`: required for `sparse` only. It's the fraction of parameters kept frozen, e.g. `0.995` trains 0.5% of the model parameters

- `[path/to/sft_config.yaml]`: optional training settings that override the `SFT_Config` defaults. If omitted, the script uses `sft_config.yaml` in this directory if it exists, otherwise the `SFT_Config` defaults.

Examples:

```bash
python train_classifier.py imdb google/gemma-2b sparse 0.995
python train_classifier.py sst2 google/gemma-2b-it lora my_sft_config.yaml
```

### Base vs instruct models

The model type is detected automatically from its tokenizer:

- **Instruct models** (with a chat template): each input is wrapped in a task instruction formatted with the model's chat template, and the classification head is initialized from the vocabulary embeddings of the answer words (e.g. " No" / " Yes").

- **Base models**: raw inputs are used (structured inputs are converted into a sequence of tokens e.g., multi-sentence inputs such as sentence pairs are joined with `<sep>` and the sequence ended with `<CLS>`, which are added as new tokens), and the classification head is initialized randomly.

### Long-input datasets

For `imdb`, `yelp_review_full` and `mmlu`, the script sets `train_input_maxlen: 512` and `grad_ckpt: True` by default. A YAML file can override both. Training examples longer than `train_input_maxlen` tokens are dropped, not truncated. Validation and test inputs are neither filtered nor truncated. Consider this when setting the batch size (`bs_eval`) for evaluation because batches may contain longer inputs.


## Output location

By default, each run writes logs and plots to `~/.peft_sparta/<run_name>/` (`output_dir`), and the model is saved to `~/.peft_sparta/<run_name>/model/` (`save_dir`), where `<run_name>` is `<dataset>_<model>_<peft-method>`, e.g. `imdb_gemma-2b_sparse`.

The run fails right away if `output_dir` already exists, so an earlier run is never overwritten. Move or delete the output folder before re-running the same configuration. Note that the sparsity is not part of the run name. To choose other locations, set both in your YAML file:
```yaml
output_dir: /path/to/my_run
save_dir: /path/to/my_run/model
```

Keep `save_dir` as a subfolder of `output_dir` (or a different folder); if both are the same, saving fails because the folder already exists.

### What is saved in `save_dir`

For `sparse` and `lora`, only the adapter is saved, together with the tokenizer and `sft_info.txt` (the training config).
For `head_only` and `full_sft`, the whole model is saved.


## Evaluations

The script evaluates the pre-trained model on the test split, trains the model on the train split, and then evaluates the fine-tuned model on the test split.

With `early_stopping: True`, the best model (by validation loss) is saved in `save_dir` during training. If that checkpoint is better than the final in-memory model, the final test evaluation is skipped; in that case you can load the model from `save_dir` to evaluate it.
