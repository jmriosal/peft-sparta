import os
from time import time
from classification_datasets import get_data, DATASET_INSTRUCTION
from peft_sparta.trainer.sft import SFT_Config, SFT

from transformers import AutoTokenizer
def has_chat_template(model_name):
    return bool(AutoTokenizer.from_pretrained(model_name).chat_template)


def train_classifier(dataset_name, model_name, peft_method, sparsity=None, sft_config_fpath=None, instruct=None):
    """
    Fine-tune a pre-trained model as a text classifier on a classification task given by the dataset
    
    Steps:
        1. load and prepare the dataset 
        2. evaluate the pre-trained model on the test split before training begins
        3. fine-tune on the train split (val split is for early stopping, if enabled), and
           save the fine-tuned model (adapter only for LoRA and SpaRTA) 
        4. evaluate the fine-tuned model on the test split (if training does not stop early)
        5. plot and save training stats  
    
    Args:                             
        dataset_name: dataset name (in classification_datasets.DATASETS)
        model_name: HF model name or local path as pre-trained model
        peft_method: 'lora', 'sparse', 'head_only' or 'full_sft'
        sparsity: fraction of frozen parameters for 'sparse'; ignored by other methods.
        sft_config_fpath: YAML file with training settings that override SFT_Config defaults.
        instruct:
            True  -> instruction prompts added (use with instruct models)
                     classification head initialised from the embeddings of the response tokens
            False -> raw inputs, no instruction prompt (use with base models)
                     randomly initialised classification head
            None  -> auto-detect

    """
 
    auto_detect = instruct is None
    if auto_detect: # model type
        instruct = has_chat_template(model_name)

    if instruct:
        add_instruction, instruct_model = True, model_name
        head_init = 'from_pretrained'
        response_classes = DATASET_INSTRUCTION[dataset_name]['model_responses'] 
    else: # base
        add_instruction, instruct_model = False, None
        head_init = 'random'
        response_classes = None

    print(f'>> Loading classification dataset: {dataset_name}')
    ds_train, ds_val, ds_test, new_tokens = get_data(dataset_name, add_instruction, instruct_model)
    num_classes = ds_train.features['label'].num_classes
    id2label = {i: ds_train.features['label'].int2str(i) for i in range(num_classes)}
    print(f"class labels: {ds_train.features['label'].names}")


    print(f">> Pre-trained model: '{model_name}' "
          f"({'instruct' if instruct else 'base'}{', auto-detected' if auto_detect else ''})")
    model_config = {'name_or_fpath': model_name,
                    'task': 'SEQ_CLS',
                    'new_tokens': new_tokens,
                    'num_classes': num_classes,
                    'id2label': id2label,
                    'head_init': head_init,
                    'response_classes': response_classes}
    model_config['dtype'] = 'bfloat16' # torch.bfloat16

    peft_method = peft_method.lower()
    peft_config = build_peft_config(peft_method, model_name, sparsity, new_tokens)

    sft_config = SFT_Config()

    if dataset_name in ['imdb', 'yelp_review_full', 'mmlu']:
        sft_config['train_input_maxlen'] = 512
        sft_config['grad_ckpt'] = True

    run_name = f"{dataset_name}_{model_name.split('/')[-1]}_{peft_method}"
    sft_config['output_dir'] = os.path.realpath(os.path.expanduser(f"~/.peft_sparta/{run_name}"))
    sft_config['save_dir']   = os.path.join(sft_config['output_dir'], 'model')

    if sft_config_fpath:
        sft_config.update_from_yaml(sft_config_fpath)
        
    os.makedirs(sft_config['output_dir'], exist_ok=False)

    print('>> SFT config:\n', sft_config)

    sft = SFT(sft_config, model_config, ds_train, ds_val, peft_method, peft_config)  

    test_dataloader = sft.data_processor.build_dataloader(ds_test, sft.config['bs_eval'])
    
    print('>> Evaluate pre-trained model')
    sft.evaluate(test_dataloader, verbose=True)

    print(f">> SFT training: fine-tunes model using {peft_method=}")
    tic = time()
    sft.train()
    print(f"Training time (incl saving model checkpoints): {format_duration(time() - tic)}")

    if not sft.config['early_stopping'] or sft.stats['val_loss'][-1] <= sft.best_saved:
        print('>> Evaluate fine-tuned model')
        sft.evaluate(test_dataloader, verbose=True)
    else:
        print(f">> Test evaluation of fine-tuned model skipped: the model saved by early stopping "
              f"(best saved val loss {sft.best_saved:.3f}) is not the final in-memory model (val loss "
              f"{sft.stats['val_loss'][-1]:.3f}). Load it from '{sft.config['save_dir']}' to evaluate it.")

    if sft.val_dataloader:
        # best validation result over training
        i = sft.stats['val_loss'].index(min(sft.stats['val_loss']))
        print(f">> Best validation (training step {sft.stats['val_step'][i]}) loss: "
              f"{sft.stats['val_loss'][i]:.3f}; accuracy: {sft.stats['val_acc'][i]*100:.1f}%")

        if sft.config['save_dir']:
            # validation loss of the model actually saved
            saved_val_loss = sft.stats['val_loss'][-1]               # final model
            if sft.config['early_stopping']:
                saved_val_loss = min(saved_val_loss, sft.best_saved) # earlier checkpoint if better
            print(f">> Saved model val loss: {saved_val_loss:.3f}")

    sft.plot_stats()
    sft.save_stats('tensorboard_logs')
    
    # To save the full model with the adapter already merged into it (for LoRA and SpaRTA), use 
    #   sft.config['save_dir'] = '/path/to/new/save_dir'
    #   sft.save_model(merged=True)


def build_peft_config(peft_method, model_name, sparsity, new_tokens):
    
    if peft_method == 'lora':

        peft_config = {'task_type': 'SEQ_CLS', 
                       'inference_mode': False,
                       'r': 16, # 8
                       'lora_alpha': 16}
        
        if 'granite' in model_name:
            peft_config['target_modules'] = ['q_proj', 'o_proj']
        
        if new_tokens:
            peft_config['train_new_tokens'] = False    
    
    elif peft_method == 'sparse':

        peft_config = {'sparsity': sparsity}
        
        # listed modules stay frozen; commented out modules are made sparse-trainable
        peft_config['frozen_modules'] = ['embed_tokens',
                                         'self_attn.q',
                                         'self_attn.k',
                                         #'self_attn.v',
                                         #'self_attn.o',
                                         'mlp',
                                         'norm'
                                        ]
        if new_tokens:
            peft_config['train_new_tokens'] = True # False
            
    elif peft_method == 'head_only':

        peft_config = {}
        
        if new_tokens:
            peft_config['train_new_tokens'] = False # True

    elif peft_method == 'full_sft':

        peft_config = None  # not a PEFT method, train all weights (incl new tokens)

    else:
        raise ValueError(f"{peft_method = } unknown. Use 'lora' (LoRA), 'sparse' (SpaRTA),"
                         " 'head_only' (Head Only) or 'full_sft' (Full SFT)")

    return peft_config


def format_duration(secs):
    h, rem = divmod(round(secs), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:2d}m {s:2d}s"


if __name__ == "__main__":

    import sys

    dataset_name, model_name, peft_method = sys.argv[1], sys.argv[2], sys.argv[3]

    if peft_method.lower() in ['sparse', 'sparta']:
        peft_method = 'sparse'
        sparsity = float(sys.argv[4])
        idx = 4
    else:
        sparsity = None
        idx = 3

    if len(sys.argv) > idx + 1:
        sft_config_fpath = sys.argv[idx + 1]
    else:
        default_fpath = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'sft_config.yaml')
        sft_config_fpath = default_fpath if os.path.isfile(default_fpath) else None

    print(f"{dataset_name = } | {model_name = } | {peft_method = } " + (f"{sparsity}" if sparsity else ""))

    print(f"SFT configuration: {repr(sft_config_fpath) if sft_config_fpath else 'SFT_Config defaults'}")

    train_classifier(dataset_name, model_name, peft_method, sparsity, sft_config_fpath)



# >> conda activate peft
# >> python -u train_classifier.py <dataset-name> <model-name> <peft-method> [sparsity (only sparse)] [path/to/sft_config.yaml]


