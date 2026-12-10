import re
from datasets import load_dataset, ClassLabel

SEP_TOKEN = '<sep>' # sentence separator token
CLS_TOKEN = '<CLS>' # classification token

GLUE_DATASETS = ['sst2', 'cola', 'mrpc', 'qqp', 'mnli', 'qnli', 'rte']

DATASETS = ['imdb', 'yelp_review_full'] + GLUE_DATASETS + ['boolq', 'mmlu']

HF_ID = {}
for name in DATASETS:
    if name in GLUE_DATASETS:
        HF_ID[name] = ('glue', name)
    elif name == 'mmlu':
        HF_ID[name] = ('cais/mmlu', 'all')
    else:
        HF_ID[name] = (name,)

DATASET_INSTRUCTION = {
    
    'imdb': {
        'task': "Is the following movie review positive or not?",
        'data': "Review: {review}",
        'data_fields': {'review': 'text'},
        'response_options': "Respond either Yes or No.",
        'response_prompt': "Response:",
        # labels: 0 (neg), 1 (pos)
        'model_responses': [" No", " Yes"],
        },

    'yelp_review_full': {
        'task': "Determine if the Yelp review has 1, 2, 3, 4 or 5 stars.",
        'data': "Yelp review about a business: {review}",
        'data_fields': {'review': 'text'},
        'response_options': "Respond only with the number of stars from 1 to 5.",
        'response_prompt': "Response:" + " ",
        # labels: 0 (1 star), 1 (2 stars), 2 (3 stars), 3 (4 stars), 4 (5 stars)
        'model_responses': ["1", "2", "3", "4", "5"],
        },

    'sst2': {
        'task': "Determine the sentiment of the following sentence about a movie.",
        'data': "Sentence: {sentence}",
        'data_fields': {'sentence': 'sentence'},
        'response_options': "The sentiment can only be classified as positive or negative.",
        'response_prompt': "The sentiment of the sentence is",
        # labels: 0 (negative), 1 (positive)
        'model_responses': [" negative", " positive"],
        },

    'cola': {
        'task': "Check the grammar of the following sentence",
        'data': "Sentence: {sentence}",
        'data_fields': {'sentence': 'sentence'},
        'response_options': "and determine whether the sentence is either grammatically acceptable or unacceptable.",
        'response_prompt': "The sentence is grammatically",
        # labels: 0 (unacceptable), 1 (acceptable)
        'model_responses': [" unacceptable", " acceptable"],
        },

    'mrpc': {
        'task': "Are the following two sentences semantically equivalent or not?", # paraphrases of each other
        'data': "Sentence 1: {sentence1}\nSentence 2: {sentence2}",
        'data_fields': {'sentence1': 'sentence1', 'sentence2': 'sentence2'},
        'response_options': "Respond either Yes or No.",
        'response_prompt': "Response:",
        # labels: 0 (not_equivalent), 1 (equivalent)
        'model_responses': [" No", " Yes"],
        },

    'qqp': {
        'task': "Are the following two questions semantically equivalent or not?", # duplicates
        'data': "Question 1: {question1}\nQuestion 2: {question2}",
        'data_fields': {'question1': 'question1', 'question2': 'question2'},
        'response_options': "Respond either Yes or No.",
        'response_prompt': "Response:",
        # labels: 0 (not_duplicate), 1 (duplicate)
        'model_responses': [" No", " Yes"],
        },

    'mnli': {
        'task': "Based on the premise, determine whether the hypothesis follows to be",
        'data': "Premise: {premise}\nHypothesis: {hypothesis}",
        'data_fields': {'premise': 'premise', 'hypothesis': 'hypothesis'},
        'response_options': "true, false, or neutral.",
        'response_prompt': "Based on the premise being true, the hypothesis is",
        # labels: 0 (entailment), 1 (neutral), 2 (contradiction)
        'model_responses': [" true", " neutral", " false"],
        },

    'qnli': {
        'task': "Given the following question and sentence, does the sentence contain the answer to the question or not?",
        'data': "Question: {question}\nSentence: {sentence}",
        'data_fields': {'question': 'question', 'sentence': 'sentence'},
        'response_options': "Respond either Yes or No.",
        'response_prompt': "Response:",
        # labels: 0 (no_entailement), 1 (yes_entailment)
        'model_responses': [" No", " Yes"],
        },

    'rte': {
        'task': "Given the following premise and hypothesis, does the hypothesis logically follow from the premise or not?",
        'data': "Premise: {premise}\nHypothesis: {hypothesis}",
        'data_fields': {'premise': 'sentence1', 'hypothesis': 'sentence2'},
        'response_options': "Respond either Yes or No.",
        'response_prompt': "Response:",
        # labels: 0 (no_entailement), 1 (yes_entailment)
        'model_responses': [" No", " Yes"],
        },
    
    'boolq': {
        'task': "Answer the following question based on the information in the provided Wikipedia passage.",
        'data': "Passage: {passage}\nQuestion: {question}",
        'data_fields': {'passage': 'passage', 'question': 'question'},
        'response_options': "Your answer should be either Yes or No.",
        'response_prompt': "",
        # labels: 0 (False), 1 (True)
        'model_responses': [" No", " Yes"],
        },

    'mmlu': {
        # labels: 0 (A), 1 (B), 2 (C), 3 (D)
        'model_responses': [" A", " B", " C", " D"],
        },
    }



def get_data(name, add_instruction=False, instruct_model=None):
    """
    Load a HF classification dataset and prepare it for training.

    Dataset splits have two columns:
        text  : model input to be classified (str)
        label : class id (ClassLabel)

    Args:
        name: dataset name
        add_instruction:
              True  -> 'text' is an instruction prompt for an instruct model
              False -> 'text' is adapted structured input for a base model
        instruct_model: HF model_or_path name (str) whose chat template wraps the instruction. 
                        None -> plain instruction, no chat template.
                        Only used when add_instruction=True.

    Returns:
        ds_train, ds_val, ds_test, new_tokens
        new_tokens: special tokens added to the tokenizer (e.g. [SEP_TOKEN, CLS_TOKEN]), 
                    or None if no tokens are needed (instruction mode, or single-field base inputs).
    """

    if name not in DATASETS:
        raise ValueError(f"Dataset '{name}' not supported. Choose one of: {DATASETS}")
        
    if name not in DATASET_INSTRUCTION:
        raise ValueError(f"Instruction information for dataset '{name}' not found.")

    hf_id = HF_ID[name]

    ds = load_dataset(*hf_id)
    
    if hf_id[0] == 'glue':
        ds = ds.remove_columns('idx')    
    
    if name == 'imdb': # Internet Movie DataBase
        del ds['unsupervised']
        ds, new_tokens = prepare_inputs(ds, DATASET_INSTRUCTION[name], add_instruction, instruct_model)
        ds_train = ds['train']
        ds_val, ds_test = ds['test'].train_test_split(train_size=5000, shuffle=True, seed=42).values()
    
    elif name == 'yelp_review_full': # YelpReviewFull (Yelp-5)
        ds, new_tokens = prepare_inputs(ds, DATASET_INSTRUCTION[name], add_instruction, instruct_model)
        ds_train = ds['train'].select(range(100000))
        ds_val = ds['train'].select(range(100000,100000+5000))
        ds_test = ds['test'].select(range(10000))
          
    elif name == 'sst2': # Stanford Sentiment Treebank
        del ds['test']
        ds = ds.map(make_bad_spaces_repairer(['sentence']))
        ds, new_tokens = prepare_inputs(ds, DATASET_INSTRUCTION[name], add_instruction, instruct_model)
        ds_train, ds_val = ds['train'].train_test_split(test_size=1000, shuffle=False).values()
        ds_test = ds['validation']

    elif name == 'cola': # Corpus of Linguistic Acceptability 
        del ds['test']
        ds, new_tokens = prepare_inputs(ds, DATASET_INSTRUCTION[name], add_instruction, instruct_model)
        ds_train, ds_val = ds['train'].train_test_split(test_size=1000, shuffle=False).values()
        ds_test = ds['validation']
       
    elif name == 'mrpc': # Microsoft Research Paraphrase Corpus
        ds = ds.map(make_bad_spaces_repairer(['sentence1', 'sentence2']))
        ds, new_tokens = prepare_inputs(ds, DATASET_INSTRUCTION[name], add_instruction, instruct_model)
        ds_train = ds['train']
        ds_val = ds['validation']
        ds_test = ds['test']
    
    elif name == 'qqp': # Quora Question Pairs
        del ds['test']
        ds, new_tokens = prepare_inputs(ds, DATASET_INSTRUCTION[name], add_instruction, instruct_model)
        ds_train, ds_val = ds['train'].train_test_split(test_size=5000, shuffle=False).values()
        ds_test = ds['validation']

    elif name == 'mnli': # Multi-Genre Natural Language Inference Corpus
        del ds['test_matched'], ds['test_mismatched'], ds['validation_mismatched']
        ds['validation'] = ds.pop('validation_matched')
        ds, new_tokens = prepare_inputs(ds, DATASET_INSTRUCTION[name], add_instruction, instruct_model)
        ds_train, ds_val = ds['train'].train_test_split(test_size=10000, shuffle=False).values()
        ds_test = ds['validation']

    elif name == 'qnli': # Stanford Question-Answering Dataset
        del ds['test']
        ds = ds.map(lambda example: {'label': 1 - example['label']})
        # labels: 0 (entailment)      -> 1 (yes_entailment)
        #         1 (not_entailement) -> 0 (no_entailement)
        ds = ds.cast_column('label', ClassLabel(names=['no_entailement', 'yes_entailment']))
        ds, new_tokens = prepare_inputs(ds, DATASET_INSTRUCTION[name], add_instruction, instruct_model)
        ds_train, ds_val = ds['train'].train_test_split(test_size=5000, shuffle=False).values()
        ds_test = ds['validation']

    elif name == 'rte': # Recognizing Textual Entailment datasets
        del ds['test']
        ds = ds.map(lambda example: {'label': 1 - example['label']})
        # labels: 0 (entailment)      -> 1 (yes_entailment)
        #         1 (not_entailement) -> 0 (no_entailement)
        ds = ds.cast_column('label', ClassLabel(names=['no_entailement', 'yes_entailment']))
        ds, new_tokens = prepare_inputs(ds, DATASET_INSTRUCTION[name], add_instruction, instruct_model)
        ds_train, ds_val = ds['train'].train_test_split(test_size=300, shuffle=False).values()
        ds_test = ds['validation']

    elif name == 'boolq': # BoolQ: google/boolq
        ds = ds.map(lambda example: {'question': f"{example['question'].capitalize()}?"},
                    batched=False)
        ds = ds.rename_column('answer', 'label')
        ds = ds.class_encode_column('label') # 0: False; 1: True
        ds, new_tokens = prepare_inputs(ds, DATASET_INSTRUCTION[name], add_instruction, instruct_model)
        ds_train = ds['train']
        ds_val, ds_test = ds['validation'].train_test_split(test_size=2000, shuffle=False).values()

    elif name == 'mmlu': # MMLU: cais/mmlu
        ds = ds.rename_column('answer', 'label')
        ds, new_tokens = prepare_mmlu_inputs(ds, add_instruction, instruct_model)
        ds_train = ds['auxiliary_train']
        ds_val = ds['validation']
        ds_test = ds['test']

    else:
        raise NotImplementedError(f"No loading code for dataset '{name}'")
        
    return ds_train, ds_val, ds_test, new_tokens



def prepare_inputs(ds, ds_info, add_instruction, instruct_model):
 
    data_fields = list(ds_info['data_fields'].values())
    
    if add_instruction:
        ds = ds.map(instruction_maker(ds_info, chat_format=instruct_model))
        new_tokens = None
    else:
        # converts structured inputs into one input-sequence our *base* models can process
        
        if len(data_fields) == 1:
            if data_fields[0] != 'text' :
                ds = ds.rename_column(data_fields[0], 'text')
                data_fields[0] = 'text'
            new_tokens = None
        elif len(data_fields) == 2:
            def concat2(example): 
                s1 = example[data_fields[0]].strip()
                s2 = example[data_fields[1]].strip()
                example['text'] = f"{s1}{SEP_TOKEN}{s2}{CLS_TOKEN}" # SEP_TOKEN.join([s1, s2]) + CLS_TOKEN
                return example
            ds = ds.map(concat2)
            new_tokens = [SEP_TOKEN, CLS_TOKEN]
        else:
            raise ValueError("unsupported input transformation")

    ds = ds.remove_columns([c for c in data_fields if c != 'text'])

    return ds, new_tokens


def instruction_maker(instruction_info, chat_format=None):
    
    instruction_template = build_instruction_template(instruction_info, chat_format)
    
    data_fields = instruction_info['data_fields']
    
    def create_instruction(example):

        example_data = {k: example[feature].strip() for k, feature in data_fields.items()}       
    
        example['text'] = instruction_template.format(**example_data)

        return example

    return create_instruction

        
def build_instruction_template(instruction_info, instruct_model=None):

    task = instruction_info['task']
    data = instruction_info['data']
    response_options = instruction_info['response_options']
    response_prompt = instruction_info['response_prompt']

    instruction = f"{task} {response_options}\n{data}"

    if isinstance(instruct_model, str):
        instruction = apply_chat_template(instruction, instruct_model)
    else:  # no chat-template
        instruction = f"{instruction}\n"

    instruction_template = f"{instruction}{response_prompt}"
    
    return instruction_template


def apply_chat_template(instruction, instruct_model):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(instruct_model)
    if not tok.chat_template:
        raise ValueError(f"Model '{instruct_model}' has no chat template (is it a base model?). "
                          "Pass an instruct/chat model name (str) as instruct_model, "
                          "or a non-str value to get plain instructions.")
    messages = [{"role": "user", "content": "{instruction}"}]
    if instruct_model.startswith('ibm-granite/granite-3.'):
        messages.insert(0, {"role": "system",
                            "content": "You are an assistant acting as text classification system."})
    chat_template = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if tok.bos_token and chat_template.startswith(tok.bos_token):
        chat_template = chat_template[len(tok.bos_token):]
    if instruct_model.startswith('ibm-granite/granite'):  # remove system prompt
        pattern = r"<\|start_of_role\|>system<\|end_of_role\|>[\s\S]*?<\|end_of_text\|>\n"
        chat_template = re.sub(pattern, "", chat_template)
    print("using model chat template to format instruction as user request:", repr(chat_template))
    instruction = chat_template.format(instruction=instruction)
    return instruction
    

def prepare_mmlu_inputs(ds, add_instruction, instruct_model):
    if add_instruction:
        if isinstance(instruct_model, str):
            wrapper = apply_chat_template("{INST}", instruct_model)
            prompt = ''
        else:
            wrapper = "{INST}"
            prompt = '\n\nAnswer:'
        def mmlu_instruction(example):
            choices = ["A", "B", "C", "D"]
            subject = example['subject']
            if subject:
                subject = f" about {subject.replace('_',' ')}" # ""
            mc = "".join(
                f"\n {choice}) {ans}" for choice, ans in zip(choices, example['choices'])
            )
            instruction = (
                f"Answer the following multiple choice question{subject}.\n\n" # task
                f"Question: {example['question']}\n\nAnswer Options:{mc}\n\n"  # data
                f"Choose the correct answer between the {', '.join(choices)} options."
            )
            example['text'] = wrapper.format(INST=instruction) + prompt
            return example
        ds = ds.map(mmlu_instruction)
        new_tokens = None
    else:
        choice_tokens = ['<C0>', '<C1>', '<C2>', '<C3>']
        def multiple_choice(example):
            choices = "".join(
                f"{choice}{ans}" for choice, ans in zip(choice_tokens, example['choices'])
            )
            example['text'] = f"{example['question']}{choices}{CLS_TOKEN}"
            return example
        ds = ds.map(multiple_choice)
        new_tokens = choice_tokens + [CLS_TOKEN]
    ds = ds.remove_columns(['question', 'subject', 'choices'])
    return ds, new_tokens


def make_bad_spaces_repairer(col_names):    
    
    bad_spaces = re.compile(r" ([.,)!:;%]|'s |'t |n't |'re |'ve |'m |'ll |'d )|(\() |(s) (' )|( \$) (\d)")
    
    def repair_bad_spaces(example):
        for col_name in col_names:
            example[col_name] = bad_spaces.sub(r"\1\2\3\4\5\6", example[col_name]).strip()
        return example
    
    return repair_bad_spaces                
