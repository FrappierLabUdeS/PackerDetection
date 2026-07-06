import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer, models, trainers


DATASET_CONFIGURATIONS = {
    "FUN": {
        "folder_path": "./traces_FUN",
        "save_dir": "dataset_artifacts_FUN",
        "file_find": "*.json",
        "json_key": "functionname"
    },
    "INS": {
        "folder_path": "./traces_INS",
        "save_dir": "dataset_artifacts_INS",
        "file_find": "*.asm",
        "json_key": None
    }
}

PACKERS = ['alienyze', 'amber', 'bero', 'mew', 'fsg', 'upx', "eronana", 'petite', 'molebox', 'telock', 
'yoda-protector', 'yoda-crypter', 'mpress', 'enigmavb', 'aspack', 'rlpack', 'nspack',  
'pecompact', 'packman', 'exe32pack', 'neolite', 'winupack', 'themida', "expressor"]

def create_function_dataset(folder_path, save_dir="dataset_artifacts", max_length=None, val_size=0.15, seed=42, file_find='*.json', json_key='functionname'):
    """
    Build a tokenized train/validation dataset from a folder of sequence files.
 
    Scans `folder_path` for files matching `file_find`, derives a packer label
    from each filename's prefix (falling back to "none" if the prefix is not in
    PACKERS), and extracts token sequences from each file. A WordLevel tokenizer
    is trained on the **full** untruncated sequences and cached to `save_dir`
    alongside a metadata file; subsequent calls load these artifacts instead of
    retraining. Truncation to `max_length` is applied only at encoding time so
    the vocabulary is never affected by the length limit. The encoded sequences
    are then split into train and validation sets.
 
    Args:
        folder_path (str | Path): Directory containing the raw sequence files.
        save_dir    (str | Path): Directory where the tokenizer and metadata are
                                  saved (and loaded from on subsequent runs).
                                  Created automatically if it does not exist.
        max_length  (int | None): Maximum token sequence length applied during
                                  encoding. Has no effect on tokenizer training.
                                  Pass None to disable truncation.
        val_size    (float):      Fraction of samples reserved for validation
                                  (e.g. 0.15 for 15%). Default is 0.15.
        seed        (int):        Random seed passed to train_test_split for
                                  reproducibility. Default is 42.
        file_find   (str):        Glob pattern used to discover files inside
                                  `folder_path`. Default is '*.json'.
        json_key    (str | None): Key whose value is extracted as the token from
                                  each JSON line. Pass None to use the
                                  entire line instead.
 
    Returns:
        tuple:
            - dict with keys:
                - "train":      {"sequences": list[list[int]], "labels": list[int], "files": list[str]}
                - "validating": {"sequences": list[list[int]], "labels": list[int], "files": list[str]}
                - "metadata":   {"label_map": dict[int, str], "vocab_size": int,
                                 "label_occurences": dict[str, int]}
            - tokenizer (Tokenizer): The trained (or loaded) HuggingFace tokenizer
                                     instance, with truncation enabled if `max_length`
                                     was provided.
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    tokenizer_file = save_path / "tokenizer.json"
    metadata_file = save_path / "metadata.json"
    
    label_map = {}
    label_occurences = {}
    vocab_size = 0
    tokenizer = None
    
    if tokenizer_file.exists() and metadata_file.exists():
        print(f"Loading existing tokenizer and metadata from '{save_dir}'...")
        tokenizer = Tokenizer.from_file(str(tokenizer_file))
        
        with open(metadata_file, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        
        label_map = metadata["label_map_forward"]
        label_occurences = metadata["label_occurences"]
        vocab_size = metadata["vocab_size"]
    else:
        print("Artifacts not found or incomplete. Generating new tokenizer and metadata...")

    all_sequences = []
    all_labels = []
    all_filenames = []
    
    path = Path(folder_path)
    label_counter = len(label_map)

    for file_path in sorted(path.glob(file_find)):
        file_name = file_path.stem
        prefix = file_name.split('_')[0]
        label_text = prefix if prefix in PACKERS else "none"
        
        if not tokenizer_file.exists() or not metadata_file.exists():
            if label_text not in label_map:
                label_map[label_text] = label_counter
                label_counter += 1
                
            if label_text not in label_occurences:
                label_occurences[label_text] = 1
            else:
                label_occurences[label_text] += 1

        current_sequence = []
        with open(file_path, 'r', encoding='latin-1') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                if json_key:
                    data = json.loads(line)
                    normalized_data = {k.lower(): v for k, v in data.items()}
                    func_name = normalized_data.get(json_key, '').strip()
                    if func_name:
                        current_sequence.append(func_name)
                else:
                    if 'start' in line or 'done' in line:
                        current_sequence.append(line)
                    else:
                        parts = line.split(':')
                        if len(parts) > 1:
                            current_sequence.append(parts[1].strip().split(' ')[0])

        if len(current_sequence) > 2:
            all_sequences.append(current_sequence)
            all_labels.append(label_map.get(label_text, 0))
            all_filenames.append(file_name)

    if tokenizer is None:
        tokenizer = Tokenizer(models.WordLevel(unk_token="[UNK]"))
        trainer = trainers.WordLevelTrainer(
            special_tokens=["[PAD]", "[UNK]"],
            show_progress=True,
            vocab_size=5000,
            min_frequency=2
        )
        tokenizer.train_from_iterator(all_sequences, trainer=trainer)
        vocab_size = tokenizer.get_vocab_size()
        
        tokenizer.save(str(tokenizer_file))
        
        metadata_to_save = {
            "label_map_forward": label_map,
            "label_map_inverse": {v: k for k, v in label_map.items()},
            "vocab_size": vocab_size,
            "label_occurences": label_occurences
        }
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata_to_save, f, indent=4)
        print(f"Artifacts successfully saved to '{save_dir}'.")

    if max_length:
        tokenizer.enable_truncation(max_length=max_length)

    tokenized_ids = [
        tokenizer.encode(seq, is_pretokenized=True).ids 
        for seq in all_sequences
    ]

    if val_size > 0 and len(tokenized_ids) > 0:
        train_seqs, val_seqs, train_lbls, val_lbls, train_filenames, val_filenames = train_test_split(
            tokenized_ids, all_labels, all_filenames,
            test_size=val_size,
            random_state=seed
        )
    else:
        train_seqs, val_seqs = tokenized_ids, []
        train_lbls, val_lbls = all_labels, []
        train_filenames, val_filenames = all_filenames, []


    return {
        "train": {"sequences": train_seqs, "labels": train_lbls, "files": train_filenames},
        "validating": {"sequences": val_seqs, "labels": val_lbls, "files": val_filenames},
        "metadata": {
            "label_map": {v: k for k, v in label_map.items()},
            "vocab_size": vocab_size,
            "label_occurences": label_occurences
        }
    }

def load_test_set(folder_path, save_dir="dataset_artifacts", max_length=None, file_find='*.json', json_key='functionname'):
    """
    Load and tokenize files from the './test' subfolder of `folder_path`.
 
    Reads sequence files from `<folder_path>/test/`, derives packer labels the
    same way as `create_function_dataset`, and encodes them with the tokenizer
    and label map previously saved in `save_dir`. The tokenizer and metadata
    must already exist (i.e. `create_function_dataset` must have been run at
    least once) — this function never retrains the tokenizer.
 
    Truncation to `max_length` is applied at encoding time only and does not
    affect the loaded tokenizer's vocabulary.
 
    Args:
        folder_path (str | Path): Parent directory that contains the 'test'
                                  subfolder.
        save_dir    (str | Path): Directory where the tokenizer and metadata
                                  were saved by `create_function_dataset`.
        max_length  (int | None): Maximum token sequence length applied during
                                  encoding. Pass None to disable truncation.
        file_find   (str):        Glob pattern used to discover files inside
                                  the test subfolder. Default is '*.json'.
        json_key    (str | None): Key whose value is extracted as the token from
                                  each JSON line. Pass None to use the
                                  entire line instead.
 
    Returns:
        dict with keys:
            - "sequences": list[list[int]]  — encoded token ID sequences.
            - "labels":    list[int]         — integer label for each sequence.
            - "files":     list[str]         — stem of each source file.
 
    Raises:
        FileNotFoundError: If the test subfolder does not exist, or if the
                           tokenizer / metadata artifacts are missing from
                           `save_dir`.
    """
    test_dir = Path(folder_path) / "test"
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test subfolder not found: {test_dir}")
 
    save_path = Path(save_dir)
    tokenizer_file = save_path / "tokenizer.json"
    metadata_file  = save_path / "metadata.json"
 
    if not tokenizer_file.exists() or not metadata_file.exists():
        raise FileNotFoundError(
            f"Tokenizer artifacts not found in '{save_dir}'. "
            "Run create_function_dataset first."
        )
 
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    with open(metadata_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    label_map = metadata["label_map_forward"]
 
    if max_length:
        tokenizer.enable_truncation(max_length=max_length)
 
    sequences, labels, filenames = [], [], []
 
    for file_path in sorted(test_dir.glob(file_find)):
        file_name  = file_path.stem
        prefix     = file_name.split('_')[0]
        label_text = prefix if prefix in PACKERS else "none"
 
        current_sequence = []
        with open(file_path, 'r', encoding='latin-1') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
 
                if json_key:
                    data = json.loads(line)
                    normalized_data = {k.lower(): v for k, v in data.items()}
                    func_name = normalized_data.get(json_key, '').strip()
                    if func_name:
                        current_sequence.append(func_name)
                else:
                    if 'start' in line or 'done' in line:
                        current_sequence.append(line)
                    else:
                        parts = line.split(':')
                        if len(parts) > 1:
                            current_sequence.append(parts[1].strip().split(' ')[0])
 
        if len(current_sequence) > 2:
            sequences.append(tokenizer.encode(current_sequence, is_pretokenized=True).ids)
            labels.append(label_map.get(label_text, 0))
            filenames.append(file_name)
 
    print(f"Loaded {len(sequences)} test sample(s) from '{test_dir}'.")
    return {"sequences": sequences, "labels": labels, "files": filenames}
