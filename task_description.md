# ML Engineer Task: Neural Speech Decoding with GRU and CTC

This document describes the codebase, available data, and the implementation tasks for the candidate.

---

## Repository structure and available data

### Data files

- **`data/willet_cleaned_train_data.pkl`** — Training set (Willett neural speech dataset, cleaned).
- **`data/willet_cleaned_test_data.pkl`** — Test set.

Both are loaded with `pickle.load()`. Each yields a **single dictionary** with the following keys:

| Key | Description | Shape / type |
|-----|-------------|--------------|
| `neural_features` | Neural activity per utterance | List of arrays; each item has shape `(T_i, C)` where `T_i` is variable time steps (20 ms bins), `C` is number of channels. Signals are recorded from human speech motor cortex from a single participant (Willett et al 2023). |
| `n_time_steps` | Number of valid time steps per utterance | List of ints |
| `seq_class_ids` | Phoneme label sequence (class IDs) per utterance | List of 1D arrays; used for CTC training |
| `seq_len` | Length of the phoneme sequence per utterance | List of ints |
| `sentence_label` | Text transcription per utterance | List of strings |
| `dayIdx` | Recording day index per utterance | List/array of ints; used for day-specific modelling |

- **Train:** 8,800 samples. **Test:** 880 samples.  
- Batches are built with variable `T` (padded to `T_max` per batch) and fixed `C`; the collate function pads channels to **256** when `C < 256`.

### Phoneme vocabulary and helpers

Defined in **`dataset.py`**:

- **`PHONE_DEF`** — 39 ARPAbet phonemes: `AA`, `AE`, `AH`, `AO`, `AW`, `AY`, `B`, `CH`, `D`, `DH`, `EH`, `ER`, `EY`, `F`, `G`, `HH`, `IH`, `IY`, `JH`, `K`, `L`, `M`, `N`, `NG`, `OW`, `OY`, `P`, `R`, `S`, `SH`, `T`, `TH`, `UH`, `UW`, `V`, `W`, `Y`, `Z`, `ZH`.
- **`PHONE_DEF_SIL`** — `PHONE_DEF` plus `SIL` (silence) → **40 classes** for the phoneme logit head.
- **`phoneToId(p)`**, **`phoneToIdDict`**, **`idToPhone`** — Mapping between phoneme symbols and class indices.
- **`idsToPhonemes(seqClassIDs, idToPhone)`** — Converts a sequence of phoneme IDs to phoneme symbols (e.g. for PER and logging). Note: IDs in the data may be stored with +1 offset; the function assumes `id - 1` for lookup.

Labels use **0 as padding and blank**; the model should output logits for the 41 phoneme classes (40 + the 0 class reserved for blank class).

### Classes and collate

- **`BaseNeuralTextDataset`** (in **`dataset.py`**):  
  - Constructor: `data_dict`, `eval_type="val"`, `source_dataset="willett"`, `pad_channel=None`.  
  - For `eval_type="val"` (train/val), each item includes `neural_features`, `n_time_steps`, `seq_class_ids`, `seq_len`, `sentence_label`, `transcriptions`, `day`, `source_dataset`.  
  - For test, items omit `seq_class_ids`, `seq_len`, `sentence_label`, `transcriptions`. 
  -For this task, use "val" for the test set, since you will have access to the phonemes and you can use them to evaluate your model.
  - Optional channel padding to `pad_channel` is applied per sample.

- **`collate_fn_flexible`** (in **`dataset.py`**):  
  - Builds batches from `BaseNeuralTextDataset` (or an augmented variant).  
  - Returns a dict with:  
    - `neural_features` `(B, T_max, C)`, `neural_lengths` `(B,)`, `neural_mask` `(B, T_max)`  
    - `seq_class_ids` `(B, L_max)`, `seq_lengths` `(B,)`, `seq_mask` `(B, L_max)` when labels exist  
    - `day` `(B,)`, `n_time_steps` `(B,)`, `sentence_label`, `transcriptions`, `source_dataset`  
  - Uses `pad_val_feat=0.0`, `pad_val_id=0`; pads channel dimension to 256 if needed.

### Config

- **`config.py`**:  
  - `WILLETT_TRAIN_DATASET = "data/willet_cleaned_train_data.pkl"`  
  - `WILLETT_TEST_DATASET = "data/willet_cleaned_test_data.pkl"`

### Reference

- **`test_data_loading.ipynb`** — Example of loading train/test data, building `BaseNeuralTextDataset`, using `collate_fn_flexible`, and inspecting batch shapes and `idsToPhonemes`.
- **`dcond_lift_paper.pdf`** — Paper describing the method; the “variant” to implement (Task 4) is defined here.

---

## Task 1: Basic GRU model (PyTorch)

Implement a **basic GRU-based model** that:

1. **Unfolds** the neural input with a given **kernel size** and **stride** (e.g. 1D convolution or sliding window) to produce a sequence of frames that the GRU will process.
2. Uses **linear day-specific transforms**: one linear (affine) transformation per day (indexed by `day` in the batch), applied to the neural features (or to the unfolded representation) before or inside the model (e.g. per-day linear layer or bias/gain).
3. Feeds the day-transformed sequence through a **GRU** and outputs **phoneme logits** (41 classes including blank for CTC) at each time step of the model’s output sequence.

The model should accept batched neural data `(B, T, C)`, lengths, and `day` indices, and return logits (and optionally the output length after unfolding/GRU) for use with CTC loss.

---

## Task 2: PyTorch Lightning trainer

Implement a **PyTorch Lightning** training/evaluation pipeline that:

1. **Trains** the model with **CTC loss** (e.g. `torch.nn.CTCLoss`), using:
   - Model logits: `(B, T_out, num_classes)` (or `(T_out, B, num_classes)` if required by CTC).
   - Targets: `seq_class_ids`, with `seq_lengths` and **neural (output) lengths** for the loss.
2. **Evaluates** with **Phoneme Error Rate (PER)** (e.g. edit distance between predicted and target phoneme sequences, normalized by length). Use `idsToPhonemes` (or equivalent) to decode model predictions and compare to ground-truth phoneme sequences.
3. Logs training and val losses as well as validation phoneme error rate (val_per)
4. Exposes or uses the following from the model / data pipeline:
   - **Expected length of the neural signal after modelling**: a method or formula that, given input length and optionally kernel/stride/GRU subsampling, returns the expected output length (needed for CTC and PER).
   - **Data augmentation**: at least **smoothing** (e.g. temporal moving average or Gaussian filter) and **Gaussian noise** on the neural features; applied in the dataset or in the Lightning module.
   - **Embeddings before the phoneme logit head**: a way to get the hidden representation (e.g. last GRU hidden or per-step hidden) **before** the final linear layer that produces phoneme logits (for analysis or downstream use).

---

## Task 3: Paper variant

Implement the **variant described in `dcond_lift_paper.pdf`** (e.g. DCond-LIFT or the specific architecture/objective in the paper). This may include:

- Different topology (e.g. extra layers, conditioning, or loss terms).
- Use of the same data format and phoneme setup as above, and integration with the same trainer (CTC, PER, wandb).

Details should be taken from the paper; the implementation should live in the same codebase and be as modular and reusable as possible.
Define an **abstract base class** (e.g. `SpeechDecoder`) that specifies the interface all speech decoding models must implement (e.g. forward signature, method for output length, method for embeddings before the phoneme head).
- **All models** (the basic GRU model from Task 1 and the paper variant from Task 3) must **inherit from this `SpeechDecoder`** class and implement its abstract methods.

---

## Bonus: HuggingFace AutoModel compatibility

Ensure that all models are **compatible with the HuggingFace `AutoModel` interface**:

- Implement the expected API (e.g. `from_pretrained`, `save_pretrained`, or registration via `AutoModel.register`) so that the model can be loaded with something like `AutoModel.from_pretrained(...)` from the HuggingFace ecosystem.
- Follow the usual pattern: config class (e.g. `SpeechDecoderConfig`) and model class that can be registered and instantiated from config / pretrained paths.

---


## Summary checklist

- [ ] **Task 1:** GRU model with kernel/stride unfolding, linear day-specific transforms, phoneme logits.
- [ ] **Task 2:** Lightning trainer with CTC loss, PER, wandb; expected output length; augmentation (smoothing + Gaussian noise); embeddings before phoneme head.
- [ ] **Task 3:** Paper variant from `dcond_lift_paper.pdf` implemented.
- [ ] **Bonus:** Models compatible with HuggingFace `AutoModel`.

Use the existing **`dataset.py`**, **`config.py`**, and **`test_data_loading.ipynb`** for data loading and batch format. Preserve the phoneme vocabulary and ID conventions (`PHONE_DEF_SIL`, 40 classes, 0 as padding) across all components.

To pass this stage of interview it's not critical to solve this task at 100%, but it's important to show that the candidate is able to think and write an efficient, modular, clean and tested implementation that aims to solve the presented challenges. 