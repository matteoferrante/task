import os
import torch
import numpy as np
import pandas as pd
import time
from tqdm import tqdm
import pickle
from torch.nn.utils.rnn import pad_sequence


PHONE_DEF = [
    'AA', 'AE', 'AH', 'AO', 'AW',
    'AY', 'B',  'CH', 'D', 'DH',
    'EH', 'ER', 'EY', 'F', 'G',
    'HH', 'IH', 'IY', 'JH', 'K',
    'L', 'M', 'N', 'NG', 'OW',
    'OY', 'P', 'R', 'S', 'SH',
    'T', 'TH', 'UH', 'UW', 'V',
    'W', 'Y', 'Z', 'ZH'
]
PHONE_DEF_SIL = PHONE_DEF + ['SIL']

def phoneToId(p):
    return PHONE_DEF_SIL.index(p)

phoneToIdDict = {p:phoneToId(p) for p in PHONE_DEF_SIL}

idToPhone = {v: k for k, v in phoneToIdDict.items()}

def idsToPhonemes(seqClassIDs, idToPhone = idToPhone):
    """
    Converts a sequence of phoneme IDs back to their phoneme representations.
    
    Args:
        seqClassIDs (numpy array): The numerical sequence of phoneme IDs.
        idToPhone (dict): A dictionary mapping phoneme IDs back to phonemes.
        
    Returns:
        list: The corresponding phoneme sequence.
    """
    phonemeSeq = [idToPhone[id - 1] for id in seqClassIDs if id > 0]  # -1 because IDs were stored with +1
    return phonemeSeq




class BaseNeuralTextDataset(torch.utils.data.Dataset):
    """for train, validation and test
    """

    def __init__(self, data_dict, eval_type="val", source_dataset="willett", pad_channel=None):
        self.neural_features = data_dict['neural_features']
        self.n_time_steps = data_dict['n_time_steps']
        self.seq_class_ids = data_dict['seq_class_ids']
        self.seq_len = data_dict['seq_len']
        self.sentence_label = data_dict['sentence_label']
        self.transcriptions = data_dict["sentence_label"]
        self.days = torch.tensor(data_dict["dayIdx"], dtype=torch.long)
        self.eval_type = eval_type
        self.source_dataset = source_dataset #card or willet
        self.pad_channel = pad_channel
        
    def __len__(self):
        return len(self.neural_features)

    def __getitem__(self, idx):

        neural_features = torch.tensor(self.neural_features[idx], dtype=torch.float32)

        if self.pad_channel is not None:
            C = neural_features.shape[-1]
            if C < self.pad_channel:
                pad_size = self.pad_channel - C
                pad_tensor = torch.full((neural_features.shape[0], pad_size), 0.0)
                neural_features = torch.cat([neural_features, pad_tensor], dim=-1)

        if self.eval_type == "val":
            seq_class_ids = self.seq_class_ids[idx]
            #remove padding (class 0)
            seq_class_ids = [p.item() for p in seq_class_ids if p != 0]



            item =  {
                'neural_features': neural_features,
                'n_time_steps': self.n_time_steps[idx],
                'seq_class_ids': torch.tensor(seq_class_ids, dtype=torch.long),
                'seq_len': torch.tensor(self.seq_len[idx], dtype=torch.long),
                'sentence_label': self.sentence_label[idx],
                'transcriptions': self.transcriptions[idx],
                'day': self.days[idx],
                'source_dataset': self.source_dataset
            }

            return item
        else: #test set
            item =  {
                'neural_features': neural_features,
                'n_time_steps': self.n_time_steps[idx],
                'day': self.days[idx],
                'source_dataset': self.source_dataset
            }
            return item



def collate_fn_flexible(
    batch,
    *,
    pad_val_feat: float = 0.0,   # padding value for neural frames
    pad_val_id: int = 0,         # padding value for seq_class_ids (0 = your PAD)
    make_masks: bool = True,     # return masks for padded dims
):
    """
    Flexible collate for:
      - AugmentedNeuralTextDataset (train)
      - BaseNeuralTextDataset (val/test)

    Returns a dict with:
      - neural_features:  (B, T_max, C)
      - neural_lengths:   (B,)
      - neural_mask:      (B, T_max) [optional]
      - seq_class_ids:    (B, L_max) [if present]
      - seq_lengths:      (B,)       [if present]
      - seq_mask:         (B, L_max) [optional, if seq_class_ids present]
      - day:              (B,)
      - n_time_steps:     (B,)
      - sentence_label:   list[str]  [if present]
      - transcriptions:   list[str]  [if present]
      - merged_segments:  list[list] [if present]
      - assignments:      list[list/tuples] [if present]
      - augmentation:     list[str]  [if present]
    """

    # Helper to check optional keys
    def has_key(k):
        return (k in batch[0]) and (batch[0][k] is not None)

    B = len(batch)

    # ---------- Neural features (variable T, fixed C) ----------
    feats = [b['neural_features'] for b in batch]  # each (T_i, C)
    # ensure tensors and float dtype
    feats = [f if isinstance(f, torch.Tensor) else torch.tensor(f, dtype=torch.float32) for f in feats]
    feats = [f.float() for f in feats]

    # lengths
    neural_lengths = torch.tensor([f.shape[0] for f in feats], dtype=torch.long)

    # pad along time (dim=0), batch_first=True -> (B, T_max, C)
    neural_features = pad_sequence(feats, batch_first=True, padding_value=pad_val_feat)


    C = neural_features.shape[-1]
    if C < 256:
        pad_size = 256 - C
        pad_tensor = torch.full((B, neural_features.shape[1], pad_size), pad_val_feat)
        neural_features = torch.cat([neural_features, pad_tensor], dim=-1)

    out = {
        'neural_features': neural_features,       # (B, T_max, C)
        'neural_lengths': neural_lengths,         # (B,)
    }

    # n_time_steps (if provided) – keep for convenience
    if has_key('n_time_steps'):
        out['n_time_steps'] = torch.tensor([int(b['n_time_steps']) for b in batch], dtype=torch.long)
    else:
        out['n_time_steps'] = neural_lengths.clone()

    # optional mask for neural time dimension
    if make_masks:
        T_max = neural_features.size(1)
        out['neural_mask'] = torch.arange(T_max).unsqueeze(0).repeat(B, 1)
        out['neural_mask'] = (out['neural_mask'] < neural_lengths.unsqueeze(1)).to(torch.bool)  # (B, T_max)

    # ---------- Label sequence (seq_class_ids) ----------
    if has_key('seq_class_ids'):
        seqs = [b['seq_class_ids'] for b in batch]  # each (L_i,)
        seqs = [s if isinstance(s, torch.Tensor) else torch.tensor(s, dtype=torch.long) for s in seqs]
        seqs = [s.long() for s in seqs]

        seq_lengths = torch.tensor([s.shape[0] for s in seqs], dtype=torch.long)
        seq_class_ids = pad_sequence(seqs, batch_first=True, padding_value=pad_val_id)  # (B, L_max)

        out['seq_class_ids'] = seq_class_ids
        out['seq_lengths'] = seq_lengths

        if make_masks:
            L_max = seq_class_ids.size(1)
            out['seq_mask'] = torch.arange(L_max).unsqueeze(0).repeat(B, 1)
            out['seq_mask'] = (out['seq_mask'] < seq_lengths.unsqueeze(1)).to(torch.bool)  # (B, L_max)

    # ---------- Day ----------
    if has_key('day'):
        # allow tensor or int in the samples
        day_vals = [int(b['day']) if not isinstance(b['day'], torch.Tensor) else int(b['day'].item()) for b in batch]
        out['day'] = torch.tensor(day_vals, dtype=torch.long)

    # ---------- Strings and per-item metadata ----------
    if has_key('sentence_label'):
        out['sentence_label'] = [b['sentence_label'] for b in batch]
    if has_key('transcriptions'):
        out['transcriptions'] = [b['transcriptions'] for b in batch]
    
    if has_key('source_dataset'):
        out['source_dataset'] = [b['source_dataset'] for b in batch]

    
    return out


