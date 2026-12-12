"""Held-out, free-generation column-type validation (all-RoPE deployment mode)."""
import copy
import io
import json
import random
from pathlib import Path

import torch
from transformers import Trainer
from .data import SupervisedDataset
from .evaluate_tasks import evaluate


def prepare_coltype_split(source, destination, train_size='20000', validation_size=1000, seed=42):
    records = json.loads(Path(source).read_text(encoding='utf-8-sig'))
    count = int(train_size) if train_size else len(records) - validation_size
    if count <= 0 or validation_size <= 0 or count + validation_size > len(records):
        raise ValueError('Insufficient training records for disjoint train/validation selections')
    indices = random.Random(seed).sample(range(len(records)), count + validation_size)
    training, validation = indices[:count], indices[count:]
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    files = {
        'train_selection.json': [records[i] for i in training],
        'validation_selection.json': [records[i] for i in validation],
        'train_validation_manifest.json': dict(source=str(Path(source).resolve()), seed=seed,
                                              train_indices=training, validation_indices=validation),
    }
    for name, value in files.items():
        path = destination / name
        if path.exists() and json.loads(path.read_text(encoding='utf-8')) != value:
            raise ValueError(f'Train/validation selection changed; use a new output_root: {path}')
    for name, value in files.items():
        path = destination / name
        if not path.exists():
            path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    return destination / 'train_selection.json', destination / 'validation_selection.json'


def build_validation_prompts(path, tokenizer, data_args):
    records = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not records:
        raise ValueError('Empty validation set')
    args = copy.copy(data_args)
    args.train_sample_size = None
    prompts = []
    for record in records:
        dataset = SupervisedDataset(io.StringIO(json.dumps([dict(record, output='')])), tokenizer, args)
        # Match inference.py: never feed the answer or the empty target's EOS.
        prompts.append({key: value[:-1] if value.ndim else value for key, value in dataset[0].items()
                        if key != 'labels'} if len(dataset) else None)
    return records, prompts


class ColTypeValidationTrainer(Trainer):
    def __init__(self, *args, validation_records, validation_prompts, validation_max_new_tokens=100, **kwargs):
        super().__init__(*args, **kwargs)
        self.validation_records = validation_records
        self.validation_prompts = validation_prompts
        self.validation_max_new_tokens = validation_max_new_tokens

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix='eval'):
        wrapped = self.model_wrapped
        if hasattr(wrapped, 'zero_optimization_stage') and wrapped.zero_optimization_stage() >= 3:
            raise ValueError('Generation validation currently supports DeepSpeed ZeRO stages 0-2 only')
        model = self.accelerator.unwrap_model(wrapped)
        previous_mode = getattr(model, 'evaluation_rope_mode', None)
        was_training = model.training
        distributed = torch.distributed.is_initialized()
        rank = torch.distributed.get_rank() if distributed else 0
        world = torch.distributed.get_world_size() if distributed else 1
        predictions = []
        model.eval()
        model.evaluation_rope_mode = getattr(self, 'validation_rope_mode', 'original')
        try:
            with torch.inference_mode(), self.compute_loss_context_manager():
                for index in range(rank, len(self.validation_records), world):
                    prompt = self.validation_prompts[index]
                    budget = 0 if prompt is None else min(
                        self.validation_max_new_tokens,
                        self.tokenizer.model_max_length - len(prompt['input_ids']))
                    if budget <= 0:
                        predictions.append(dict(index=index, predict='', status='skipped'))
                        continue
                    ids = prompt['input_ids'].unsqueeze(0).to(self.args.device)
                    xyz = prompt['position_ids'].unsqueeze(0).to(self.args.device)
                    extra = {}
                    if (getattr(getattr(model,'config',None),'spdr_enabled',False)
                            or getattr(getattr(model,'config',None),'table_decomposed_attention',False)
                            or getattr(getattr(model,'config',None),'ss2d_enabled',False)):
                        from .spdr import FIELDS
                        if getattr(model.config,'table_decomposed_attention',False):
                            from .table_attention import EXTRA_FIELDS
                            FIELDS=FIELDS+EXTRA_FIELDS
                        extra = {k:prompt[k].unsqueeze(0).to(self.args.device) for k in FIELDS}
                    if getattr(getattr(model,'config',None),'ss2d_enabled',False):
                        extra.update({k:prompt[k].unsqueeze(0).to(self.args.device) for k in ('ss2d_rows','ss2d_cols')})
                    generated = model.generate(input_ids=ids, position_ids=xyz,
                                               attention_mask=torch.ones_like(ids),
                                               max_new_tokens=budget, do_sample=False, use_cache=True,
                                               synced_gpus=False, pad_token_id=self.tokenizer.pad_token_id,
                                               eos_token_id=self.tokenizer.eos_token_id, **extra)
                    text = self.tokenizer.decode(generated[0, ids.shape[1]:], skip_special_tokens=True)
                    predictions.append(dict(index=index, predict=text, status='ok'))
            if distributed:
                shards = [None] * world
                torch.distributed.all_gather_object(shards, predictions)
                predictions = [item for shard in shards for item in shard]
            scores, _ = evaluate(getattr(self, 'validation_task', 'col_type'), self.validation_records, predictions)
            if 'ACC' not in scores:
                raise ValueError('Column-type validation requires ACC for checkpoint selection; '
                                 f'scorer returned: {sorted(scores)}')
            # Older deployed scorers may omit auxiliary metrics such as Precision.
            # Never fabricate zeros for missing metrics; ACC remains mandatory.
            metrics = {f'{metric_key_prefix}_{key}': scores[key]
                       for key in ('ACC', 'Precision', 'Recall', 'F1', 'coverage') if key in scores}
        finally:
            if previous_mode is None:
                del model.evaluation_rope_mode
            else:
                model.evaluation_rope_mode = previous_mode
            model.train(was_training)
        self.log(metrics)
        if metric_key_prefix == 'eval':
            self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
        return metrics
