"""Greedy HiTab inference using the checkpoint's saved geometry and preprocessing."""
import argparse
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import AutoTokenizer, LlamaConfig
from .data import SupervisedDataset
from .model import CircleLlamaForCausalLM
from .inference_shards import shard_indices, merge_shards
from .layer_schedule import TPE_MODES


def run_worker(rank, args, workers, shard_dir):
    device = f'cuda:{rank % torch.cuda.device_count()}' if args.device == 'cuda' else args.device
    if device.startswith('cuda'):
        torch.cuda.set_device(torch.device(device))
    config = LlamaConfig.from_pretrained(args.model_name_or_path)
    if getattr(config, 'AGE_mode', 'none') in TPE_MODES and getattr(config, 'tpe_implementation', None) != 'upstream_token_order_v1':
        raise ValueError('Legacy split-frequency 2D checkpoint is incompatible with token-order 2D-TPE; retrain it')
    if getattr(config, 'circle_rope_version', None) not in (1, 2, 3):
        raise ValueError('Use a trained Column-CircleRoPE checkpoint')
    evaluation_mode = getattr(args, 'rope_mode', 'checkpoint')
    model = CircleLlamaForCausalLM.from_pretrained(args.model_name_or_path, config=config, torch_dtype='auto').to(device).eval()
    if evaluation_mode != 'checkpoint':
        model.evaluation_rope_mode = 'original' if evaluation_mode == 'rope' else 'none'
    print(f'[inference] rope_mode={evaluation_mode} effective_AGE_mode={getattr(model,"evaluation_rope_mode",config.AGE_mode)}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=False)
    context_limit = model.config.circle_model_max_length
    truncate = getattr(config, 'ss2d_truncate', False)
    if truncate and not 0 < args.max_new_tokens < context_limit:
        raise ValueError('Require 0 < max_new_tokens < context limit')
    # Dataset includes one temporary EOS, removed before generation.
    tokenizer.model_max_length = context_limit - args.max_new_tokens + 1 if truncate else context_limit
    data_args = SimpleNamespace(**model.config.to_dict())
    records = json.loads(Path(args.data_path).read_text(encoding='utf-8'))
    results = []
    assigned = shard_indices(len(records), rank, workers)
    print(f'[inference worker={rank} device={device}] samples={len(assigned)}', flush=True)
    for completed, index in enumerate(assigned):
        record = records[index]
        if completed % 25 == 0:
            print(f'[inference worker={rank}] {completed}/{len(assigned)}', flush=True)
        prompt = dict(record, output='')
        dataset = SupervisedDataset(io.StringIO(json.dumps([prompt])), tokenizer, data_args)
        if not len(dataset):
            results.append(dict(index=index, status='skipped_by_preprocessing', prediction=None,
                                predict='', output=record['output'], answer=record['output']))
            continue
        item = dataset[0]
        length_info = {}
        if getattr(args, 'length_intervention', False):
            if config.AGE_mode != 'original' or getattr(config,'tda_prompt_order','question_first') != 'question_first':
                raise ValueError('Length intervention requires original RoPE and question-first inputs')
            spec = record['length_experiment']
            if spec['kind'] == 'padding':
                from .length_intervention import apply_padding
                item, length_info = apply_padding(record,item,tokenizer,data_args)
            if item is None or len(item['input_ids'])-1+args.max_new_tokens > tokenizer.model_max_length:
                results.append(dict(index=index,status='skipped_context_budget',predict='',output=record['output']))
                continue
            length_info['input_tokens'] = len(item['input_ids'])-1
        # Empty answer preprocessing adds only EOS; remove it for generation.
        ids = item['input_ids'][:-1].unsqueeze(0).to(device)
        xyz = item['position_ids'][:-1].unsqueeze(0).to(device)
        extra = {}
        if getattr(config,'spdr_enabled',False) or getattr(config,'table_decomposed_attention',False) or getattr(config,'ss2d_enabled',False) or getattr(config,'prefix_lm_mode','none') != 'none':
            from .spdr import FIELDS
            if getattr(config,'table_decomposed_attention',False):
                from .table_attention import EXTRA_FIELDS
                FIELDS=FIELDS+EXTRA_FIELDS
            extra = {key:item[key][:-1].unsqueeze(0).to(device) for key in FIELDS}
        if getattr(config,'ss2d_enabled',False) or model.matched_ffn:
            extra.update({k:item[k].unsqueeze(0).to(device) for k in ('ss2d_rows','ss2d_cols')})
        generation_budget = args.max_new_tokens
        if truncate or getattr(args, 'limit_generation_to_context', False):
            generation_budget = min(generation_budget, context_limit - ids.shape[1])
        if generation_budget < 1:
            raise ValueError('No generation space after preprocessing')
        with torch.inference_mode():
            handle = None
            if getattr(args, 'ss2d_trace_dir', None):
                from .ss2d_analysis import trace_hook
                if not getattr(config, 'ss2d_enabled', False):
                    raise ValueError('Propagation analysis requires an SS2D/SSM checkpoint')
                handle = model.table_ss2d.register_forward_pre_hook(
                    trace_hook(Path(args.ss2d_trace_dir) / f'{index}.json',
                               args.ss2d_trace_max_cells))
            output = model.generate(input_ids=ids, position_ids=xyz, attention_mask=torch.ones_like(ids),
                                    max_new_tokens=generation_budget, do_sample=False, use_cache=True,
                                    pad_token_id=tokenizer.pad_token_id, eos_token_id=(model.generation_config.eos_token_id or tokenizer.eos_token_id), **extra)
            if handle is not None:
                handle.remove()
        prediction = tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)
        results.append(dict(index=index, question=record.get('question', ''), answer=record['output'],
                            output=record['output'], predict=prediction, prediction=prediction, status='ok', **length_info))
    (Path(shard_dir) / f'worker_{rank}.json').write_text(json.dumps(results, ensure_ascii=False), encoding='utf-8')
    print(f'[inference worker={rank}] completed {len(results)} samples', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name_or_path', required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--output_path', required=True)
    parser.add_argument('--max_new_tokens', type=int, default=128)
    parser.add_argument('--limit_generation_to_context', action='store_true',
                        help='Match src/inference.py: cap prompt plus generated tokens at model_max_length')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--num_workers', type=int, default=1)
    parser.add_argument('--rope_mode', choices=('checkpoint', 'rope', 'circle'), default='checkpoint')
    parser.add_argument('--ss2d_trace_dir', default=None)
    parser.add_argument('--ss2d_trace_max_cells', type=int, default=128)
    parser.add_argument('--length_intervention', action='store_true',
                        help='Enable explicit matched-length rows/visible-padding experimental records')
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error('num_workers must be positive')
    if args.num_workers > 1 and args.device != 'cuda':
        parser.error('Multi-GPU inference requires --device cuda (one worker per visible GPU)')
    if args.device == 'cuda' and torch.cuda.device_count() < 1:
        parser.error('No visible GPUs; check CUDA_VISIBLE_DEVICES')
    path = Path(args.output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    total = len(json.loads(Path(args.data_path).read_text(encoding='utf-8')))
    with tempfile.TemporaryDirectory(prefix='inference_shards_', dir=path.parent) as directory:
        if args.num_workers == 1:
            run_worker(0, args, 1, directory)
        else:
            torch.multiprocessing.spawn(run_worker, args=(args, args.num_workers, directory),
                                        nprocs=args.num_workers, join=True)
        shards = [json.loads((Path(directory) / f'worker_{rank}.json').read_text(encoding='utf-8'))
                  for rank in range(args.num_workers)]
        results = merge_shards(shards, total)
        pending = Path(directory) / 'merged.json'
        pending.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        pending.replace(path)
    print(f'[inference] merged {len(results)} records -> {path}', flush=True)


if __name__ == '__main__':
    main()
