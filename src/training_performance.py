"""Training-step measurements for data-parallel and DeepSpeed ZeRO training."""
import json
import os
import faulthandler
from pathlib import Path
import time
import uuid
import sys
import torch
from transformers import Trainer, TrainerCallback


def percentile(values, q):
    values = sorted(values)
    p = (len(values) - 1) * q
    i = int(p)
    return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (p - i)


def aggregate_step(per_rank):
    elapsed = max(r[0] for r in per_rank)
    result = dict(step_seconds=elapsed)
    for i, name in enumerate(['examples', 'input_tokens', 'padded_tokens', 'target_tokens'], 1):
        result[name] = int(sum(r[i] for r in per_rank))
        result[name + '_per_second'] = result[name] / elapsed
    result['microbatches_global'] = int(sum(r[5] for r in per_rank))
    result['per_rank'] = [dict(rank=i, step_seconds=r[0], examples=int(r[1]), input_tokens=int(r[2]),
                              microbatches=int(r[5]), allocated_bytes=int(r[6]), reserved_bytes=int(r[7]),
                              peak_allocated_bytes=int(r[8]), peak_reserved_bytes=int(r[9]))
                          for i, r in enumerate(per_rank)]
    return result


def summarize_steps(rows):
    if not rows:
        return {'steps': 0}
    elapsed = sum(r['step_seconds'] for r in rows)
    result = dict(steps=len(rows), training_step_seconds=elapsed,
                  mean_step_seconds=elapsed / len(rows),
                  step_p50_ms=1000 * percentile([r['step_seconds'] for r in rows], .5),
                  step_p95_ms=1000 * percentile([r['step_seconds'] for r in rows], .95))
    for name in ['examples', 'input_tokens', 'padded_tokens', 'target_tokens']:
        result[name + '_per_second'] = sum(r[name] for r in rows) / elapsed
    for name in ['peak_allocated_bytes', 'peak_reserved_bytes']:
        result[name + '_by_rank'] = [max(r['per_rank'][i][name] for r in rows)
                                    for i in range(len(rows[0]['per_rank']))]
    result['max_single_gpu_peak_allocated_gib'] = max(result['peak_allocated_bytes_by_rank']) / 2**30
    return result


class TrainingPerformanceCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer
        self.active = False
        self.rows = []
        self.mode_steps = {}
        self.file = None

    def on_train_begin(self, args, state, control, **kwargs):
        if os.getenv('TRAIN_STARTUP_DEBUG') == '1':
            faulthandler.cancel_dump_traceback_later()
            print(f"[train-startup rank={os.getenv('RANK', '0')}] on_train_begin reached", flush=True)
        self.device = args.device
        self.cuda = self.device.type == 'cuda'
        self.distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        self.rank = torch.distributed.get_rank() if self.distributed else 0
        self.world_size = torch.distributed.get_world_size() if self.distributed else 1
        if self.rank == 0:
            self.directory = Path(args.output_dir) / 'training_performance'
            self.directory.mkdir(parents=True, exist_ok=True)
            self.run_id = time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
            self.file = (self.directory / (self.run_id + '.jsonl')).open('w', encoding='utf-8', buffering=1)
            self.file.write(json.dumps(dict(type='metadata', torch=torch.__version__, world_size=self.world_size,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                per_device_train_batch_size=args.per_device_train_batch_size,
                warmup_steps_per_mode=args.train_perf_warmup_steps,
                timing='on_step_begin to on_step_end; excludes eval/save and prefetched batches',
                parallelism='data parallel / DeepSpeed ZeRO, not tensor or pipeline parallel')) + '\n')
            print(f'[train-perf] results: {self.file.name}', flush=True)

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self.mode = str(getattr(getattr(model, 'config', None), 'table_read_mode',
                                getattr(self.trainer, 'performance_mode', 'standard')))
        self.counts = torch.zeros(5, dtype=torch.float64, device=self.device)
        if self.cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self.started = time.perf_counter()
        self.active = True

    def count_batch(self, inputs):
        if not self.active:
            return
        ids = inputs['input_ids']
        mask = inputs.get('attention_mask')
        valid = mask.sum() if mask is not None else ids.ne(self.trainer.tokenizer.pad_token_id).sum()
        self.counts[0] += ids.shape[0]
        self.counts[1] += valid.detach().to(self.device)
        self.counts[2] += ids.numel()
        if inputs.get('labels') is not None:
            self.counts[3] += inputs['labels'][..., 1:].ne(-100).sum().detach().to(self.device)
        self.counts[4] += 1

    def on_step_end(self, args, state, control, **kwargs):
        if not self.active:
            return
        if self.cuda:
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - self.started
        self.active = False
        memory = ([torch.cuda.memory_allocated(self.device), torch.cuda.memory_reserved(self.device),
                   torch.cuda.max_memory_allocated(self.device), torch.cuda.max_memory_reserved(self.device)]
                  if self.cuda else [0, 0, 0, 0])
        values = torch.cat((torch.tensor([elapsed], dtype=torch.float64, device=self.device), self.counts,
                            torch.tensor(memory, dtype=torch.float64, device=self.device)))
        if self.distributed:
            gathered = [torch.empty_like(values) for _ in range(self.world_size)]
            torch.distributed.all_gather(gathered, values)
        else:
            gathered = [values]
        if self.rank != 0:
            return
        self.mode_steps[self.mode] = self.mode_steps.get(self.mode, 0) + 1
        record = aggregate_step([v.cpu().tolist() for v in gathered])
        record.update(type='step', global_step=state.global_step, epoch=state.epoch, table_read_mode=self.mode,
                      warmup=self.mode_steps[self.mode] <= args.train_perf_warmup_steps)
        self.rows.append(record)
        self.file.write(json.dumps(record) + '\n')
        if state.global_step % args.train_perf_log_steps == 0 or len(self.rows) == 1:
            peaks = ','.join(f"rank{r['rank']}={r['peak_allocated_bytes']/2**30:.2f}GiB" for r in record['per_rank'])
            print(f"[train-perf] step={state.global_step} mode={self.mode} latency={record['step_seconds']:.3f}s "
                  f"tokens/s={record['input_tokens_per_second']:.1f} samples/s={record['examples_per_second']:.2f} "
                  f"peak_allocated({peaks}) warmup={record['warmup']}", flush=True)
            self.write_summary()

    def write_summary(self):
        if getattr(self, 'rank', None) != 0 or self.file is None:
            return
        result = dict(all_steps=summarize_steps(self.rows),
                      steady_steps=summarize_steps([r for r in self.rows if not r['warmup']]),
                      steady_by_mode={mode: summarize_steps([r for r in self.rows
                                     if not r['warmup'] and r['table_read_mode'] == mode]) for mode in self.mode_steps})
        target = self.directory / (self.run_id + '.summary.json')
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2), encoding='utf-8')
        temporary.replace(target)

    def on_train_end(self, args, state, control, **kwargs):
        if getattr(self, 'rank', None) != 0 or self.file is None:
            return
        self.write_summary()
        self.file.close()
        self.file = None


class PerformanceTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        self.startup_debug = os.getenv('TRAIN_STARTUP_DEBUG') == '1'
        if self.startup_debug:
            faulthandler.enable()
            faulthandler.dump_traceback_later(120, repeat=True)
            print(f"[train-startup rank={os.getenv('RANK', '0')}] constructing Trainer", flush=True)
        super().__init__(*args, **kwargs)
        if self.startup_debug:
            print(f"[train-startup rank={os.getenv('RANK', '0')}] Trainer constructed", flush=True)
        self.performance = None
        if self.args.measure_training_performance:
            if self.args.train_perf_log_steps < 1 or self.args.train_perf_warmup_steps < 0:
                raise ValueError('Invalid training performance log/warmup interval.')
            self.performance = TrainingPerformanceCallback(self)
            self.add_callback(self.performance)

    def train(self, *args, **kwargs):
        if self.startup_debug:
            print(f"[train-startup rank={os.getenv('RANK', '0')}] entering Trainer.train; preparing training runtime", flush=True)
        training_failed = False
        try:
            return super().train(*args, **kwargs)
        except BaseException as error:
            training_failed = True
            # Emit the essential cause before cleanup can fail (e.g. a full disk).
            try:
                print(f"[training-error rank={os.getenv('RANK', '0')}] "
                      f"{type(error).__name__}: {error}", file=sys.stderr, flush=True)
            except Exception:
                pass
            raise
        finally:
            try:
                if self.performance is not None:
                    # No collective here: persist completed steps even after Ctrl+C.
                    self.performance.on_train_end(self.args, self.state, None)
            except Exception as error:
                if not training_failed:
                    raise
                try:
                    print(f"[training-performance-cleanup-error] {type(error).__name__}: {error}",
                          file=sys.stderr, flush=True)
                except Exception:
                    pass
            finally:
                if self.startup_debug:
                    faulthandler.cancel_dump_traceback_later()

    def training_step(self, model, inputs, *args, **kwargs):
        if self.performance is not None:
            self.performance.count_batch(inputs)
        return super().training_step(model, inputs, *args, **kwargs)
