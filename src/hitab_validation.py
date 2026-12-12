"""HiTab held-out generation selection using the shared column-type workflow."""
import json
import math
from pathlib import Path

from transformers import TrainerCallback
from circle_rope_hitab.validation import (
    prepare_coltype_split, build_validation_prompts, ColTypeValidationTrainer,
)
from circle_rope_hitab.callbacks import FinalValidationCallback, SaveOnlyBestCallback


def split_validation(args, training):
    if args.position_encoding != 'circle_rope':
        raise ValueError('HiTab generation validation requires Circle training')
    if args.validation_size <= 0 or args.validation_max_new_tokens <= 0:
        raise ValueError('Validation size and generation budget must be positive')
    if args.rope_initial_fraction is not None or args.mixed_initial_fraction is not None:
        raise ValueError('HiTab validation does not support layer curricula')
    destination = Path(training.output_dir) / 'validation_split'
    # Only rank zero writes; all ranks subsequently verify the identical selection.
    with training.main_process_first(desc='HiTab validation split'):
        train, validation = prepare_coltype_split(
            args.data_path, destination, '', args.validation_size, training.seed)
    args.data_path = str(train)
    args.validation_data_path = str(validation)
    args.validation_size = 0
    return json.loads(validation.read_text(encoding='utf-8'))


class AfterRampValidationCallback(TrainerCallback):
    """Compare checkpoints only after the linear offset reaches its target."""
    def __init__(self, fraction):
        self.fraction = fraction

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step < math.ceil(self.fraction * state.max_steps):
            control.should_evaluate = False
            control.should_save = False
        return control


def prepare_validation_trainer(base, args, training, tokenizer, data_module, callbacks):
    records, prompts = build_validation_prompts(args.validation_data_path, tokenizer, args)
    training.metric_for_best_model = 'eval_ACC'
    training.greater_is_better = True
    training.load_best_model_at_end = True
    callbacks.extend([FinalValidationCallback(), SaveOnlyBestCallback()])
    if args.circle_table_layout == 'residual_ring' and args.circle_structure_schedule == 'linear':
        callbacks.append(AfterRampValidationCallback(args.circle_structure_end_fraction))

    class HiTabValidationTrainer(ColTypeValidationTrainer, base):
        validation_task = 'hitab'
        # None selects the checkpoint's own mode, matching inference --rope_mode checkpoint.
        validation_rope_mode = None

    return HiTabValidationTrainer, dict(validation_records=records, validation_prompts=prompts,
                                      validation_max_new_tokens=args.validation_max_new_tokens)


def save_validation_summary(trainer):
    checkpoint = trainer.state.best_model_checkpoint
    if not checkpoint:
        raise RuntimeError('No validation checkpoint was selected')
    # Trainer restores weights, but not config; the ramp callback also runs at train end.
    config = json.loads((Path(checkpoint) / 'config.json').read_text(encoding='utf-8'))
    model = trainer.accelerator.unwrap_model(trainer.model)
    if 'circle_structure_current_alpha' in config:
        model.config.circle_structure_current_alpha = config['circle_structure_current_alpha']
    metrics = trainer.evaluate(metric_key_prefix='best_validation')
    trainer.save_metrics('best_validation', metrics)
    if trainer.is_world_process_zero():
        summary = dict(metric='eval_ACC', best_metric=trainer.state.best_metric,
                       best_model_checkpoint=checkpoint, stopped_step=trainer.state.global_step,
                       patience=trainer.args.early_stopping_patience,
                       validation_size=len(trainer.validation_records),
                       evaluation_rope_mode='checkpoint',
                       validation_split='validation_split/train_validation_manifest.json',
                       circle_structure_current_alpha=config.get('circle_structure_current_alpha'))
        (Path(trainer.args.output_dir) / 'validation_selection_summary.json').write_text(
            json.dumps(summary, indent=2), encoding='utf-8')
