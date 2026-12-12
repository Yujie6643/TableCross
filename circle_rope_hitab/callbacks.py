from transformers import TrainerCallback, EarlyStoppingCallback


class SS2DAlphaLoggingCallback(TrainerCallback):
    """Report the learned scalar after optimizer updates, once on global rank 0."""
    def _report(self,args,state,model,event):
        if not state.is_world_process_zero or model is None:
            return
        from .table_ss2d import TableSS2D
        from .table_tabbie import TabbieCellEncoder
        import json
        from pathlib import Path
        for name,module in model.named_modules():
            if not isinstance(module,(TableSS2D,TabbieCellEncoder)):
                continue
            alpha=module.alpha.detach().float().item()
            method='tabbie' if isinstance(module,TabbieCellEncoder) else 'ss2d'
            print(f'[{method.upper()} alpha] event={event} step={state.global_step} '
                  f'alpha={alpha:.9g} init={module.initial_alpha:.9g}',flush=True)
            path=Path(args.output_dir)/f'{method}_alpha.jsonl'
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('a',encoding='utf-8') as f:
                f.write(json.dumps(dict(event=event,step=state.global_step,
                                       module=name,alpha=alpha,initial_alpha=module.initial_alpha))+'\n')

    def on_train_begin(self,args,state,control,model=None,**kwargs):
        self._report(args,state,model,'start')

    def on_step_end(self,args,state,control,model=None,**kwargs):
        self._report(args,state,model,'step')

    def on_train_end(self,args,state,control,model=None,**kwargs):
        self._report(args,state,model,'end')
import math


class StructureOffsetCallback(TrainerCallback):
    """Persist the active strength so checkpoint inference never restarts a ramp."""
    def __init__(self, model):
        self.model = model

    def _apply(self, state):
        from .structure_offset import alpha_at_step
        config = self.model.config
        config.circle_structure_current_alpha = alpha_at_step(config, state.global_step, state.max_steps)

    def on_train_begin(self, args, state, control, **kwargs):
        self._apply(state)

    def on_step_begin(self, args, state, control, **kwargs):
        self._apply(state)

    def on_step_end(self, args, state, control, **kwargs):
        self._apply(state)

    def on_train_end(self, args, state, control, **kwargs):
        self._apply(state)


class FinalValidationCallback(TrainerCallback):
    """Include the final update even when it is not an evaluation interval."""
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= state.max_steps:
            control.should_evaluate = True
            control.should_save = True
        return control


class SaveOnlyBestCallback(TrainerCallback):
    """Save only a strict validation improvement; Trainer rotates the old best."""
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        key = args.metric_for_best_model
        key = key if key.startswith('eval_') else f'eval_{key}'
        if metrics is None or key not in metrics:
            return control
        value = metrics[key]
        improved = state.best_metric is None or (
            value > state.best_metric if args.greater_is_better else value < state.best_metric)
        control.should_save = math.isfinite(value) and improved
        return control


class MixedThenRopeCallback(TrainerCallback):
    """Keep optimizer/LR state; switch after floor(fraction * max_steps) updates."""
    def __init__(self, model, fraction):
        if not math.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError('mixed_initial_fraction must be between 0 and 1')
        self.model = model
        self.fraction = fraction
        self.initial_mode = getattr(model.config, 'mixed_initial_mode', model.config.AGE_mode)
        if self.initial_mode != 'rope_5_circle':
            raise ValueError('Mixed-to-RoPE curriculum requires rope_5_circle')
        self.last_mode = None

    def _apply(self, state):
        boundary = math.floor(self.fraction * state.max_steps)
        if not 0 < boundary < state.max_steps:
            raise ValueError('Too few training steps for both curriculum phases')
        config = self.model.config
        config.AGE_mode = self.initial_mode if state.global_step < boundary else 'original'
        config.mixed_initial_mode = self.initial_mode
        config.mixed_initial_fraction = self.fraction
        config.mixed_rope_switch_step = boundary
        config.mixed_rope_total_steps = state.max_steps
        if config.AGE_mode != self.last_mode and state.is_world_process_zero:
            print(f'[MIXED TO ROPE] completed_updates={state.global_step} '
                  f'switch_after={boundary}/{state.max_steps} mode={config.AGE_mode}', flush=True)
        self.last_mode = config.AGE_mode

    def on_train_begin(self, args, state, control, **kwargs):
        self._apply(state)

    def on_step_begin(self, args, state, control, **kwargs):
        self._apply(state)

    def on_train_end(self, args, state, control, **kwargs):
        if state.global_step < state.max_steps:
            raise ValueError('Mixed-to-RoPE curriculum stopped before planned total steps')
        self._apply(state)


class RopeThenCircleCallback(TrainerCallback):
    """Switch all layers after ceil(fraction * max_steps) optimizer updates."""
    def __init__(self, model, fraction):
        if not math.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError('rope_initial_fraction must be between 0 and 1')
        self.model = model
        self.fraction = fraction
        self.last_mode = None

    def _apply(self, state):
        if state.max_steps <= 0:
            raise ValueError('Step curriculum requires a known positive max_steps')
        boundary = math.ceil(self.fraction * state.max_steps)
        if boundary >= state.max_steps:
            raise ValueError('Too few training steps to include a Circle phase')
        mode = 'original' if state.global_step < boundary else 'none'
        config = self.model.config
        config.AGE_mode = mode
        config.rope_initial_fraction = self.fraction
        config.rope_switch_step = boundary
        config.rope_schedule_total_steps = state.max_steps
        if mode != self.last_mode and state.is_world_process_zero:
            print(f'[ROPE CURRICULUM] completed_updates={state.global_step} '
                  f'switch_after={boundary}/{state.max_steps} mode={mode} '
                  '(original=all 1D RoPE; none=all Circle)', flush=True)
        self.last_mode = mode

    def on_train_begin(self, args, state, control, **kwargs):
        self._apply(state)

    def on_step_begin(self, args, state, control, **kwargs):
        # One call per optimizer update; accumulated microbatches share the mode.
        self._apply(state)

    def on_train_end(self, args, state, control, **kwargs):
        if state.global_step < state.max_steps:
            raise ValueError('Step curriculum stopped before its planned total steps')
        self._apply(state)

class SuppressSaveBeforeStepCallback(TrainerCallback):
    """Prevent checkpoint writes until global_step is greater than start_step."""

    def __init__(self, start_step=0):
        self.start_step = int(start_step or 0)
        self._printed = False

    def _suppress_if_needed(self, state, control):
        if self.start_step <= 0 or state.global_step > self.start_step:
            return control
        if control.should_save and state.is_local_process_zero and not self._printed:
            print(
                f"[early-stop-warmup] suppress checkpoint save at step={state.global_step}; "
                f"best-checkpoint logic starts after step>{self.start_step}",
                flush=True,
            )
            self._printed = True
        control.should_save = False
        return control

    def on_step_end(self, args, state, control, **kwargs):
        return self._suppress_if_needed(state, control)

    def on_epoch_end(self, args, state, control, **kwargs):
        return self._suppress_if_needed(state, control)

class DelayedEarlyStoppingCallback(EarlyStoppingCallback):
    """Run EarlyStoppingCallback only after global_step is greater than start_step."""

    def __init__(self, early_stopping_patience=1, early_stopping_threshold=0.0, start_step=0):
        super().__init__(
            early_stopping_patience=early_stopping_patience,
            early_stopping_threshold=early_stopping_threshold,
        )
        self.start_step = int(start_step or 0)
        self._printed = False

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if self.start_step > 0 and state.global_step <= self.start_step:
            self.early_stopping_patience_counter = 0
            control.should_training_stop = False
            if state.is_local_process_zero and not self._printed:
                print(
                    f"[early-stop-warmup] ignore validation metrics at step={state.global_step}; "
                    f"early stopping starts after step>{self.start_step}",
                    flush=True,
                )
                self._printed = True
            return control
        return super().on_evaluate(args, state, control, metrics=metrics, **kwargs)
