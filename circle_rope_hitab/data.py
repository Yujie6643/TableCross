# Dataset/tokenization rules extracted from src/sft_minicpm_block_textmeta.py.
# Only traversal/position construction differs; no baseline model is imported.
import copy
import io
import json
import logging
import os
import random
import re
from typing import Dict, Optional
import numpy as np
import torch
from torch.utils.data import Dataset

from .geometry import axis_position
from .raster import append_encoded_table
from .layer_schedule import TPE_MODES
IGNORE_INDEX = -100
tok_example_count = 0
PROMPT_DICT = {
    "prompt_input": (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Question:\n{question}\n\n### Input:\n{input_seg}\n\n### Response:"
    ),
    "prompt_no_input": (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response:"
    ),
}

def _make_r_io_base(f, mode: str):
    """如果传入的是文件路径，则打开文件；如果已经是文件对象，则直接复用。"""
    if not isinstance(f, io.IOBase):
        f = open(f, mode=mode)
    return f

def jload(f, mode='r'):
    """读取 JSON 文件并返回 Python 对象。"""
    f = _make_r_io_base(f, mode)
    jdict = json.load(f)
    f.close()
    return jdict

def encode_and_insert_separators(table_array, tokenizer):
    """将二维表格编码为 token，并在行列之间插入特殊分隔 token。"""
    separator_col = [1425]
    separator_row = [48017]
    separator_row_end = [3]
    separator_col_end = [4]
    if getattr(tokenizer, 'ss2d_native_separators', False):
        separator_col = encode_no_warning(tokenizer, ' | ')
        separator_row = encode_no_warning(tokenizer, ' [SEP] ')
        separator_row_end = encode_no_warning(tokenizer, '\n')
        separator_col_end = encode_no_warning(tokenizer, ' [END] ')
    new_table = []
    for (k, row) in enumerate(table_array):
        (new_row, new_separator) = ([], [])
        for col in row:
            encoded_col = encode_no_warning(tokenizer, str(col))
            new_row.append(encoded_col)
            new_row.append(separator_col)
            new_separator.append(separator_col_end if k == len(table_array) - 1 else separator_row)
            new_separator.append(separator_col)
        new_row.append(separator_row_end)
        new_separator.append(separator_row_end)
        new_table.append(new_row)
        new_table.append(new_separator)
    return new_table

def encode_no_warning(tokenizer, text):
    """等价于 tokenizer.encode(...)，但关闭 max-length 警告日志。"""
    return tokenizer(text, add_special_tokens=False, return_attention_mask=False, return_token_type_ids=False, verbose=False)['input_ids']

def parse_table_text(table_data):
    """将 [TAB] 后的文本表格解析为二维数组。"""
    if 'col:' in table_data and 'row 1:' in table_data:
        (headers_part, rows_part) = table_data.split(' row 1:', 1)
        headers = headers_part.strip('col: ').split(' | ')
        headers = [header.strip(' |') if header.strip(' |') else 'None' for header in headers]
        rows_part = 'row 1:' + rows_part
        rows = rows_part.split(' [SEP]')
        data_rows = []
        for row in rows:
            if row:
                parts = row.strip().split(' | ')[1:]
                cleaned_parts = [part.strip(' |') if part.strip(' |') else 'None' for part in parts]
                data_rows.append(cleaned_parts)
        return [headers] + data_rows
    if 'col:' in table_data and 'row 1:' not in table_data:
        rows = table_data.split(' [SEP] ')
        headers = rows[0].split(' | ') if rows[0].endswith('|') else (rows[0] + ' |').split(' | ')
        headers = [header.strip(' |') if header.strip(' |') else 'None' for header in headers][1:]
        data_rows = []
        for row in rows[1:]:
            if row:
                parts = row.strip('').split(' | ')
                cleaned_parts = [part.strip(' |') if part.strip(' |') else 'None' for part in parts]
                data_rows.append(cleaned_parts)
        return [headers] + data_rows
    rows = table_data.split(' [SEP] ')
    headers = rows[0].split(' | ') if rows[0].endswith('|') else (rows[0] + ' |').split(' | ')
    headers = [header.strip(' |') if header.strip(' |') else 'None' for header in headers]
    data_rows = []
    for row in rows[1:]:
        if row:
            parts = row.strip('').split(' | ')
            cleaned_parts = [part.strip(' |') if part.strip(' |') else 'None' for part in parts]
            data_rows.append(cleaned_parts)
    return [headers] + data_rows

def is_rectangular_table(table_array):
    """检查二维表每行列数是否一致。"""
    if not table_array:
        return False
    expected_columns = len(table_array[0])
    return all((len(row) == expected_columns for row in table_array))

class SupervisedDataset(Dataset):
    """保留原始样本处理规则，构造栅格 token、监督标签和浮点 XYZ 坐标。"""

    def __init__(self, data_path: str, tokenizer, data_args=None, sample_seed: Optional[int]=None):
        super(SupervisedDataset, self).__init__()
        tokenizer.ss2d_native_separators = getattr(data_args, 'ss2d_native_separators', False)
        logging.warning('Loading data...')
        list_data_dict = jload(data_path)
        train_sample_size = getattr(data_args, 'train_sample_size', None)
        if train_sample_size is not None:
            train_sample_size = int(train_sample_size)
            if train_sample_size <= 0:
                raise ValueError('train_sample_size must be greater than 0 when provided.')
            original_size = len(list_data_dict)
            if train_sample_size < original_size:
                sample_seed = int(os.environ['TRAIN_SAMPLE_SEED']) if os.environ.get('TRAIN_SAMPLE_SEED') else sample_seed
                rng = random.Random(sample_seed)
                sampled_indices = rng.sample(range(original_size), train_sample_size)
                list_data_dict = [list_data_dict[idx] for idx in sampled_indices]
                logging.warning('Randomly sampled training data | original_size=%d sampled_size=%d seed=%s', original_size, train_sample_size, sample_seed)
            else:
                logging.warning('train_sample_size=%d >= dataset_size=%d, using the full dataset.', train_sample_size, original_size)
        print(len(list_data_dict))
        logging.warning('Whole-table raster preprocessing (no blocks)')
        global tok_example_count
        from .spherical import enabled, validate, validate_table, parameters, log_metadata
        spherical = enabled(data_args)
        sequence = getattr(data_args, 'circle_table_layout', '') == 'sequence'
        mrope = getattr(data_args,'table_mrope_enabled',False)
        if mrope:
            from .table_mrope import position_ids as mrope_positions
        # Reuse cell metadata and aligned truncation; no SS2D model is enabled.
        ss2d = getattr(data_args,'ss2d_enabled',False) or mrope or getattr(data_args,'ss2d_truncate',False) or getattr(data_args,'prefix_lm_mode','none') != 'none'
        if ss2d and getattr(data_args, 'ss2d_truncate', False) and getattr(data_args, 'AGE_mode', 'original') != 'original':
            raise ValueError('SS2D context truncation requires AGE_mode=original')
        if ss2d:
            from .table_ss2d import validate as validate_ss2d
            validate_ss2d(data_args)
        tda = getattr(data_args,'table_decomposed_attention',False)
        if tda:
            from .table_attention import validate as validate_tda
            validate_tda(data_args)
        if getattr(data_args, 'spdr_enabled', False):
            from .spdr import validate as validate_spdr
            validate_spdr(data_args)
        if spherical:
            validate(data_args)
        metadata_all = []
        input_ids_all = []
        labels_all = []
        position_ids_all = []
        problematic_indices = []
        skipped_details = []
        max_encoded_length = 0
        skipped_non_rect_table = 0
        skipped_non_rect_new_table = 0
        skipped_too_long = 0
        skipped_exception = 0
        for (idx, example) in enumerate(list_data_dict):
            try:
                tok_example_count += 1
                if tok_example_count % 2560 == 0:
                    logging.warning(f'tok_example_count: {tok_example_count}')
                (prompt_input, prompt_no_input) = (PROMPT_DICT['prompt_input'], PROMPT_DICT['prompt_no_input'])
                source = prompt_input.format_map(example) if example.get('input_seg', '') != '' else prompt_no_input.format_map(example)
                target = f"{example['output']}"
                parts = re.split('(\\[TAB\\] )|(\\n\\n### Response)', source)
                parts = [part for part in parts if part is not None]
                part1 = parts[0] + parts[1]
                table_data = parts[2]
                part3 = parts[3] + parts[4]
                # Split the table first, then move the question into the suffix.
                # Including it in table_data would silently discard it when the
                # parsed table is replaced by table_array during serialization.
                prompt_order = getattr(data_args, 'tda_prompt_order', 'question_first')
                if prompt_order == 'table_first':
                    prefix = prompt_input.split('### Question:', 1)[0].format_map(example)
                    caption, marker, _ = example['input_seg'].partition('[TAB] ')
                    if not marker:
                        raise ValueError('table_first requires a [TAB] table marker')
                    part1 = prefix + '### Input:\n' + caption + marker
                    part3 = '\n\n### Question:\n' + example['question'] + '\n\n### Response:'
                elif prompt_order != 'question_first':
                    raise ValueError(f'Unknown tda_prompt_order: {prompt_order}')
                table_array = example.get('table_array') or parse_table_text(table_data)
                if sequence:
                    from .spdr import validate_table_input
                    validate_table_input(table_array,source)
                if spherical:
                    validate_table(table_array, source)
                if not is_rectangular_table(table_array):
                    skipped_non_rect_table += 1
                    problematic_indices.append(idx)
                    logging.warning(f'Skip non-rectangular table_array at index {idx}')
                    skipped_details.append({'index': idx, 'reason': 'non_rectangular_table'})
                    continue
                input_ids = [tokenizer.bos_token_id] + encode_no_warning(tokenizer, part1)
                l_part1 = len(input_ids)
                tx = list(range(l_part1))
                ty = list(range(l_part1))
                px = list(range(l_part1))
                py = list(range(l_part1))
                cell_metadata = []
                (k_part3_start, circle_positions) = append_encoded_table(table_array, tokenizer, input_ids, px, py, tx, ty, l_part1 - 1, data_args=data_args, cell_metadata=cell_metadata if (spherical or sequence or ss2d) else None)
                if k_part3_start is None:
                    skipped_non_rect_new_table += 1
                    problematic_indices.append(idx)
                    logging.warning(f'Skip non-rectangular encoded table at index {idx}')
                    skipped_details.append({'index': idx, 'reason': 'non_rectangular_encoded_table'})
                    continue
                part3_target = part3 + target
                part3_target_en = encode_no_warning(tokenizer, part3_target) + [tokenizer.eos_token_id]
                if example.get('comparison_truncate_table', False):
                    from .table_structure import truncate_tpe_table
                    orders = [tx, ty]
                    if truncate_tpe_table(input_ids, [px, py], orders, l_part1, tokenizer.model_max_length - len(part3_target_en)):
                        k_part3_start = max(max(px), max(py)) + 1
                input_ids.extend(part3_target_en)
                tx_count = len(tx)
                ty_count = len(ty)
                assert tx_count == ty_count
                tx.extend(list(range(tx_count, tx_count + len(part3_target_en))))
                ty.extend(list(range(ty_count, ty_count + len(part3_target_en))))
                if (getattr(data_args, 'circle_rope_version', 1) >= 2
                        and getattr(data_args, 'circle_table_layout', 'body_ring') not in ('residual_ring', 'spherical_table_rope', 'sequence')):
                    # Continue text beyond the largest retained geometric coordinate.
                    retained = circle_positions[:len(input_ids) - l_part1 - len(part3_target_en)]
                    reference_step = getattr(data_args, 'circle_suffix_reference_step', None)
                    if reference_step is not None:
                        # Keep answer/text coordinates identical to the .01 baseline
                        # while changing only body token offsets in controlled ablations.
                        reference_args = copy.copy(data_args)
                        reference_args.circle_token_step = reference_step
                        _, reference_positions = append_encoded_table(
                            table_array, tokenizer, [], [], [], [], [], l_part1 - 1,
                            data_args=reference_args)
                        retained = reference_positions[:len(retained)]
                    if getattr(data_args, 'AGE_mode', 'none') == 'grid_2d':
                        retained = [p[3:] for p in retained]
                    k_part3_start = max(float(l_part1 - 1), max((max(p) for p in retained), default=0.0)) + 1.0
                k_part3_end = k_part3_start + len(part3_target_en)
                suffix_positions = [k_part3_start + k for k in range(len(part3_target_en))]
                px.extend(suffix_positions)
                py.extend(suffix_positions)
                target_en = encode_no_warning(tokenizer, target) + [tokenizer.eos_token_id]
                target_len = len(target_en)
                labels = copy.deepcopy(input_ids)
                labels[:-target_len] = [IGNORE_INDEX] * (len(input_ids) - target_len)
                max_encoded_length = max(max_encoded_length, len(input_ids))
                if len(input_ids) > tokenizer.model_max_length and not (ss2d and getattr(data_args, 'ss2d_truncate', False)):
                    skipped_details.append({'index': idx, 'reason': 'too_long', 'tokens': len(input_ids)})
                    skipped_too_long += 1
                    problematic_indices.append(idx)
                    continue
                pi = [axis_position(i) for i in range(l_part1)] + circle_positions[:len(input_ids) - l_part1 - len(part3_target_en)] + [axis_position(i) for i in suffix_positions]
                if getattr(data_args, 'circle_table_layout', 'body_ring') == 'residual_ring':
                    pi = [[float(i), 0., 0., 0.] if len(p) == 3 else [float(i), *p[1:]]
                          for i, p in enumerate(pi)]
                if getattr(data_args, 'AGE_mode', 'none') in TPE_MODES:
                    pi = [p + p[:2] if len(p) == 3 else p for p in pi]
                    # Densify retained traversal ranks after optional table truncation.
                    table_end = len(pi) - len(part3_target_en)
                    for axis in (3, 4):
                        ranks = {value: rank for rank, value in enumerate(sorted(p[axis] for p in pi[:table_end]))}
                        for p in pi[:table_end]:
                            p[axis] = ranks[p[axis]]
                        for offset, p in enumerate(pi[table_end:]):
                            p[axis] = table_end + offset
                if spherical:
                    table_length = len(input_ids) - l_part1 - len(part3_target_en)
                    mapping = [(-1, -1)] * l_part1 + cell_metadata[:table_length] + [(-1, -1)] * len(part3_target_en)
                    scale = parameters(data_args)['text_scale']
                    pi = [p if mapping[i][0] >= 0 else [scale * i] * 4 for i, p in enumerate(pi)]
                    metadata_all.append(dict(table_mask=torch.tensor([r >= 0 for r,c in mapping]),
                        row_ids=torch.tensor([r for r,c in mapping]), col_ids=torch.tensor([c for r,c in mapping]),
                        num_rows=torch.tensor(len(table_array)), num_cols=torch.tensor(len(table_array[0]))))
                if sequence or ss2d:
                    table_length = len(input_ids) - l_part1 - len(part3_target_en)
                    mapping = [(-1,-1)] * l_part1 + cell_metadata[:table_length] + [(-1,-1)] * len(part3_target_en)
                    cols = len(table_array[0])
                    valid = torch.tensor([r >= 0 for r,c in mapping])
                    order = torch.tensor([r*cols+c if r >= 0 else -1 for r,c in mapping])
                    metadata_all.append(dict(cell_valid=valid,cell_id=order.clone(),cell_order_id=order,
                        row_id=torch.tensor([r for r,c in mapping]), col_id=torch.tensor([c for r,c in mapping]),
                        table_id=torch.where(valid,0,-1)))
                    if getattr(data_args,'tda_serialization','row')!='row':
                        from .table_traversal import iter_table_coordinates
                        cells=[(i//2,j//2) for i,j in iter_table_coordinates(len(table_array)*2,cols*2+1,data_args.tda_serialization)
                               if i%2==0 and j%2==0 and j<cols*2]
                        ranks={cell:index for index,cell in enumerate(cells)}
                        metadata_all[-1]['cell_order_id']=torch.tensor([ranks.get(cell,-1) for cell in mapping])
                    if tda:
                        from .table_attention import add_metadata
                        add_metadata(metadata_all[-1],mapping,table_array,l_part1,data_args,example)
                    if ss2d:
                        if example.get('comparison_truncate_table',False) or example.get('masked_cell_prediction',False):
                            raise ValueError('SS2D requires complete observed tables, not truncated/masked-cell targets')
                        metadata_all[-1].update(ss2d_rows=torch.tensor(len(table_array)),ss2d_cols=torch.tensor(cols))
                    if sequence:
                        pi = [[float(i)]*3 for i in range(len(input_ids))]
                if ss2d and getattr(data_args, 'ss2d_truncate', False):
                    from .llama32_context import truncate_example
                    input_ids, labels, pi, metadata_all[-1] = truncate_example(
                        input_ids, labels, pi, metadata_all[-1], l_part1,
                        len(part3_target_en), target_len, tokenizer.model_max_length)
                if mrope:
                    pi = mrope_positions(metadata_all[-1], labels)
                input_ids_all.append(torch.tensor(input_ids))
                labels_all.append(torch.tensor(labels))
                position_ids_all.append(torch.tensor(pi, dtype=torch.float32))
            except Exception as e:
                if spherical or sequence or ss2d:
                    raise ValueError(f"Structured preprocessing failed at example {idx}: {e}") from e
                skipped_exception += 1
                problematic_indices.append(idx)
                logging.error(f'Error processing example at index {idx}: {str(e)}')
                skipped_details.append({'index': idx, 'reason': 'exception', 'error': str(e)})
        print(len(input_ids_all))
        logging.warning('Dataset build summary | total=%d kept=%d skipped=%d (too_long=%d, non_rect_table=%d, non_rect_new_table=%d, exception=%d)', len(list_data_dict), len(input_ids_all), skipped_too_long + skipped_non_rect_table + skipped_non_rect_new_table + skipped_exception, skipped_too_long, skipped_non_rect_table, skipped_non_rect_new_table, skipped_exception)
        if any((example.get('comparison_require_full_table', False) or example.get('comparison_truncate_table', False) for example in list_data_dict)) and problematic_indices:
            raise ValueError(f'Matched comparison cannot skip training records: total={len(list_data_dict)} kept={len(input_ids_all)} too_long={skipped_too_long} non_rect_table={skipped_non_rect_table} non_rect_encoded={skipped_non_rect_new_table} exceptions={skipped_exception}; context={tokenizer.model_max_length} max_encoded_length={max_encoded_length}; first failures={skipped_details[:20]}. If only too_long is nonzero, increase --context for all comparison models; otherwise fix the reported parsing/encoding errors.')
        self.spherical_metadata = metadata_all if (spherical or sequence or ss2d) else None
        if spherical:
            log_metadata(metadata_all)
        if sequence:
            logging.warning('[SEQUENCE DATA] examples=%d cell_tokens=%d; natural cell coordinates, original token positions',
                            len(metadata_all),sum(int(x['cell_valid'].sum()) for x in metadata_all))
        self.input_ids = input_ids_all
        self.labels = labels_all
        self.position_ids = position_ids_all

    def __len__(self):
        """返回可用样本数量。"""
        return len(self.input_ids)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        """返回单条样本的模型输入。"""
        return dict(input_ids=self.input_ids[i], labels=self.labels[i], position_ids=self.position_ids[i],
                    **(self.spherical_metadata[i] if self.spherical_metadata is not None else {}))
