"""Header recognition and optional truncation; no table partitioning."""
import re

def truncate_tpe_table(input_ids, positions, orders, prefix_length, budget):
    """Trim the table tail and densely remap retained positions/order permutations."""
    if len(input_ids) <= budget:
        return False
    if budget <= prefix_length:
        raise ValueError('Instruction/question and answer leave no room for table tokens')
    del input_ids[budget:]
    for channel in positions + orders:
        del channel[budget:]
        ranks = {value: i for i, value in enumerate(sorted(set(channel)))}
        channel[:] = [ranks[value] for value in channel]
    return True

def normalize_table_cell(value):
    """将空单元统一成 None 字符串，便于后续构造自解释表头。"""
    text = str(value).strip()
    return text if text else 'None'

def is_number_like(value):
    """粗略判断一个单元是否更像数值型表体，而不是表头层。"""
    text = str(value).strip()
    if not text or text in {"-", "--", "None"}:
        return False
    return bool(re.fullmatch(r"[-+]?[$%]?\d[\d,]*(\.\d+)?%?", text))

def token_overlap(left, right):
    """计算两个表头文本的词集合重合度。"""
    left_tokens = set(re.findall(r"[a-z0-9]+", str(left).lower()))
    right_tokens = set(re.findall(r"[a-z0-9]+", str(right).lower()))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / min(len(left_tokens), len(right_tokens))

def is_probable_extra_header_row(row, top_header):
    """判断首部连续行是否像额外表头层。"""
    if len(row) <= 1:
        return False

    first_cell_related = token_overlap(row[0], top_header[0]) >= 0.5
    non_key_cells = row[1:]
    numeric_count = sum(is_number_like(cell) for cell in non_key_cells)
    non_empty_count = sum(normalize_table_cell(cell) != 'None' for cell in non_key_cells)
    repeated_text_count = len(non_key_cells) - len({normalize_table_cell(cell).lower() for cell in non_key_cells})

    if numeric_count > 0:
        return False
    if first_cell_related and non_empty_count > 0:
        return True
    return repeated_text_count > 0 and non_empty_count >= max(1, len(non_key_cells) // 2)

def split_header_and_body_rows(table_array, header_rows=0):
    """拆分多层表头和表体；header_rows 为 0 时自动识别连续表头层。"""
    if not table_array:
        return [], []

    if header_rows and header_rows > 0:
        header_count = min(max(1, int(header_rows)), len(table_array))
        return table_array[:header_count], table_array[header_count:]

    header_count = 1
    max_auto_header_rows = min(len(table_array), 4)
    for row in table_array[1:max_auto_header_rows]:
        if is_probable_extra_header_row(row, table_array[0]):
            header_count += 1
        else:
            break

    return table_array[:header_count], table_array[header_count:]
