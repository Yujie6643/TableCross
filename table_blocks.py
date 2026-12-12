"""Shared self-explaining table grouping, extracted from 2D-TPE."""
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


def serialize_blocks(blocks):
    """Text-only rendering for TableLlama; preserve all local cells and metadata."""
    return "\n\n".join(block["metadata"] + "\n" + "\n".join(
        " | ".join(row) for row in block["block_table"]) for block in blocks)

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


def fuse_multilevel_headers(header_rows):
    """把多层列头融合成 H_i 的完整局部语义。"""
    if not header_rows:
        return []

    headers = []
    width = len(header_rows[0])
    for col_idx in range(width):
        parts = []
        seen = set()
        for row in header_rows:
            part = normalize_table_cell(row[col_idx] if col_idx < len(row) else 'None')
            key = part.lower()
            if part != 'None' and key not in seen:
                parts.append(part)
                seen.add(key)
        headers.append(" / ".join(parts) if parts else 'None')
    return headers


def build_self_explaining_table_blocks(table_array, block_rows, block_cols, header_rows=0, return_count=False):
    """将整表切成若干自解释局部子表；metadata 单独作为普通文本，不进入二维表。"""
    if not table_array:
        return ([], 0) if return_count else []

    block_rows = max(1, int(block_rows))
    block_cols = max(1, int(block_cols))
    header_row_list, body_rows = split_header_and_body_rows(table_array, header_rows)
    headers = fuse_multilevel_headers(header_row_list)
    blocks = []

    if not body_rows:
        # Header-only tables still carry information; do not drop the QA record.
        for col_start in range(0, len(headers), block_cols):
            col_end = min(col_start + block_cols, len(headers))
            header = [f"H{i + 1}={headers[i]}" for i in range(col_start, col_end)]
            header[0] = "[HEADERS] " + header[0]
            blocks.append({"metadata": f"[BLOCK B_1_{col_start // block_cols + 1}][ROWSPAN EMPTY][COLSPAN H{col_start + 1}-H{col_end}]",
                           "block_table": [header]})
        return (blocks, len(blocks)) if return_count else blocks

    for row_start in range(0, len(body_rows), block_rows):
        row_end = min(row_start + block_rows, len(body_rows))
        block_row_id = row_start // block_rows + 1
        for col_start in range(0, len(headers), block_cols):
            col_end = min(col_start + block_cols, len(headers))
            block_col_id = col_start // block_cols + 1
            col_count = col_end - col_start

            metadata = (
                f"[BLOCK B_{block_row_id}_{block_col_id}]"
                f"[ROWSPAN R{row_start + 1}-R{row_end}]"
                f"[COLSPAN H{col_start + 1}-H{col_end}]"
            )
            block_table = []

            header_row = [
                f"[HEADERS] H{col_start + 1}={headers[col_start]}"
            ]
            for col_idx in range(col_start + 1, col_end):
                header_row.append(f"H{col_idx + 1}={headers[col_idx]}")
            block_table.append(header_row)

            for rid, row in enumerate(body_rows[row_start:row_end], start=row_start + 1):
                block_row = []
                for col_idx in range(col_start, col_end):
                    value = row[col_idx] if col_idx < len(row) and str(row[col_idx]).strip() else 'None'
                    prefix = f"[RID={rid}] " if col_idx == col_start else ""
                    block_row.append(f"{prefix}H{col_idx + 1}: {value}")
                block_table.append(block_row)

            blocks.append({
                "metadata": metadata,
                "block_table": block_table,
            })

    return (blocks, len(blocks)) if return_count else blocks


