"""One raster stream with optional column-aligned elevated header ring."""
from .geometry import axis_position, cell_position, header_position, validate_geometry, validate_header_geometry
from .table_structure import split_header_and_body_rows
from .geometry import spaced_circle_radius, github_grid_angles
import math
from .layer_schedule import TPE_MODES


def append_encoded_table(table, tokenizer, input_ids, px, py, tx, ty,
                         start_position, data_args=None, cell_metadata=None):
    from .data import encode_and_insert_separators, is_rectangular_table
    if getattr(data_args, 'circle_table_layout', '') == 'sequence':
        # Exact existing segment tokenization, natural grid metadata, ordinary positions.
        encoded = encode_and_insert_separators(table, tokenizer)
        current = start_position
        coords = []
        from .table_traversal import iter_table_coordinates
        order=getattr(data_args,'tda_serialization','row')
        for i,j in iter_table_coordinates(len(encoded),len(encoded[0]),order):
            tokens=encoded[i][j]
            cell = i % 2 == 0 and j % 2 == 0 and j < len(encoded[0]) - 1
            if cell_metadata is not None:
                cell_metadata.extend([(i // 2, j // 2) if cell else (-1, -1)] * len(tokens))
            positions = list(range(current + 1, current + 1 + len(tokens)))
            input_ids.extend(tokens); px.extend(positions); py.extend(positions)
            tx.extend(range(len(tx), len(tx) + len(tokens)))
            ty.extend(range(len(ty), len(ty) + len(tokens)))
            coords.extend([[float(p)] * 3 for p in positions])
            current += len(tokens)
        return current + 1, coords
    beta = float(getattr(data_args, 'circle_beta', 0.5))
    radius = float(getattr(data_args, 'circle_radius', 32.0))
    step = float(getattr(data_args, 'circle_token_step', 0.01))
    version = getattr(data_args, 'circle_rope_version', 1)
    if version == 2:
        step = 1.0
    validate_geometry(beta, radius, step)
    header_rho = getattr(data_args, 'circle_header_rho', None)
    header_rho = None if header_rho is None else float(header_rho)
    header_height = float(getattr(data_args, 'circle_header_height', 16.0))
    validate_header_geometry(header_rho, header_height)
    header_count = int(getattr(data_args, 'table_header_rows', 0))
    headers, body = split_header_and_body_rows(table, header_count)
    layout = getattr(data_args, 'circle_table_layout', 'body_ring')
    if layout not in ('body_ring', 'all_table_ring', 'residual_ring', 'spherical_table_rope'):
        raise ValueError('circle_table_layout must be body_ring or all_table_ring')
    if layout == 'all_table_ring':
        if (header_rho is not None or getattr(data_args, 'circle_header_rho_ratio', None) is not None
                or getattr(data_args, 'circle_distribution', 'column') != 'column'):
            raise ValueError('all_table_ring requires column distribution and no separate header rho')
        # Header rows participate in the same angular row sequence as body rows.
        headers, body = [], table
    rows, columns = len(body), len(table[0])
    distribution = getattr(data_args, 'circle_distribution', 'column')
    if distribution not in ('column', 'github_grid'):
        raise ValueError('circle_distribution must be column or github_grid')
    grid_angles = github_grid_angles(rows, columns, float(getattr(data_args, 'circle_spatial_alpha', .5))) \
        if distribution == 'github_grid' else None
    radius_mode = getattr(data_args, 'circle_radius_mode', 'adaptive')
    if radius_mode not in ('adaptive', 'fixed'):
        raise ValueError('circle_radius_mode must be adaptive or fixed')
    if layout not in ('residual_ring', 'spherical_table_rope') and version >= 2 and radius_mode == 'adaptive':
        radius = spaced_circle_radius(rows, columns, beta, radius,
                                      float(getattr(data_args, 'circle_min_distance', 1.0)))
    rho_ratio = getattr(data_args, 'circle_header_rho_ratio', None)
    if rho_ratio is not None:
        if header_rho is not None:
            raise ValueError('Set either header rho or rho ratio, not both')
        validate_header_geometry(float(rho_ratio), header_height)
        header_rho = float(rho_ratio) * radius
    header_token_counts = [0] * columns
    coords = []
    use_grid = getattr(data_args, 'AGE_mode', 'none') in TPE_MODES
    current = start_position
    # One complete table maps to one ring using original row/column identities.
    anchor = start_position + 1

    def append(tokens, positions):
        nonlocal current
        input_ids.extend(tokens)
        coords.extend(positions)
        sequential = list(range(current + 1, current + 1 + len(tokens)))
        px.extend(sequential)
        py.extend(sequential)
        tx.extend(range(len(tx), len(tx) + len(tokens)))
        ty.extend(range(len(ty), len(ty) + len(tokens)))
        current += len(tokens)

    encoded = encode_and_insert_separators(table, tokenizer)
    if not is_rectangular_table(encoded):
        return None, []
    if use_grid:
        from .tpe import table_token_orders
        tpe_orders = table_token_orders(encoded, start_position + 1)
    for i, encoded_row in enumerate(encoded):
        for j, tokens in enumerate(encoded_row):
            logical_row, logical_col = i // 2, j // 2
            # Synthetic row/column separators remain text-axis tokens.
            is_cell = i % 2 == 0 and j % 2 == 0 and j < len(encoded_row) - 1
            is_body_cell = is_cell and logical_row >= len(headers)
            if cell_metadata is not None:
                cell_metadata.extend([(logical_row, logical_col) if is_cell else (-1, -1)] * len(tokens))
            if layout == 'spherical_table_rope':
                from .spherical import cell_position as sphere_cell, parameters
                if is_cell:
                    positions = [sphere_cell(logical_row, logical_col, len(table), columns,
                                             data_args, k, len(tokens)) for k in range(len(tokens))]
                else:
                    positions = [[parameters(data_args)['text_scale'] * (current + 1 + k)] * 4 for k in range(len(tokens))]
            elif layout == 'residual_ring':
                # [original token index, unit structural offset XYZ]. Headers
                # use the column center; body rows use the column's small arc.
                if is_body_cell:
                    offset = cell_position(logical_row - len(headers), logical_col,
                                           rows, columns, 0, beta, 1.0)
                elif is_cell:
                    offset = cell_position(0, logical_col, 1, columns, 0, beta, 1.0)
                else:
                    offset = [0.0, 0.0, 0.0]
                positions = [[float(current + 1 + k), *offset] for k in range(len(tokens))]
            elif layout == 'all_table_ring':
                # A separator belongs to the cell immediately above/left; row
                # terminators belong to the last column. No table token is axial.
                r, c = min(logical_row, rows - 1), min(logical_col, columns - 1)
                positions = [cell_position(r, c, rows, columns, anchor, beta, radius,
                                           k if version == 2 else step * k / max(1, len(tokens) - 1))
                             for k in range(len(tokens))]
            elif is_body_cell:
                r = logical_row - len(headers)
                c = logical_col
                positions = [cell_position(r, c, rows, columns, anchor, beta, radius,
                                           k if version == 2 else step * k / max(1, len(tokens) - 1),
                                           theta=grid_angles[r * columns + c] if grid_angles is not None else None)
                             for k in range(len(tokens))]
            elif is_cell and header_rho is not None:
                # All header levels of a column share its center angle. Preserve
                # token order by tiny normal offsets, continued across levels.
                offset = header_token_counts[logical_col]
                positions = [header_position(logical_col, columns, anchor, header_rho,
                                             header_height, (math.sqrt(3) if version == 2 else step) * (offset + k))
                             for k in range(len(tokens))]
                header_token_counts[logical_col] += len(tokens)
            else:
                positions = [axis_position(t) for t in range(current + 1, current + 1 + len(tokens))]
            if use_grid:
                grid = tpe_orders[len(coords):len(coords)+len(tokens)]
                positions = [p + rc for p, rc in zip(positions, grid)]
            append(tokens, positions)
    return current, coords
