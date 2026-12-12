"""Exact traversal helpers mirrored from the legacy serializer; parity-tested."""

def next_power_of_two(value):
    """Return the smallest power of two that is greater than or equal to value."""
    if value <= 1:
        return 1
    return 1 << (int(value) - 1).bit_length()


def hilbert_d2xy(size, distance):
    """Convert a Hilbert curve distance to x/y coordinates for a power-of-two square."""
    x = 0
    y = 0
    step = 1
    t = int(distance)

    while step < size:
        rx = 1 & (t // 2)
        ry = 1 & (t ^ rx)
        if ry == 0:
            if rx == 1:
                x = step - 1 - x
                y = step - 1 - y
            x, y = y, x
        x += step * rx
        y += step * ry
        t //= 4
        step *= 2

    return x, y


def iter_hilbert_coordinates(height, width):
    """Yield rectangular coordinates by filtering a covering Hilbert square."""
    size = next_power_of_two(max(height, width))
    for distance in range(size * size):
        x, y = hilbert_d2xy(size, distance)
        if y < height and x < width:
            yield y, x


def iter_spiral_coordinates(height, width):
    """Yield rectangular coordinates in clockwise spiral order from the top-left corner."""
    top = 0
    bottom = height - 1
    left = 0
    right = width - 1

    while top <= bottom and left <= right:
        for j in range(left, right + 1):
            yield top, j
        for i in range(top + 1, bottom + 1):
            yield i, right
        if top < bottom:
            for j in range(right - 1, left - 1, -1):
                yield bottom, j
        if left < right:
            for i in range(bottom - 1, top, -1):
                yield i, left
        top += 1
        bottom -= 1
        left += 1
        right -= 1


def iter_table_coordinates(height, width, table_read_mode):
    """Yield encoded-table coordinates in the requested traversal order."""
    if table_read_mode in {"2d", "row", "adaptive"}:
        for i in range(height):
            for j in range(width):
                yield i, j
        return

    if table_read_mode == "column":
        for j in range(width):
            for i in range(height):
                yield i, j
        return

    if table_read_mode == "snake":
        for i in range(height):
            # encode_and_insert_separators inserts one separator row after every
            # logical table row, so encoded rows 0/1 belong to logical row 0,
            # encoded rows 2/3 belong to logical row 1, and so on.
            logical_row = i // 2
            columns = range(width) if logical_row % 2 == 0 else range(width - 1, -1, -1)
            for j in columns:
                yield i, j
        return

    if table_read_mode == "hilbert":
        yield from iter_hilbert_coordinates(height, width)
        return

    if table_read_mode == "spiral":
        yield from iter_spiral_coordinates(height, width)
        return

    raise ValueError(f"Unsupported table_read_mode={table_read_mode}")
