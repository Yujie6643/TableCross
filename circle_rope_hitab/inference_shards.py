"""Partition and validate independent inference workers without collectives."""


def shard_indices(total, rank, workers):
    if workers < 1 or not 0 <= rank < workers:
        raise ValueError('Invalid worker count/rank')
    return range(rank, total, workers)


def merge_shards(shards, total):
    merged = {}
    for shard in shards:
        for record in shard:
            index = record.get('index')
            if type(index) is not int or not 0 <= index < total or index in merged:
                raise ValueError(f'Duplicate or invalid inference index: {index}')
            merged[index] = record
    if len(merged) != total:
        raise ValueError(f'Incomplete inference: received {len(merged)} / {total} records')
    return [merged[index] for index in range(total)]
