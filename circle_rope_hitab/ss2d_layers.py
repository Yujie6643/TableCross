"""One-based decoder layer schedules; embedding preserves legacy behavior."""
SCHEDULES=('attention_parallel_first_half','attention_parallel_second_half','attention_parallel_single','attention_parallel_double','attention_parallel_odd','attention_parallel_even','attention_parallel','embedding','all','first_half','second_half','odd','even',
           'quarter_1','quarter_2','quarter_3','quarter_4')


def selected_layers(schedule, depth):
    count_schedule=schedule.removeprefix('attention_parallel_')
    import re
    placement=re.fullmatch(r'(front|middle|back|uniform)_count_([0-9]+)',count_schedule)
    if placement:
        where,value=placement.groups();count=int(value)
        if depth<1 or not 1<=count<=depth:
            raise ValueError(f'Placement count must be between 1 and depth={depth}')
        if where=='front':return tuple(range(count))
        if where=='middle':
            start=(depth-count)//2
            return tuple(range(start,start+count))
        if where=='back':return tuple(range(depth-count,depth))
        if count==1:return ((depth-1)//2,)
        # Rounded linspace over ALL layers, including both endpoints.
        return tuple((i*(depth-1)+(count-1)//2)//(count-1) for i in range(count))
    if count_schedule.startswith('even_count_'):
        value=count_schedule.removeprefix('even_count_')
        if not value.isdigit():raise ValueError('Invalid even SS2D count')
        if depth<1:raise ValueError('Invalid decoder depth')
        count=int(value);pool=list(range(1,depth,2))
        if count>len(pool):raise ValueError(f'Count {count} exceeds {len(pool)} even layers at depth {depth}')
        if count==0:return ()
        # Nested max-distance selection: existing modules never move as count grows.
        chosen=[pool[(len(pool)-1)//2]]
        while len(chosen)<count:
            remaining=[x for x in pool if x not in chosen]
            chosen.append(max(remaining,key=lambda x:(min(abs(x-y) for y in chosen),-x)))
        return tuple(sorted(chosen))
    if schedule not in SCHEDULES:raise ValueError(f'Unknown SS2D injection schedule: {schedule}')
    if depth<1:raise ValueError('Invalid decoder depth')
    if schedule=='embedding':return ()
    if schedule=='attention_parallel_single':return (0,)
    if schedule=='attention_parallel_double':
        if depth<2:raise ValueError('Double-layer injection requires at least two layers')
        return (0,1)
    if schedule.startswith('attention_parallel_'):
        return selected_layers(schedule.removeprefix('attention_parallel_'),depth)
    if schedule in ('all','attention_parallel'):return tuple(range(depth))
    if schedule in ('odd','even'):
        return tuple(range(0 if schedule=='odd' else 1,depth,2))
    if schedule.endswith('half'):
        start,end=(0,depth//2) if schedule=='first_half' else (depth//2,depth)
    else:
        q=int(schedule[-1])-1;start,end=q*depth//4,(q+1)*depth//4
    if start==end:raise ValueError('Selected layer interval is empty')
    return tuple(range(start,end))
