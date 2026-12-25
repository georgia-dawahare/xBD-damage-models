"""Common selection rules; both table views use the same assignments."""
from .config import SEED
def roles(frame, held_out_peril=None):
    result = frame['split'].copy()
    if held_out_peril:
        if held_out_peril not in set(frame.peril_type):
            raise ValueError(f'Peril absent from data: {held_out_peril}')
        result.loc[frame.split == 'test'] = 'in_domain_test'
        result.loc[frame.peril_type == held_out_peril] = 'test'
    return result

def select_test(frame, n=500, held_out_peril=None):
    pool = frame.loc[(roles(frame, held_out_peril) == 'test') & frame.usable_for_training].sort_values('building_id')
    if pool.empty: raise ValueError('No buildings in requested test group.')
    if n <= 0: raise ValueError('n must be positive.')
    return pool.sample(min(n,len(pool)), random_state=SEED).sort_values('building_id')
