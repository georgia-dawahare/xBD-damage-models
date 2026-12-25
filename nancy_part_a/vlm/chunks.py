"""Which buildings the VLM scores, and how they are cut into chunks.

Reads the slim table only; nothing in data/ is changed or needed beyond its output.
"""
import math


def eval_buildings(frame, split='test'):
    """Every usable building of one split, in building_id order.

    building_id is a hash, so this order mixes disasters and damage levels; any
    chunk of consecutive rows is a random-looking slice of the whole split.
    Un-classified buildings are excluded: there is no known answer to score.
    """
    pool = frame.loc[frame.split.eq(split) & frame.usable_for_training]
    if pool.empty: raise ValueError(f'No usable buildings in split: {split}')
    return pool.sort_values('building_id').reset_index(drop=True)


def chunk_count(n_buildings, chunk_size):
    if chunk_size <= 0: raise ValueError('chunk_size must be positive.')
    return math.ceil(n_buildings / chunk_size)


def chunk_rows(buildings, index, chunk_size):
    """Chunk k = rows k*chunk_size ... (k+1)*chunk_size - 1 of eval_buildings()."""
    total = chunk_count(len(buildings), chunk_size)
    if not 0 <= index < total:
        raise ValueError(f'Chunk {index} does not exist: valid chunks are 0..{total - 1}.')
    return buildings.iloc[index * chunk_size:(index + 1) * chunk_size]
