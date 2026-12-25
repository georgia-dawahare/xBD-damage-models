"""Check the clean table and prepared image loader on HPC."""
import argparse
import pandas as pd
import torch
from data.dataset import XBDataset
from data.config import FULL_CORE_COLUMNS, LABELS
from data.splits import roles
from data.tables import check_tables

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args()
    full, table=check_tables(a.root)
    assert set(FULL_CORE_COLUMNS).issubset(full.columns) and table.building_id.is_unique
    assert table.loc[table.usable_for_training,'damage'].isin(LABELS).all()
    assert table.groupby('scene_id').split.nunique().max()==1
    for peril in table.peril_type.unique():
        r=roles(table,peril)
        assert not table.loc[r.isin(['train','validation']),'peril_type'].eq(peril).any()
    for split in sorted(table.split.unique()):
        if not (table.split.eq(split) & table.usable_for_training).any(): continue
        ds=XBDataset(a.root,split=split,with_meta=True)
        for i in range(min(len(ds),8)):
            before,after,y,meta=ds[i]
            assert meta['building_id']==ds.frame.iloc[i].building_id
            assert before.shape==after.shape==(3,ds.size,ds.size)
            assert torch.isfinite(before).all() and torch.isfinite(after).all()
            assert 0<=before.min() and before.max()<=1 and 0<=after.min() and after.max()<=1 and 0<=y<=3
        print(split,len(ds),'OK')
    print('SMOKE_OK')

if __name__=='__main__':main()
