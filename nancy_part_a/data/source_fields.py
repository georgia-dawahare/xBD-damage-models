"""Keep all discovered fields as columns, without repeated whole-JSON text.

The original JSON files retain the exact source structure. Columns use escaped
JSON-pointer paths, so original names, nesting and coordinate systems are clear.
"""
import json

def uid_of(value):
    if not isinstance(value, dict): return None
    properties = value.get('properties')
    if not isinstance(properties, dict) or properties.get('uid') is None: return None
    return str(properties['uid'])

def is_context(value):
    return isinstance(value,dict) and value.get('properties',{}).get('feature_type') not in (None,'building')

def building_source(doc, uid):
    result = {key:value for key,value in doc.items() if key != 'features'}
    features = doc.get('features')
    if isinstance(features, dict):
        selected = {}
        for kind, records in features.items():
            if isinstance(records, list) and any(uid_of(r) is not None for r in records):
                # The building's own record always comes first, so its fields are always
                # at position 0 (e.g. source_after/features/xy/0/wkt) in every row.
                # Unassigned or context records might be scene-level information. Retain
                # them after it; their columns start at position 1.
                own = [r for r in records if uid_of(r) == uid]
                rest = [r for r in records if uid_of(r) != uid and (uid_of(r) is None or is_context(r))]
                selected[kind] = own + rest
            else:
                selected[kind] = records
        result['features'] = selected
    elif 'features' in doc:
        result['features'] = features
    return result

def flatten(value, prefix, result):
    if isinstance(value, dict) and value:
        for key,item in value.items():
            escaped = str(key).replace('~','~0').replace('/','~1')
            flatten(item, prefix+'/'+escaped, result)
    elif isinstance(value, list) and value:
        for index,item in enumerate(value): flatten(item,prefix+'/'+str(index),result)
    elif isinstance(value,(dict,list)):
        result[prefix] = json.dumps(value,ensure_ascii=False,sort_keys=True)
    else:
        result[prefix] = value

def source_columns(before_doc, after_doc, uid):
    result = {}
    for when,doc in [('before',before_doc),('after',after_doc)]:
        scoped = building_source(doc,uid)
        flatten(scoped,f'source_{when}',result)
    check_own_record_first(before_doc, after_doc, uid, result)
    return result

def check_own_record_first(before_doc, after_doc, uid, columns):
    """Stop if a building's own record is not at position 0 in its columns."""
    for when,doc in [('before',before_doc),('after',after_doc)]:
        features = doc.get('features')
        if not isinstance(features, dict): continue
        for kind, records in features.items():
            if isinstance(records, list) and any(uid_of(r) == uid for r in records):
                key = f'source_{when}/features/{kind}/0/properties/uid'
                if str(columns.get(key)) != uid:
                    raise RuntimeError(f'Building {uid}: own {when} {kind} record is not at position 0.')

def extra_record_columns(columns):
    """Columns from records other than the building's own (position 1 or later)."""
    return sorted(c for c in columns
                  if c.startswith(('source_before/features/','source_after/features/'))
                  and c.split('/')[3:4] and c.split('/')[3].isdigit() and c.split('/')[3] != '0')

def normalize_source_columns(frame):
    """Keep scalar types where consistent; preserve mixed types as JSON text."""
    encodings = {}
    for column in frame.columns:
        if not column.startswith(('source_before/','source_after/')): continue
        values = frame[column].dropna()
        kinds = {type(v) for v in values}
        if kinds and not kinds.issubset({int,float}) and len(kinds)>1:
            frame[column] = frame[column].map(
                lambda v: None if v is None or (isinstance(v,float) and v != v)
                else json.dumps(v,ensure_ascii=False,sort_keys=True))
            encodings[column] = 'JSON text because source types vary between rows'
    return encodings
