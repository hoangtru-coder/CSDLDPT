"""Merge adjudicated binary labels into a new relevance JSON file."""

import argparse
import csv
import json
from collections import defaultdict
from datetime import date
from pathlib import Path


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('adjudication', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    truth = json.loads((base / 'relevance.json').read_text(encoding='utf-8'))
    gallery = {r['image_id'] for r in read_csv(base / 'gallery_ids.csv')}
    key = {r['pair_id']: (r['query_id'], r['gallery_image_id'])
           for r in read_csv(base / 'visual_pairs_key.csv')}
    labels = defaultdict(dict)
    seen = set()
    for row in read_csv(args.adjudication):
        pair_id = row['pair_id']
        if pair_id not in key or pair_id in seen:
            parser.error(f'Unknown or duplicate pair ID: {pair_id}')
        seen.add(pair_id)
        value = row['binary_label'].strip()
        if not value:
            continue
        if value not in ('0', '1') or not row['adjudicator'].strip():
            parser.error(f'Expected an approved 0/1 label and adjudicator for {pair_id}')
        signed = row.get('adjudication_date', '').strip()
        try:
            valid_date = date.fromisoformat(signed).isoformat() == signed
        except ValueError:
            valid_date = False
        if not valid_date:
            parser.error(f'Expected adjudication_date in YYYY-MM-DD format for {pair_id}')
        query_id, gallery_id = key[pair_id]
        labels[query_id][gallery_id] = int(value)
    for query_id, selected in labels.items():
        record = truth['judgments'][query_id]
        if record['method'] != 'visual_pending' or not set(selected) <= gallery:
            parser.error(f'Unexpected judgment scope for {query_id}')
        record.update(method='visual_adjudicated', labels=selected, complete=set(selected) == gallery)
    truth['provenance'] = 'Gallery species proxy and approved visual adjudication'
    with args.output.open('x', encoding='utf-8') as dest:
        json.dump(truth, dest, ensure_ascii=False, indent=2, allow_nan=False)
        dest.write('\n')
    print(f'Exported {sum(len(group) for group in labels.values())} adjudicated visual labels')


if __name__ == '__main__':
    main()

