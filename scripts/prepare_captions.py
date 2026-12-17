"""Build the MS-COCO reference captions of the NSD shared test images.

Writes <data_path>/stimuli/coco_caption.pt: {cocoId: [captions]} for the 1000 shared images, from the
MS-COCO 2017 caption annotations (https://cocodataset.org/#download, annotations_trainval2017.zip).

    python scripts/prepare_captions.py --coco_ann_dir /path/to/coco/annotations --data_path ./nsd
"""
import os
import json
import argparse

import pandas as pd
import torch


def main(args):
    stim_info = pd.read_csv(os.path.join(args.data_path, 'fmri', 'nsd_stim_info_merged.csv'))
    test_coco_ids = set(stim_info.loc[stim_info['shared1000'], 'cocoId'].astype(int))

    captions = {}
    for split in ('train2017', 'val2017'):
        with open(os.path.join(args.coco_ann_dir, f'captions_{split}.json')) as f:
            annotations = json.load(f)['annotations']
        for ann in annotations:
            if ann['image_id'] in test_coco_ids:
                captions.setdefault(ann['image_id'], []).append(ann['caption'].strip())

    assert len(captions) == len(test_coco_ids), f'found captions for {len(captions)} / {len(test_coco_ids)} images'
    out_file = os.path.join(args.data_path, 'stimuli', 'coco_caption.pt')
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    torch.save(captions, out_file)
    print(f'Saved captions of {len(captions)} images to {out_file}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Prepare MS-COCO reference captions')
    parser.add_argument('--coco_ann_dir', type=str, required=True)
    parser.add_argument('--data_path', type=str, default='./nsd')
    main(parser.parse_args())
