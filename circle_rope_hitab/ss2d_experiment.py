"""Protect SS2D output directories from incompatible result reuse."""
import argparse
import json
import os
from pathlib import Path

DEFAULTS=dict(PREFIX_LM_MODE='none',SS2D_ENABLED='True',SS2D_D_STATE='16',SS2D_SSM_RATIO='1.0',SS2D_DT_RANK='auto',
    SS2D_SCAN_TYPE='selective',SS2D_INJECTION='embedding',TRAIN_SEED='42',TRAIN_SAMPLE_SEED='',
    SS2D_USE_DWCONV='False',SS2D_RESIDUAL_INIT='0.001',SS2D_BACKEND='auto',SS2D_DIRECTIONS='four',
    NUM_TRAIN_EPOCHS='2',MODEL_MAX_LENGTH='4096',PER_DEVICE_TRAIN_BATCH_SIZE='2',GRADIENT_ACCUMULATION_STEPS='4',
    LEARNING_RATE='2e-5')

def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--dry-run',default='0');a=p.parse_args()
    expected=dict(version=1,AGE_mode='original',layout='body_ring',prompt='question_first',
                  **{k:os.environ.get(k,v) for k,v in DEFAULTS.items()})
    path=a.directory/'ss2d_experiment.json'
    dataset=os.environ.get('DATASET_NAME','hitab')
    if dataset in ('tabfact','col_type'):
        expected['TRAIN_SAMPLE_SIZE']=os.environ.get('TRAIN_SAMPLE_SIZE','7000' if dataset=='tabfact' else '20000')
    if path.exists():
        previous=json.loads(path.read_text())
        previous.setdefault('PREFIX_LM_MODE','none')
        previous.setdefault('SS2D_SCAN_TYPE','selective')
        previous.setdefault('SS2D_INJECTION','embedding')
        previous.setdefault('TRAIN_SEED','42')
        previous.setdefault('TRAIN_SAMPLE_SEED','')
        previous.setdefault('LEARNING_RATE','2e-5')
        if previous!=expected:raise ValueError('SS2D settings changed; use a new OUTPUT_ROOT')
    elif a.directory.exists() and any(a.directory.iterdir()):
        raise ValueError('Existing directory lacks SS2D manifest; use a new OUTPUT_ROOT')
    elif a.dry_run!='1':
        a.directory.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(expected,indent=2))

if __name__=='__main__':main()
