"""Score saved test predictions; never fit models or choose hyperparameters."""
import argparse
import json
from pathlib import Path
import numpy as np
from shared.metrics import summarize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('truth','predictions','subjects','output'):
        p.add_argument('--'+key, type=Path, required=True)
    a=p.parse_args()
    result=summarize(np.load(a.truth,allow_pickle=False),np.load(a.predictions,allow_pickle=False),
                     np.load(a.subjects,allow_pickle=False))
    with a.output.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':main()
