# Loader for the Muzaffarabad data, stored in two files to stay under GitHub's browser upload limit.
import numpy as np
def load(folder='v3'):
    a=np.load(f'{folder}/clean_stack_part1.npz',allow_pickle=True); b=np.load(f'{folder}/clean_stack_part2.npz',allow_pickle=True)
    d={k:a[k] for k in a.files}; d['stack']=np.concatenate([a['stack'],b['stack']],axis=0); return d
