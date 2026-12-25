"""Rebuild the README comparison and self-contained lab from the published checkpoints."""
import base64
import json
from pathlib import Path
from verify import ROOT, parameters, predict, reference, expected
from figures import samples, method, images, stats
import numpy as np

OUT=ROOT/'docs'
x,oracle=reference()
errors=expected()

def output(name,k):
    return predict(parameters(name,k),x)

def lab():
    def encode(arr):
        return base64.b64encode(np.round(arr[:512]*1000).astype('<i2').tobytes()).decode('ascii')
    packed={f'{name}_{k}':[encode(output(name,k)),m] for (name,k),m in errors.items()}
    data={'teacher':encode(oracle),'students':packed}
    html=(Path(__file__).parent/'lab.template').read_text(encoding='utf8')
    (OUT/'lab.html').write_text(html.replace('___DATA___',json.dumps(data,separators=(',',':'))),encoding='utf8')

if __name__=='__main__':
    samples()
    method()
    images()
    stats()
    lab()
