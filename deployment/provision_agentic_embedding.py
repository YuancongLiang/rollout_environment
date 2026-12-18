"""Provision the fixed official CPU encoder; run on host, never in a worker."""
import argparse
import hashlib
import json
from pathlib import Path
import requests

REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
FILES = ['config.json', 'config_sentence_transformers.json', 'modules.json',
         'sentence_bert_config.json', 'tokenizer.json', 'tokenizer_config.json',
         'special_tokens_map.json', 'vocab.txt', '1_Pooling/config.json', 'model.safetensors']


def provision(root, endpoint):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for relative in FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            url = f'{endpoint}/sentence-transformers/all-MiniLM-L6-v2/resolve/{REVISION}/{relative}'
            with requests.get(url, stream=True, timeout=(20,120)) as reply:
                reply.raise_for_status()
                tmp = path.with_suffix(path.suffix + '.partial')
                with tmp.open('wb') as out:
                    for chunk in reply.iter_content(1024*1024):
                        out.write(chunk)
                tmp.replace(path)
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(relative, hashes[relative], flush=True)
    manifest = dict(model='sentence-transformers/all-MiniLM-L6-v2', revision=REVISION,
                    device='cpu', files=hashes, download_endpoint=endpoint)
    (root/'asset-lock.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('root'); p.add_argument('--endpoint',default='https://huggingface.co')
    a=p.parse_args(); provision(a.root,a.endpoint.rstrip('/'))
