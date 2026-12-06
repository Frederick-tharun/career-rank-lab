"""Download and verify the fixed public embedding model without executing remote code."""
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MODEL = "minishlab/potion-base-8M"
REVISION = "bf8b056651a2c21b8d2565580b8569da283cab23"
FILES = {
    "config.json":"2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553",
    "model.safetensors":"f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2",
    "tokenizer.json":"e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50",
}


def pinned_model():
    base = Path(os.getenv("CAREER_RANK_MODEL_CACHE",".career-rank/models")) / ("potion-base-8M-"+REVISION)
    base.mkdir(parents=True,exist_ok=True)
    for name,expected in FILES.items():
        dest = base/name
        if dest.is_file() and sha256(dest.read_bytes()).hexdigest()==expected:
            continue
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        with urlopen(url,timeout=45) as incoming:
            body = incoming.read(35_000_001)
        if sha256(body).hexdigest()!=expected:
            raise ValueError(f"Embedding file checksum failed: {name}")
        with NamedTemporaryFile(dir=base,delete=False) as tmp:
            tmp.write(body)
        os.replace(tmp.name,dest)
    return base
