"""Judge configuration comes only from the caller's environment."""
import json
import os
from pathlib import Path
AZURE_OPENAI_API_KEY=os.environ.get('AZURE_OPENAI_API_KEY',os.environ.get('OPENAI_API_KEY',''))
AZURE_OPENAI_API_VERSION=os.environ.get('AZURE_OPENAI_API_VERSION','2024-06-01')
AZURE_OPENAI_ENDPOINT=os.environ.get('AZURE_OPENAI_ENDPOINT','')
GPT4O_MODEL=os.environ.get('JUDGE_MODEL','gpt-4o')
def load_json(path):
    return json.loads(Path(path).read_text())
def save_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(path)
