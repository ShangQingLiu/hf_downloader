# hf_downloader

Driver for downloading robotics / vision-language-action datasets, with a sample-first workflow. Dataset IDs, sizes, and sample patterns are listed in `datasets.yaml`.

```bash
python3 download.py list
python3 download.py status
python3 download.py sample <name|all>
python3 download.py inspect <name>
python3 download.py full   <name|all>   [--yes]
python3 download.py login                # huggingface-cli login wrapper
```

Download state is stored in `state.json`. By default, data go under `PAVLA_ROOT` (default `/homeL/1sliu/pavla`):

- `$PAVLA_ROOT/vla_data/_samples/<name>/`
- `$PAVLA_ROOT/vla_data/_full/<name>/`
- Hugging Face cache: `$PAVLA_ROOT/tmp/hf_cache`

Set `PAVLA_ROOT` to override the default path. Full downloads check free disk space with a 20% safety margin. Some registry entries are gated or need a Hugging Face login.

Python dependencies: `pyyaml`, `huggingface_hub`, and optionally `hf_transfer` (see `requirements.txt`).
