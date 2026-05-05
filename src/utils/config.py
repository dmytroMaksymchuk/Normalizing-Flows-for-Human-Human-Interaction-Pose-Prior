from pathlib import Path
import yaml

def load_config():
    cfg = {}
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        Path("config/defaults.yaml"),
        Path("config/local.yaml"),
        repo_root / "config" / "defaults.yaml",
        repo_root / "config" / "local.yaml",
    ]
    seen = set()
    for p in candidates:
        p = p.resolve()
        if p in seen:
            continue
        seen.add(p)
        if p.exists():
            cfg.update(yaml.safe_load(p.read_text()) or {})
    return cfg