from pathlib import Path
import secrets

path = Path(__file__).with_name(".env")
if not path.exists():
    with path.open("x") as config:
        path.chmod(0o600)
        for key in ("DB_PASSWORD", "AUTH_SECRET", "SALT", "LF_PASSWORD", "LF_PUBLIC", "LF_SECRET"):
            prefix = {"LF_PUBLIC": "pk-lf-", "LF_SECRET": "sk-lf-"}.get(key, "")
            print(f"{key}={prefix}{secrets.token_hex(24)}", file=config)
