"""Resume an existing run with JSON-consistent runtime metadata.

Compatibility version: metadata-json-v1. Only the in-memory return value of
QwenClassifier.metadata is converted to the same JSON data representation used
by the saved manifest. No fields are removed, no validators are replaced, and
no checkpoint files are edited by this launcher. The original runner performs
all validation, inference, append-only persistence and normal status updates.
"""
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import main as experiment_main
from src.inference import QwenClassifier


def json_metadata(value):
    """Preserve every JSON value; represent tuples as their saved JSON lists."""
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if '--resume' not in args:
        raise SystemExit('This compatibility launcher requires --resume; it cannot start a new run.')
    original_metadata = QwenClassifier.metadata

    def metadata(instance):
        return json_metadata(original_metadata(instance))

    print('Compatibility launcher: metadata-json-v1; all original resume validation checks remain enabled.', flush=True)
    with patch.object(QwenClassifier, 'metadata', metadata):
        experiment_main(args)


if __name__ == '__main__':
    main()
