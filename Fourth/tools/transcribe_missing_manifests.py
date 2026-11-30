"""Fill empty Fourth ASR predictions using the same Web file inference as the full evaluation."""
from transcribe_manifests import main as transcribe_manifests


def main(argv=None):
    return transcribe_manifests(argv, fill_only=True)


if __name__ == "__main__":
    raise SystemExit(main())
