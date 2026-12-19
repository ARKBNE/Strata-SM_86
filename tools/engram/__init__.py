"""tools/engram/ - the Engramer repo-memory generator (standalone, pure Python).

Builds Engramer training data (a `.safetensors` suffix-to-logit memory file for the
engine's `--engram` flag) by extracting facts from a local git repository.  The entry
point is `main.py`; the launchers are `engram_build.bat` / `engram_build.sh`.
"""