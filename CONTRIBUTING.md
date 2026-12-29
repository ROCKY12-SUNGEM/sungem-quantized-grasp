# Contributing

Bug reports, ideas and pull requests are welcome. Please open an issue before starting a large change.

1. Set up the project as described in the [README](README.md).
2. Create a branch, and keep each pull request to one change.
3. Add or update a test when behavior changes.
4. Run the checks below. GitHub runs them again on every pull request.

```bash
uvx ruff@0.17.8 check
.venv-mp/bin/python -m unittest discover -s test
.venv-sim/bin/python -m unittest discover -s test -p test_arm_sim.py
```

## Conventions

- Text that users see and the documentation are in English. Code comments are mostly in Korean; English is fine too.
- Anything uncertain must stop the arm: no hand, an unknown gesture, an old picture or a lost camera.
- Tests must run without a webcam, HuskyLens or screen.
- Never commit anything from `logs/`, pictures of people, or files that `scripts/setup_files.py` downloads.
- If you tested with real hardware, say which camera and computer you used.
