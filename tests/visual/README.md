# Meeting-notes visual test

`scripts/visual_test_meeting_notes.py` repeats the parts of the meeting-notes visual test that do
not need a person. Python 3 standard library only; run it with `python3 -I`.

```sh
python3 -I scripts/visual_test_meeting_notes.py run --out /tmp/phonon-visual-test
python3 -I scripts/visual_test_meeting_notes.py run --with-model --gguf <dir with the two GGUFs> --out ...
python3 -I scripts/visual_test_meeting_notes.py cleanup
```

What it does

- `seed` / `unseed`: three synthetic meetings, `meeting_9990000000001` (Spanish, 3 min, two `say`
  voices), `...0002` (English, 45 s), `...0003` (Spanish, 60 s), in the recorded on-disk layout
  (`metadata.json`, `mic/` and `system/` 16 kHz mono 16-bit WAV chunks of 5 s). It refuses any
  other folder name, so the owner's real meetings are never written or removed.
- `link-model` / `unlink-model`: makes Gemma look installed by symlinking the two GGUF files into
  `models/gemma-4-e2b-it-q4_0/`. Nothing is downloaded. The llama runtime
  (`runtime/llama-b12132-macos-arm64`) is shared with meeting cleanup and is usually installed
  already. The script needs it to be there and never creates or removes it. `unlink-model` refuses
  to delete a folder that holds real files.
- `backup-settings` / `restore-settings`: saves `meeting_language` from `settings.json` and puts it
  back. Restoring quits the app, writes the value and relaunches it.
- `quit` / `launch`: a graceful AppleScript quit, then SIGTERM of the one PhononBar pid if it is
  still running after 15 s, then `open macos/dist/Phonon.app`.
- `run`: backup, seed, restart, then screenshots of every on-screen Phonon window
  (`screencapture -l <window id>`, named `<step>-<n>-<window>.png`). Each screenshot must be
  non-blank (file size and pixel variance). If Accessibility allows it, the script then opens
  Notes and Settings from the status menu with System Events. `--with-model` also checks
  `llama-server`: none while idle, gone within 6 s of Pause, back after Resume, and gone within
  about 2 s of Quit. It ends with cleanup and prints a PASS/FAIL/MANUAL table, plus the steps it
  could not drive. It is safe to run twice.

Needs: Screen Recording for the process running the script (for `screencapture`), and Accessibility
for System Events UI scripting. If Accessibility is missing, the script does not work around it:
it reports MANUAL and prints the step to grant it.

Always manual: everything in the floating panel and the sheets that needs judgement by eye
(layout, wording, contrast), choosing "Transcribe in..." Spanish in Notes to start a Gemma job,
clicks above the capsule during a recording, and a real recording through the capsule.
