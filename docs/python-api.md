# Python API

These calls match the CLI features in the [usage guide](usage.md).

## Change an approved voice

Pass the revised `VoiceCast` to `conversion.change_voice_cast(cast, generate, transcribe)`. This updates existing Takes. For an interrupted conversion, call `conversion.render(generate, transcribe)` afterward to finish the remaining passages in the saved workspace.

## Resume a conversion

Pass `resume=True` to `Conversion(...)` from the first session onward and use the same workspace and arguments each time. Set `backend` to a stable name for your speech generator. Approve a proposed cast if present, then call `render` to finish missing work. Supplying a transcriber also checks previously unchecked recordings. Without `resume=True`, each call to `render` starts fresh.

## Passage Review

`conversion.pending_reviews` exposes each flagged passage and its recording at `review.take.audio`. Use `conversion.preview(path)` to write a listening copy. Call `conversion.approve_take(review.take)` to accept that recording or `conversion.replace_take(review.take, generate, transcribe)` to generate and check a replacement. Approval applies only to the selected recording.

## Mastering

Call `conversion.export(output, pause_ms=250, loudness_lufs=-20)` again with new settings on the rendered conversion. Each export reads the selected WAV Takes in Source Text order and reuses their Transcript Checks. Keep the workspace available until the last export.
