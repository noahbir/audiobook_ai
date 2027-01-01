# Python API

These calls match the CLI features in the [usage guide](usage.md).

## Speech generators

A generator is called as `generate(text, voice, target)` and writes a WAV to `target`. If it accepts a `delivery` keyword, it also receives the delivery cue. If it names both `delivery` and `attempt`, it also receives the attempt number: 1 for a passage's first recording, and one more each time a Take is rejected, including by `replace_take`. Use `attempt` to vary the seed so that a new Take differs from the rejected one.

## Change an approved voice

Pass the revised `VoiceCast` to `conversion.change_voice_cast(cast, generate, transcribe)`. This updates existing Takes. For an interrupted conversion, call `conversion.render(generate, transcribe)` afterward to finish the remaining passages in the saved workspace.

## Resume a conversion

Pass `resume=True` to `Conversion(...)` from the first session onward and use the same workspace and arguments each time. Set `backend` to a stable name for your speech generator. Approve a proposed cast if present, then call `render` to finish missing work. Supplying a transcriber also checks previously unchecked recordings. Without `resume=True`, each call to `render` starts fresh.

## Passage Review

`conversion.pending_reviews` exposes each flagged passage and its recording at `review.take.audio`. Use `conversion.preview(path)` to write a listening copy. Call `conversion.approve_take(review.take)` to accept that recording or `conversion.replace_take(review.take, generate, transcribe)` to generate and check a replacement. Leave out `transcribe` to replace a Take without Whisper. Approval applies only to the selected recording.

`take.passed` is the result of the Transcript Check alone. `take.silence` is the longest silence in the recording in seconds, and `take.long_silence` is true above the limit in the [usage guide](usage.md#convert-an-epub). Such a Take is retried without calling `should_retry`, then appears in `pending_reviews`. For a workspace made before this check, `take.silence` is `None` until `render` measures it, and `export` is blocked until then.

## Mastering

Call `conversion.export(output, pause_ms=250, loudness_lufs=-20)` again with new settings on the rendered conversion. Each export reads the selected WAV Takes in Source Text order and reuses their Transcript Checks. Keep the workspace available until the last export.
