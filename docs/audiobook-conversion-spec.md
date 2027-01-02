# Convert a Source EPUB into a reviewable Audiobook

## Problem Statement

A listener wants an MP3 Audiobook for private listening that preserves the wording and order of their Source EPUB. Generated speech can omit, replace, or add words, and dialogue can be delivered in the wrong voice when its speaker is unclear. The listener needs to hear and resolve questionable passages, resume after an interruption, and adjust the finished audio without regenerating passages they already accepted.

## Solution

Convert the selected chapter titles, prose, and dialogue into Narration Passages. Narrate them with an approved Voice Cast and check each Take against the Expected Speech. Let the listener hear a Preview while Passage Review is pending, then export the final MP3 after every passage has cleared its required checks and reviews. Save progress locally at passage boundaries so interrupted conversions can resume and changes can reuse completed work.

## User Stories

1. As a listener, I want to supply a Source EPUB, so that I can create an Audiobook for private listening.
2. As a listener, I want the selected chapter titles read in book order, so that I can follow the book's structure.
3. As a listener, I want the selected prose and dialogue preserved in their original wording and order, so that the Audiobook follows the book.
4. As a listener, I want the narration to omit ancillary material such as footnotes and captions, so that I can follow the main text.
5. As a listener, I want numbers and abbreviations read in ordinary spoken forms, so that they sound natural aloud.
6. As a listener, I want to see the Source Text for a Narration Passage, so that I can compare what I hear with the book.
7. As a listener, I want a consistent Narrator Voice across chapters, so that the narration sounds continuous.
8. As a listener, I want a character to keep the same Character Voice across chapters, so that I can recognize who is speaking.
9. As a listener, I want to approve the Voice Cast, so that the Audiobook uses the voices I chose.
10. As a listener, I want unresolved speaker assignments flagged for Passage Review, so that I can assess the voice used for the dialogue.
11. As a listener, I want a Transcript Check for each Take, so that possible omissions, additions, and substitutions can be detected.
12. As a listener, I want a Take with a possible speech error to be retried automatically at the passage level, so that surrounding passages can be reused.
13. As a listener, I want passages with possible speech errors after automatic retries flagged for Passage Review, so that I know where to listen closely.
14. As a listener, I want to hear the specific Take flagged for Passage Review, so that I can decide whether it is acceptable.
15. As a listener, I want to approve an acceptable Take after hearing it, so that a flag can be resolved by listening.
16. As a listener, I want a replacement Take to go through its own required check or review, so that my approval applies to the recording I heard.
17. As a listener, I want a Preview while Passage Review is pending, so that I can hear the Audiobook before it is ready for final export.
18. As a listener, I want final export to require resolved checks and reviews for every passage, so that pending issues stay visible until I have addressed them.
19. As a listener, I want a conversion to resume after interruption, so that I can finish it in more than one session.
20. As a listener, I want completed analysis and voice assignments restored when I resume, so that I can continue with my existing casting decisions.
21. As a listener, I want completed Takes, transcripts, and review decisions restored when I resume, so that I can continue from the work already done.
22. As a listener, I want to change a voice and regenerate only the affected Narration Passages, so that I can refine the cast and reuse the rest of the recording.
23. As a listener, I want passages regenerated after a voice change to be checked again, so that the replacement recordings meet the same requirements.
24. As a listener, I want to adjust the spacing between passages from the existing Takes, so that I can tune the pacing without recording again.
25. As a listener, I want to adjust the loudness from the existing Takes, so that I can tune the listening level without recording again.
26. As a listener, I want the mastered Audiobook exported as an MP3, so that I can listen to it on my usual player.

## Implementation Decisions

- Preserve the exact wording and order of the selected chapter titles, prose, and dialogue as Source Text. Keep speaker and delivery cues separate. Derive Expected Speech for Transcript Checks, allowing ordinary spoken forms of written numbers and abbreviations. Keep Source Text available for Passage Review.
- Use a Narration Passage as the unit of generation, checking, retry, and resume. Each passage covers a contiguous span of Source Text with one voice and a shared delivery. Split a paragraph over the speech engine's passage limit at sentence ends, and within a sentence only when that sentence alone is over the limit. Assemble passages in Source Text order.
- Use the approved Narrator Voice consistently for narration and the assigned Character Voice consistently for each character's dialogue. Surface unresolved speaker assignments for Passage Review.
- Record each retry as a new Take. Compare each generated Take's transcript with its Expected Speech. Flag possible speech errors that persist after automatic retries. Bind review decisions to the specific Take the listener heard and evaluate replacement Takes on their own merits.
- Persist chapter analysis, voice assignments, lossless Takes, transcripts, and review decisions locally. Resume at passage boundaries and reuse completed work. A voice change regenerates and rechecks affected passages. A change to pause duration or loudness rebuilds the MP3 from existing Takes.
- Permit a Preview with pending Passage Review. Require every selected Take to clear the applicable Transcript Check or Passage Review before final export. Apply Mastering when building the MP3 from the selected lossless Takes.

## Testing Decisions

- Use one proposed test seam at the conversion workflow's public entry point. Exercise EPUB input, casting, conversion, review, resume, Mastering, and export through the operations exposed to callers. Control speech generation and transcription at their boundaries so tests can produce known transcripts and verify which passages are requested again.
- Use a small EPUB fixture with multiple chapters, recurring dialogue, numbers and abbreviations, and ancillary material. Assert the exposed Source Text, passage order, voice assignments, and Transcript Check outcomes. Cover both ordinary spoken equivalents and unexpected omissions, additions, and substitutions.
- Exercise a speech error that clears on retry, one that reaches Passage Review, and an unresolved speaker assignment. Verify that the Preview remains available, final export waits for required decisions, and a replacement Take cannot inherit an earlier approval.
- Interrupt and resume against the same local conversion state. Verify that completed work is reused, incomplete work can finish, and review decisions still apply to the Takes the listener heard.
- Verify that a voice change requests new Takes and checks only for affected passages. Verify that changing pause duration or loudness rebuilds the MP3 without new narration and that the export can be decoded in the expected passage order.
- Assert outcomes a listener or workflow caller can observe. The repo currently has no conversion code or tests to use as prior art.

## Out of Scope

- Source formats other than EPUB and final export formats other than MP3.
- Narration of ancillary material such as footnotes and captions.
- Paraphrasing, rewriting, or reordering the selected Source Text.
- Publication, distribution, or sharing features.

## Further Notes

- The domain glossary and the ADRs on preserving source wording and resuming at passage boundaries are the basis for this spec.
- The interaction surface, speech providers, retry limit, storage format, and Mastering defaults are open implementation choices. The proposed test seam applies at the public entry point whichever interaction surface is chosen.
