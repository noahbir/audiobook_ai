# 01: Export a checked Audiobook from a Source EPUB

**What to build:** Let a listener supply a Source EPUB, select chapters, approve a Narrator Voice, and export a playable MP3 when all selected Takes pass their Transcript Checks.

**Blocked by:** None (can start immediately).

**Status:** ready-for-agent

- [ ] From a small multi-chapter EPUB, create Narration Passages that cover the selected chapter titles, prose, and dialogue in their original wording and book order. Exclude ancillary material such as footnotes and captions.
- [ ] Use the approved Narrator Voice for each passage, generate lossless Takes, and check each Take's transcript against its Expected Speech.
- [ ] A conversion with matching transcripts produces an MP3 that decodes in passage order. A missing or uncleared Transcript Check prevents final export.
- [ ] Exercise the workflow through its public entry point with controlled speech generation and transcription, and assert the Source Text, passage order, and export outcome.
