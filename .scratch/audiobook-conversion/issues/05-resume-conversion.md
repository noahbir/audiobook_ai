# 05: Resume conversion at Narration Passage boundaries

**What to build:** Let a listener reopen a Source EPUB conversion and continue from saved Narration Passage boundaries, preserving the work completed in earlier sessions.

**Blocked by:** 04 — Review unresolved speaker assignments.

**Status:** ready-for-agent

- [ ] Persist chapter analysis, approved voice assignments, completed lossless Takes, transcripts, and review decisions locally.
- [ ] After interruption during a passage, reopen the conversion, reuse completed analysis and passages, and finish the incomplete work. Verify through controlled speech generation and transcription that already completed work is reused.
- [ ] Reopened conversions retain pending review flags and approvals bound to their original Takes. A later replacement still requires its own applicable check and review.
- [ ] Run the interruption and resume scenario through the public conversion workflow and verify that the resumed conversion can reach final MP3 export.
