# 03: Retry speech errors and review flagged Takes

**What to build:** Detect possible speech errors, retry the affected Narration Passage, and let the listener hear and resolve persistent flags while a Preview remains available.

**Blocked by:** 01 — Export a checked Audiobook from a Source EPUB.

**Status:** ready-for-agent

- [ ] Transcript Checks accept ordinary spoken forms of written numbers and abbreviations and flag possible omissions, additions, and substitutions. Preserve the original Source Text for Passage Review.
- [ ] Each automatic retry produces and checks a distinct Take for the affected passage. When a retry passes, the conversion reuses the surrounding Takes and can export once every other passage is cleared.
- [ ] When retries are exhausted, expose the exact flagged Take and its Source Text. The listener can play the Take and approve that recording.
- [ ] With all passages recorded and a review pending, the listener can play an ordered Preview. Final export becomes available once all applicable checks and reviews have cleared.
- [ ] A replacement Take receives its own Transcript Check and any required Passage Review. Approval of the previous Take cannot clear the replacement.
- [ ] Through the public conversion workflow, cover a retry that passes and a persistent flag that requires listening and approval.
