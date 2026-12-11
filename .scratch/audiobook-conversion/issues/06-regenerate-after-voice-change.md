# 06: Regenerate only passages affected by a voice change

**What to build:** Let listeners change a Narrator Voice or Character Voice and produce an updated Audiobook while reusing Takes and review decisions for unaffected passages.

**Blocked by:** 04 — Review unresolved speaker assignments.

**Status:** ready-for-agent

- [ ] Changing an approved Narrator Voice or an approved Character Voice requests new Takes only for the passages using the changed assignment, including affected character dialogue across chapters.
- [ ] Check every replacement Take against its Expected Speech and require any applicable Passage Review before final export. Prior approval stays bound to the Take the listener heard.
- [ ] Unaffected passages keep their lossless Takes, transcripts, and review decisions.
- [ ] Through the public conversion workflow, verify which passages are generated and checked again and that the checked MP3 uses the replacement Takes in Source Text order.
