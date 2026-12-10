# Audiobook Conversion

This project turns EPUB books into narrated MP3 audiobooks for private listening.

## Language

**Source EPUB**:
The ebook supplied for conversion.

**Audiobook**:
The MP3 audio edition of the **Source EPUB**.

**Source Text**:
The exact wording and order of the chapter titles, prose, and dialogue selected from the **Source EPUB** for narration. Footnotes, captions, and other ancillary text are outside that selection.

**Expected Speech**:
The words a listener should hear for a passage of **Source Text**, including ordinary spoken forms of numbers and abbreviations.

**Narration Passage**:
A contiguous span of **Source Text** read by one voice with a shared delivery. It is the unit of generation, checking, and retry.

**Take**:
A single generated recording of a **Narration Passage**. Each retry produces a new recording of that passage.

**Narrator Voice**:
The consistent voice used for narration throughout an **Audiobook**.

**Character Voice**:
The distinct voice assigned to a character and used for that character's dialogue throughout an **Audiobook**.

**Voice Cast**:
The **Narrator Voice** and the **Character Voices** approved for an **Audiobook**.

**Transcript Check**:
A comparison of the words recognized in generated narration with the **Expected Speech**.

**Passage Review**:
A listener's assessment of a **Take** flagged for a possible speech error after automatic retries or an unresolved speaker assignment.

**Preview**:
A listening copy of the **Audiobook** that can include passages awaiting **Passage Review**.

**Mastering**:
The final audio preparation for an **Audiobook**, including loudness and the spacing between passages.
