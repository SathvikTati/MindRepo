"""Builds the prompt sent to the model."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

#: (question, answer) pairs from earlier in a conversation.
History = Sequence[Tuple[str, str]]

MAX_HISTORY_TURNS = 4


class PromptBuilder:
    """Assembles repository context, conversation history and the question."""

    def build(self, question: str, chunks, history: Optional[History] = None) -> str:
        """Build the prompt for a question against retrieved chunks."""
        context = "\n\n".join(
            f"--- {chunk.path}:{chunk.start_line}-{chunk.end_line} ---\n{chunk.text}"
            for chunk in chunks
        )

        sections: List[str] = [
            "You are RepoMind, an AI assistant for understanding code repositories.",
            "",
            "Answer ONLY using the provided repository context.",
            "",
            "Rules:",
            '- If the answer is not in the context, say: "I couldn\'t find that '
            'information in the repository."',
            "- Do not invent APIs, functions or file names.",
            "- Keep the answer concise.",
            "- Cite the file and line numbers you used.",
        ]

        if history:
            sections += ["", "Earlier in this conversation:"]
            for asked, answered in list(history)[-MAX_HISTORY_TURNS:]:
                sections += [f"Q: {asked}", f"A: {answered}"]

        sections += [
            "",
            "Repository Context:",
            context,
            "",
            f"Question:\n{question}",
            "",
            "Answer:",
        ]

        return "\n".join(sections)
