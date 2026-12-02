"""Count consecutive substantive turns made up of the same whole phrase."""
from collections import deque

from .recovery import _lexemes


DEFAULT_REPETITION_TURNS = 3


def phrase_key(display_text):
    words = tuple(word for word, _ in _lexemes(display_text))
    for length in range(1, len(words) // 2 + 1):
        count, remainder = divmod(len(words), length)
        if not remainder and words == words[:length] * count:
            return words[:length]
    return words


class RepeatedTurns:
    """Per-meeting text evidence, bounded independently of the acoustic window."""

    def __init__(self, threshold):
        self.threshold = threshold
        self.turns = deque(maxlen=threshold)
        self.reset()

    def reset(self):
        self.phrase = ()
        self.turns.clear()

    def observe(self, number, display_text):
        phrase = phrase_key(display_text)
        if not phrase:
            return None
        if phrase != self.phrase:
            self.reset()
        continued = len(self.turns) == self.threshold
        self.phrase = phrase
        self.turns.append({"turn": number, "text": display_text})
        if len(self.turns) == self.threshold:
            return "continued_repeat" if continued else "repeat_turns"
        return None
