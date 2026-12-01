"""Match complete repeated utterances; keep original transcript spelling for output."""
from .protocol import SPK_CHANGE
from .recovery import _lexemes


def phrase_key(marked):
    if SPK_CHANGE in marked:
        return ()  # Repeated words from a new speaker can be genuine.
    return tuple(word for word, _ in _lexemes(marked))


def repetitions(words, phrase):
    """Count only when the entire candidate consists of copies of the phrase."""
    if not phrase or not words:
        return 0
    count, remainder = divmod(len(words), len(phrase))
    return count if not remainder and words == phrase * count else 0


def match_repetition(words, prior_phrases, blocked):
    """Return the repeated phrase and the number of earlier audio replies to mask."""
    if blocked and repetitions(words, blocked):
        return "continued_repeat", blocked, 0
    if not prior_phrases:
        return None
    previous = prior_phrases[-1]
    if not previous:
        return None
    if len(prior_phrases) == 2 and words == previous == prior_phrases[0]:
        return "across_turns", previous, 2
    if repetitions(words, previous) >= 3:
        count = 2 if len(prior_phrases) == 2 and previous == prior_phrases[0] else 1
        return "within_turn", previous, count
    return None
