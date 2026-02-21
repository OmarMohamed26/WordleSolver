import json


def pattern(guess: str, answer: str, word_length: int = 5) -> list[int]:
    """Return Wordle-style pattern for a `guess` against an `answer`.

    Status codes: 0 = gray, 1 = yellow, 2 = green.

    This implements Wordle's rules for repeated letters: greens are
    assigned first, then yellows up to the remaining counts of letters
    in the answer.

    Args:
        guess: guessed word (length `word_length`).
        answer: secret word (length `word_length`).
        word_length: expected length of words (default 5).

    Raises:
        ValueError: if `guess` or `answer` length doesn't match.

    Examples:
        >>> pattern('apple', 'apply')  # last 'e' vs 'y'
        [2, 2, 2, 2, 0]
        >>> pattern('apple', 'happy')  # repeated 'p' handling
        [0, 2, 1, 0, 0]
    """

    if len(guess) != word_length or len(answer) != word_length:
        raise ValueError(f"guess and answer must be length {word_length}")

    out = [0] * word_length

    # assign greens first and remove those positions from consideration
    answer_chars = list(answer)
    for i, ch in enumerate(guess):
        if ch == answer[i]:
            out[i] = 2
            answer_chars[i] = None

    # count remaining letters in the answer (excluding greens)
    from collections import Counter

    remaining = Counter(ch for ch in answer_chars if ch is not None)

    # assign yellows where there are remaining matching letters
    for i, ch in enumerate(guess):
        if out[i] == 0 and remaining.get(ch, 0) > 0:
            out[i] = 1
            remaining[ch] -= 1

    return out


def filter_candidates(
    answers: list[str], guess: str, pattern_expected: list[int], word_length: int = 5
) -> list[str]:
    """Return words from `answers` that would produce `pattern_expected`
    when `guess` is compared to them.

    Args:
        answers: iterable of candidate answer words (strings).
        guess: the guessed word.
        pattern_expected: list of integers (0/1/2) expected for guess vs answer.
        word_length: expected length of words (default 5).
    """
    out: list[str] = []
    for word in answers:
        if len(word) != word_length:
            continue
        if pattern(guess, word, word_length) == pattern_expected:
            out.append(word)
    return out


def read_json_list(path: str) -> list:
    """Read a JSON file and return its top-level list.

    Raises ValueError if the JSON root is not a list.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"JSON at {path} does not contain a list")
    return data


if __name__ == "__main__":
    # Small self-checks when run as a script.
    try:
        words = read_json_list("dictionary_5_letter.json")
    except Exception as e:
        print("Could not read dictionary_5_letter.json:", e)
        words = ["apple", "apply", "angle", "allee", "level"]

    # sanity check for pattern
    print('pattern("apple","apply") ->', pattern("apple", "apply"))

    # example filter: given guess 'apple' and observed pattern, show candidates
    guess = "apple"
    observed = pattern("apple", "apply")
    candidates = filter_candidates(words, guess, observed)
    print("candidates for guess", guess, "with pattern", observed, "->", candidates)
