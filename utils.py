import json
import numpy as np
import math


def pattern(guess: str, answer: str, word_length: int = 5) -> int:  # Changed pattern function to encode output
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
        >>> pattern('apple', 'apply') # last 'e' vs 'y'
        80
        >>> pattern('apple', 'happy') # repeated 'p' handling
        22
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
    # Will use simple for loop to encode the list into a base 3 integer
    encoded_num = 0
    for i, num in enumerate(out):
        encoded_num += num * (3 ** i)
    return encoded_num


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
    # Added small loop which encodes pattern list into ternary number
    encoded_pattern = 0
    for i, num in enumerate(pattern_expected):
        encoded_pattern += num * (3 ** i)

    out: list[str] = []
    for word in answers:
        if len(word) != word_length:
            continue
        if pattern(guess, word, word_length) == encoded_pattern:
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


# Function to fill precompute matrix add count pattern occurrences
def precompute_matrix(targets: list, guesses: list, pattern_count_list: np.ndarray, matrix: np.ndarray):
    for i, guess in enumerate(guesses):
        for j, target in enumerate(targets):
            encoded_number = pattern(guess, target, 5)
            matrix[i, j] = encoded_number
            pattern_count_list[i, encoded_number] += 1


# Entropy calculator calculates the entropy for each of the 13k guesses over the list of targets based on the patterns received
# then stores each guess as a key with it's entropy as the value in a dictionary

def entropy_calculator(pattern_count_list: np.ndarray, guesses: list, targets_len: int, targets: list,
                       target_flag: bool) -> dict:
    PATTERN_COUNT = 243
    entropy_dict = {}
    for i, guess in enumerate(guesses):
        entropy = 0
        for j in range(PATTERN_COUNT):
            probability = pattern_count_list[i, j] / targets_len
            if pattern_count_list[i, j] <= 0:
                continue
            else:
                entropy += -(probability) * (math.log(probability, 2))

        # FIXED tie-breaker: give valid targets a tiny boost so they win ties
        if guess in targets:
            entropy += 1e-6

        if target_flag:
            if guess in targets:
                entropy_dict[guess] = entropy
        else:
            entropy_dict[guess] = entropy
    sorted_entropy_dict = dict(sorted(entropy_dict.items(), key=lambda item: item[1], reverse=True))
    return sorted_entropy_dict


def print_highest_entropy(entropy_dict: dict):
    for i, (word, entropy) in enumerate(entropy_dict.items(), start=1):
        if i > 30:
            break
        print(f"{i}. {word} , entropy = {entropy:.4f}")


# Encodes the wordle feedback into a list which can be passed to the filter
def str_encoder(wordle_feedback: str) -> list:
    pattern_list = []
    for letter in wordle_feedback:
        if letter == "r":
            pattern_list.append(0)
        elif letter == "y":
            pattern_list.append(1)
        else:
            pattern_list.append(2)
    return pattern_list


# calculates the current entropy for the list of current targets after filtering
def current_entropy_calculator(targets_len: int) -> float:
    if targets_len == 0: return 0.0  # Safety check
    entropy = math.log(targets_len, 2)
    return entropy


if __name__ == "__main__":
    # Read Json lists
    guesses = read_json_list("dictionary_5_letter.json")
    targets = read_json_list("targets_5_letter.json")

    # Made pattern_count_list to count the number of times each pattern occurs for each of the 13k guesses
    pattern_count = 243
    pattern_count_list = np.zeros((len(guesses), pattern_count), dtype=np.uint16)

    # Initialized precompute matrix which will store the ternary code of the feedback for every guess with each of the targets then called func. to fill it
    matrix = np.zeros((len(guesses), len(targets)), dtype=np.uint8)
    precompute_matrix(targets, guesses, pattern_count_list, matrix)

    # filled entropy dictionary
    entropy_dict = entropy_calculator(pattern_count_list, guesses, len(targets), targets, False)

    # Calculated current entropy and initialized wordle_feedback to access while loop also initialzed best guess entropy
    current_entropy = current_entropy_calculator(len(targets))
    wordle_feedback = "rrrrr"
    initial_entropy = current_entropy
    info_gain = initial_entropy - current_entropy
    print(f"Information gain = {info_gain:.4f}")
    best_guess_entropy = next(iter(entropy_dict.values()))
    new_targets = targets
    guess_count = 0
    target_flag = False
    # The actual Program starts here:

    print_highest_entropy(entropy_dict)
    print(f"Current entropy = {current_entropy:.4f} ")
    print(f"Best guess expected entropy = {best_guess_entropy:.4f}")
    Excpected_posterior = current_entropy - best_guess_entropy
    print(f"Expected posterior entropy = {Excpected_posterior:.4f}")
    best_guess = next(iter(entropy_dict.keys()))
    print(f"BEST={best_guess}")
    while wordle_feedback != "ggggg":
        while True:
            guess_word = input("Guess word: ")
            if len(guess_word) != 5:
                print("Please enter a 5 letter word")
                continue
            if guess_word not in targets:
                print("Please enter a valid word")
                continue
            else:
                break
        while True:
            wordle_feedback = input("Wordle feedback: ")
            if len(wordle_feedback) != 5:
                print("Please insert proper feedback!")
                continue
            elif any(c not in "ryg" for c in wordle_feedback):
                print("Please insert proper feedback!")
                continue
            else:
                wordle_feedback_list = str_encoder(wordle_feedback)
                break
        if wordle_feedback == "ggggg":
            print("Success! The word was:", guess_word)
            break

        new_targets = filter_candidates(new_targets, guess_word, wordle_feedback_list, 5)
        if len(new_targets) == 1:
            print("The answer is definitely:", new_targets[0])

        pattern_count_list = np.zeros((len(guesses), pattern_count), dtype=np.uint16)
        matrix = np.zeros((len(guesses), len(new_targets)), dtype=np.uint8)
        precompute_matrix(new_targets, guesses, pattern_count_list, matrix)

        guess_count = guess_count + 1  # Fixed increment logic
        if guess_count >= 2:
            target_flag = True

        entropy_dict = entropy_calculator(pattern_count_list, guesses, len(new_targets), new_targets, target_flag)
        print_highest_entropy(entropy_dict)
        current_entropy = current_entropy_calculator(len(new_targets))
        info_gain = initial_entropy - current_entropy
        print(f"Information gain = {info_gain:.4f} ")
        initial_entropy = current_entropy
        best_guess_entropy = next(iter(entropy_dict.values()))
        print(f"Current entropy = {current_entropy:.4f} ")
        print(f"Best guess expected entropy = {best_guess_entropy:.4f}")
        Excpected_posterior = current_entropy - best_guess_entropy
        print(f"Expected posterior entropy = {Excpected_posterior:.4f}")
        best_guess = next(iter(entropy_dict.keys()))
        print("targets left:", len(new_targets))
        print(f"BEST={best_guess}")