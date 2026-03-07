import json
import numpy as np
import math

PATTERN_COUNT = 243

def _list_to_int(list_encoding: list[int]) -> int:
    """Converts a list of integers (0, 1, 2) to its base-3 integer representation."""
    encoded_num = 0
    for i, num in enumerate(list_encoding):
        encoded_num += num * (3 ** i)
    return encoded_num


def read_json_list(path: str) -> list:
    """Read a JSON file and return its top-level list.

    Raises ValueError if the JSON root is not a list.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"JSON at {path} does not contain a list")
    return data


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
    # now the pattern have been made correctly
        
    return _list_to_int(out)

def filter_candidates(guess_word: str, pattern_expected_list: list[int], current_target_indices: list[int], all_guesses: list[str], full_matrix: np.ndarray) -> list[int]:
    """
    Filters the current set of possible target word indices based on a guess and received feedback.
    Uses the precomputed full pattern matrix for efficiency.

    Args:
        guess_word: The word that was guessed.
        pattern_expected_list: The feedback pattern received, as a list of integers (0/1/2).
        current_target_indices: A list of indices representing the currently possible target words.
        all_guesses: The full list of all allowed guess words (used to find guess_word's index).
        full_matrix: The precomputed full pattern matrix.

    Returns:
        list[int]: A new list of indices representing the filtered set of possible target words.
    """
    encoded_pattern = _list_to_int(pattern_expected_list)
    
    try:
        guess_idx = all_guesses.index(guess_word)
    except ValueError:
        # This case should ideally not happen if guess_word is always from all_guesses
        print(f"Warning: Guess word '{guess_word}' not found in all_guesses list.")
        return []

    new_target_indices: list[int] = []
    for target_original_idx in current_target_indices:
        if full_matrix[guess_idx, target_original_idx] == encoded_pattern:
            new_target_indices.append(target_original_idx)
            
    return new_target_indices


def _precompute_all_patterns(all_guesses: list[str], all_initial_targets: list[str], word_length: int = 5):
    """
    Computes the full pattern matrix and the corresponding pattern count list
    for all possible guesses against all initial target words.

    Args:
        all_guesses: List of all allowed guess words.
        all_initial_targets: List of all initial possible secret words.
        word_length: Expected length of words (default 5).

    Returns:
        tuple: A tuple containing:
            - full_matrix (np.ndarray): Shape (len(all_guesses), len(all_initial_targets))
              stores the encoded pattern for each guess-target pair.
            - full_pattern_count_list (np.ndarray): Shape (len(all_guesses), PATTERN_COUNT)
              stores the count of each pattern occurrence for every guess against all initial targets.
    """
    num_guesses = len(all_guesses)
    num_targets = len(all_initial_targets)

    full_matrix = np.zeros((num_guesses, num_targets), dtype=np.uint8)
    full_pattern_count_list = np.zeros((num_guesses, PATTERN_COUNT), dtype=np.uint16)

    print("Precomputing all patterns... This may take a moment.")
    for i, guess in enumerate(all_guesses):
        for j, target in enumerate(all_initial_targets):
            encoded_number = pattern(guess, target, word_length)
            full_matrix[i, j] = encoded_number
            full_pattern_count_list[i, encoded_number] += 1
        if i % 1000 == 0 and i > 0:
            print(f"  Processed {i}/{num_guesses} guesses...")
    print("Precomputation complete.")
    return full_matrix, full_pattern_count_list


# Entropy calculator calculates the entropy for each of the 13k guesses over the list of targets based on the patterns received
# then stores each guess as a key with it's entropy as the value in a dictionary

def entropy_calculator(all_guesses: list[str], all_targets: list[str], current_target_indices: list[int], full_matrix: np.ndarray) -> dict:
    """
    Calculates the entropy for each guess based on the current set of possible targets.
    Uses the precomputed full pattern matrix for efficiency.

    Args:
        all_guesses: The full list of all allowed guess words.
        all_targets: The full list of all initial possible secret words.
        current_target_indices: A list of indices representing the currently possible target words.
        full_matrix: The precomputed full pattern matrix (all_guesses x all_targets).

    Returns:
        dict: A dictionary mapping guess words to their calculated entropy, sorted by entropy (descending).
    """
    num_guesses = len(all_guesses)
    num_current_targets = len(current_target_indices)

    if num_current_targets == 0:
        return {} # No targets left, no entropy

    # Create a temporary pattern_count_list for the current round's targets
    current_round_pattern_count_list = np.zeros((num_guesses, PATTERN_COUNT), dtype=np.uint16)

    # Populate current_round_pattern_count_list using the full_matrix and current_target_indices
    # This avoids re-calculating patterns
    for guess_idx in range(num_guesses):
        for target_original_idx in current_target_indices:
            encoded_number = full_matrix[guess_idx, target_original_idx]
            current_round_pattern_count_list[guess_idx, encoded_number] += 1
            
    entropy_dict = {}
    current_target_words_set = {all_targets[idx] for idx in current_target_indices} # For efficient tie-breaker check

    for guess_idx, guess_word in enumerate(all_guesses):
        entropy = 0
        for pattern_code in range(PATTERN_COUNT):
            count = current_round_pattern_count_list[guess_idx, pattern_code]
            if count > 0:
                probability = count / num_current_targets
                entropy += -(probability) * (math.log(probability, 2))

        # Tie-breaker: give valid targets a tiny boost so they win ties
        if guess_word in current_target_words_set:
            entropy += 1e-6 # A small epsilon to break ties for actual target words

        entropy_dict[guess_word] = entropy
            
    sorted_entropy_dict = dict(sorted(entropy_dict.items(), key=lambda item: item[1], reverse=True))

    return sorted_entropy_dict


def print_highest_entropy(entropy_dict: dict):
    for i, (word, entropy) in enumerate(entropy_dict.items(), start=1):
        if i > 30:
            break
        print(f"{i}. {word} , entropy = {entropy:.4f}")

def _report_entropy_metrics(current_entropy: float, best_guess_entropy: float, best_guess_word: str):
    """
    Prints the entropy and information gain metrics as specified in the assignment PDF.

    Args:
        current_entropy: The current prior entropy H(W) = log2|C|.
        best_guess_entropy: The best guess's expected feedback entropy H(Y).
        best_guess_word: The word corresponding to the best_guess_entropy.
    """
    # As per PDF: I(W; Y) = H(Y)
    information_gain = best_guess_entropy
    
    # As per PDF: H(W|Y) = H(W) - H(Y)
    expected_posterior_entropy = current_entropy - best_guess_entropy

    print(f"Information gain = {information_gain:.4f}")
    print(f"Current entropy = {current_entropy:.4f}")
    print(f"Best guess expected entropy = {best_guess_entropy:.4f}")
    print(f"Expected posterior entropy = {expected_posterior_entropy:.4f}")
    print(f"BEST={best_guess_word}")


# Encodes the wordle feedback into a list which can be passed to the filter
def str_encoder(wordle_feedback: str) -> list:
    pattern_list = [0] * 5
    for i ,letter in enumerate(wordle_feedback):
        if letter == "r":
            pattern_list[i] = 0
        elif letter == "y":
            pattern_list[i] = 1
        else:
            pattern_list[i] = 2
            
    return pattern_list


# calculates the current entropy for the list of current targets after filtering
def current_entropy_calculator(targets_len: int) -> float:
    if targets_len == 0: return 0.0  # Safety check
    entropy = math.log(targets_len, 2)
    return entropy


if __name__ == "__main__":
    import os
    import time

    # Define paths for JSON and cache files
    DICTIONARY_FILE = "dictionary_5_letter.json"
    TARGETS_FILE = "targets_5_letter.json"
    FULL_MATRIX_CACHE = "_full_pattern_matrix.npy"
    FULL_PATTERN_COUNTS_CACHE = "_full_pattern_count_list.npy"

    # Read Json lists (renamed for clarity as these represent ALL possible words)
    all_guesses = read_json_list(DICTIONARY_FILE)
    all_targets = read_json_list(TARGETS_FILE)

    # --- Caching Logic ---
    full_matrix = None
    full_pattern_count_list = None
    cache_valid = False

    if (os.path.exists(FULL_MATRIX_CACHE) and
            os.path.exists(FULL_PATTERN_COUNTS_CACHE) and
            os.path.exists(DICTIONARY_FILE) and
            os.path.exists(TARGETS_FILE)):
        
        # Check if cache files are newer than source JSON files
        matrix_mtime = os.path.getmtime(FULL_MATRIX_CACHE)
        counts_mtime = os.path.getmtime(FULL_PATTERN_COUNTS_CACHE)
        dict_mtime = os.path.getmtime(DICTIONARY_FILE)
        targets_mtime = os.path.getmtime(TARGETS_FILE)

        if (matrix_mtime > dict_mtime and matrix_mtime > targets_mtime and 
                counts_mtime > dict_mtime and counts_mtime > targets_mtime):
            print("Loading precomputed data from cache...")
            try:
                loaded_full_matrix = np.load(FULL_MATRIX_CACHE)
                loaded_full_pattern_count_list = np.load(FULL_PATTERN_COUNTS_CACHE)
                
                # Basic validation for loaded data shape (optional but good practice)
                if (loaded_full_matrix.shape == (len(all_guesses), len(all_targets)) and
                        loaded_full_pattern_count_list.shape == (len(all_guesses), PATTERN_COUNT)):
                    full_matrix = loaded_full_matrix
                    full_pattern_count_list = loaded_full_pattern_count_list
                    cache_valid = True
                else:
                    print("Cached data dimensions do not match current word lists. Recomputing...")
            except Exception as e:
                print(f"Error loading cache: {e}. Recomputing...")
        else:
            print("Cached data is stale. Recomputing...")
    
    if not cache_valid:
        print("Precomputing and saving data to cache...")
        full_matrix, full_pattern_count_list = _precompute_all_patterns(all_guesses, all_targets)
        np.save(FULL_MATRIX_CACHE, full_matrix)
        np.save(FULL_PATTERN_COUNTS_CACHE, full_pattern_count_list)
        print("Data saved to cache.")
    # --- End Caching Logic ---

    # Initialize current state variables
    current_targets = list(range(len(all_targets))) # Store indices of remaining targets
    
    # Calculate initial entropy for the first round
    entropy_dict = entropy_calculator(all_guesses, all_targets, current_targets, full_matrix)

    current_entropy = current_entropy_calculator(len(current_targets))
    wordle_feedback = "rrrrr" # Initial dummy feedback for loop entry
    initial_entropy = current_entropy
    
    # Calculate best guess entropy and word for initial reporting
    best_guess_entropy = next(iter(entropy_dict.values()))
    best_guess_word = next(iter(entropy_dict.keys()))
    
    # The actual Program starts here:



    print_highest_entropy(entropy_dict)
    _report_entropy_metrics(current_entropy, best_guess_entropy, best_guess_word)

    while wordle_feedback != "ggggg":
        while True:
            guess_word = input("Guess word: ")
            if len(guess_word) != 5:
                print("Please enter a 5 letter word")
                continue
            if guess_word not in all_guesses: # Corrected validation
                print("Please enter a valid word from the dictionary (e.g., in dictionary_5_letter.json)")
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
            print(f"Success! The word was: {guess_word}")
            break

        current_targets = filter_candidates(guess_word, wordle_feedback_list, current_targets, all_guesses, full_matrix)
        
        if len(current_targets) == 0:
            print("Error: No possible target words remaining. Check your feedback!")
            break
        elif len(current_targets) == 1:
            print("The answer is definitely:", all_targets[current_targets[0]])
            wordle_feedback = "ggggg" # To exit loop
            break

        entropy_dict = entropy_calculator(all_guesses, all_targets, current_targets, full_matrix)
        
        best_guess_entropy = next(iter(entropy_dict.values()))
        best_guess_word = next(iter(entropy_dict.keys()))

        print_highest_entropy(entropy_dict)
        current_entropy = current_entropy_calculator(len(current_targets))
        _report_entropy_metrics(current_entropy, best_guess_entropy, best_guess_word)
        print("Targets left:", len(current_targets))
