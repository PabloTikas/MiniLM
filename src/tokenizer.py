import json
import time
from collections import Counter

import regex as re
from tqdm import tqdm

# Regex used to split text into chunks (contractions, words, numbers, punctuation,
# whitespace) before BPE. Merges never cross chunk boundaries. Inspired by OpenAI's
# tokenizer. Shared by train and encode so both split the text identically.
PATTERN = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+")


# Helper functions
def count_pairs_freq(ids, pairs=None, weight=1):
    """Count frequency of adjacent ID pairs in a sequence.
    Args:
        ids (Sequence[int]): Sequence of integer token ids.
        pairs (collections.Counter, optional): Existing counter to accumulate
            into. If None, a new Counter is created. Passing one lets you tally
            many chunks into a single counter without crossing their boundaries.
        weight (int, optional): How many times the sequence occurs in the corpus.
    Returns:
        collections.Counter: (pair -> frequency) mapping of adjacent ID pairs.
    """

    pairs = Counter() if pairs is None else pairs
    for a, b in zip(ids, ids[1:]):  # zip naturally yields nothing for len(ids) < 2
        pairs[(a, b)] += weight
    return pairs


def merge_pair(ids, pair_to_merge, new_id):
    """Merge all occurrences of a specific pair in the sequence into a new ID.
    Args:
        ids (Sequence[int]): Sequence of integer token ids.
        pair_to_merge (Tuple[int, int]): The pair of IDs to merge (id1, id2).
        new_id (int): The new ID to replace the merged pair."""

    new_ids = []
    i = 0
    while i < len(ids):
        # If we are not at the last token and the current pair is the one to be merged, we merge it.
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair_to_merge:
            new_ids.append(new_id)  # Merge pair into new_id
            i += 2  # Skip pair
        else:
            new_ids.append(ids[i])  # If it's not the pair to be merged, we skip to the next pair.
            i += 1
    return new_ids


def merge_chunk(ids, merge_dict):
    """Apply every learned merge to one chunk, always merging the earliest-learned pair first.

    Gives the same result as looping over all merges in order: a merge only creates pairs that
    were learned after it, so no earlier merge can become applicable again.

    Args:
        ids (List[int]): Byte values of the chunk.
        merge_dict (dict): Mapping of (id1, id2) pairs to the ID they merge into.
    Returns:
        List[int]: Token IDs of the chunk.
    """
    while len(ids) > 1:
        # New IDs are handed out in learning order, so the lowest one is the earliest merge
        pair = min(zip(ids, ids[1:]), key=lambda p: merge_dict.get(p, float("inf")))
        if pair not in merge_dict:
            break
        ids = merge_pair(ids, pair, merge_dict[pair])
    return ids


def get_tokens_mapping(merge_dict):
    """
    Builds a dictionary mapping token IDs to their corresponding string representations.

    Returns:
        tokens_mapping (dict): Dictionary mapping token IDs to strings.
    """
    vocab = {idx: bytes([idx]) for idx in range(256)}  # Initial vocab maps byte values to bytes
    for (p0, p1), new_id in merge_dict.items():
        # Build the new token by concatenating the merged pair
        vocab[new_id] = vocab[p0] + vocab[p1]

    # Decode bytes to string
    tokens_mapping = {id: vocab[id].decode("utf-8", errors="replace") for id in vocab}

    return tokens_mapping


class Tokenizer:
    # Allows to load a pre-trained tokenizer by passing a path to a merge dictionary file.
    def __init__(self, n_vocab=10000, merge_dict_path=None):
        if n_vocab < 256:
            raise ValueError(
                "The vocabulary size must be at least 256 to accommodate all possible byte values "
                "in UTF-8 encoding."
            )
        self.n_vocab = n_vocab
        self.merge_dict = {}
        if merge_dict_path:
            with open(merge_dict_path, encoding="utf-8") as f:
                raw = json.load(f)
            # JSON keys are strings ("p0,p1"); restore them to the (p0, p1) int
            # tuples that encode/decode expect. Dict order is preserved, which
            # keeps merges in the order they were learned.
            self.merge_dict = {
                tuple(int(x) for x in key.split(",")): new_id for key, new_id in raw.items()
            }

            if len(self.merge_dict) > self.n_vocab - 256:
                raise ValueError(
                    f"Loaded merge dictionary has {len(self.merge_dict)} merges, "
                    f"but n_vocab={self.n_vocab} allows at most {self.n_vocab - 256} merges."
                )
            # Fewer merges means training stopped early. n_vocab always holds the real vocab
            # size, since the model's embedding table will be sized from it.
            self._shrink_n_vocab_to_merges()

    def train(self, text):
        """
        Method to train the tokenizer with input text.

        Args:
            text (string): training text.
        Returns:
            merge_dict (dict): dictionary mapping merged pairs to new token IDs.
        """
        if self.merge_dict:
            print("[SYS] Pre-trained tokenizer already loaded. Skipping training...")
            return self.merge_dict
        if not text:
            # Nothing to learn from, and the length stats below would divide by zero
            self._shrink_n_vocab_to_merges()
            return self.merge_dict

        start_time = time.time()

        # Split into chunks so merges stay within words/punctuation/whitespace
        chunks = PATTERN.findall(text)

        vocab_size = 256  # Start with a vocabulary size of 256 for all possible byte values
        num_merges = (
            self.n_vocab - vocab_size
        )  # We do as many merges as needed to reach the n_vocab
        # List of lists: each list represents a byte-string encoded chunk converted to a list of
        # integer token IDs (with utf-8 encoding)
        # -> [[72, 101, 108, 108, 111], [32], [87, 111, 114, 108, 100], ...]
        # Identical chunks always merge the same way, so each distinct one is processed once and
        # weighted by how often it occurs. Counter keeps first-appearance order, so ties between
        # pairs are broken exactly as if every chunk were counted separately.
        chunk_counts = Counter(chunks)
        ids = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
        counts = list(chunk_counts.values())
        # Store the initial length of the byte-string for later comparison
        initial_length = sum(len(chunk) * n for chunk, n in zip(ids, counts))
        for _ in tqdm(range(num_merges), desc="[SYS] Training tokenizer"):
            pairs_freq = Counter()
            # Count pairs within each chunk only, never across boundaries
            for chunk, n in zip(ids, counts):
                count_pairs_freq(chunk, pairs_freq, n)
            most_common_pair, count = pairs_freq.most_common(1)[0] if pairs_freq else (None, 0)
            if (not most_common_pair) or count < 2:
                break
            # Merge each chunk independently
            ids = [merge_pair(chunk, most_common_pair, vocab_size) for chunk in ids]
            self.merge_dict[most_common_pair] = vocab_size
            vocab_size += 1

        end_time = time.time()
        print(f"[SYS] Training completed in {end_time - start_time:.2f} seconds")
        # Total tokens across all chunks, not the number of chunks
        final_length = sum(len(chunk) * n for chunk, n in zip(ids, counts))
        print(f"[SYS] Original byte-string length: {initial_length}.")
        print(f"[SYS] BPE tokenized byte-string length: {final_length}.")
        reduction = 100 * (initial_length - final_length) / initial_length
        print(f"[SYS] Reduction in length: {reduction:.2f}%")

        # Training stops early once no pair occurs twice, so fewer merges than requested
        self._shrink_n_vocab_to_merges()
        return self.merge_dict

    def _shrink_n_vocab_to_merges(self):
        """Set n_vocab to the real vocab size (256 bytes plus one token per merge)."""
        actual_n_vocab = 256 + len(self.merge_dict)
        if actual_n_vocab < self.n_vocab:
            print(
                f"[SYS] Only {len(self.merge_dict)} merges available, so n_vocab shrinks from "
                f"{self.n_vocab} to {actual_n_vocab}."
            )
            self.n_vocab = actual_n_vocab

    def encode(self, text):
        """Encodes a snippet of text using the trained tokenizer.

        Args:
            text (string): text to be encoded.

        Returns:
            ids (List[int]): List of integer token IDs.
        """
        if not text:
            # Nothing to encode, and the length stats below would divide by zero
            return []

        # Split the same way as training so merges never cross chunk boundaries
        chunks = PATTERN.findall(text)
        initial_length = len(text.encode("utf-8"))

        # Identical chunks always encode the same way, so each distinct one is merged only once
        chunk_ids = {
            chunk: merge_chunk(list(chunk.encode("utf-8")), self.merge_dict)
            for chunk in set(chunks)
        }
        ids = [token for chunk in chunks for token in chunk_ids[chunk]]
        final_length = len(ids)

        print(f"[SYS] Original byte-string length: {initial_length}.")
        print(f"[SYS] BPE tokenized byte-string length: {final_length}.")
        reduction = 100 * (initial_length - final_length) / initial_length
        print(f"[SYS] Reduction in length: {reduction:.2f}%")

        return ids

    def decode(self, ids):
        """
        Decodes a list of BPE token IDs back to a string.

        Args:
            ids (List[int]): List of integer token IDs.

        Returns:
            str: Decoded string.
        """
        vocab = {idx: bytes([idx]) for idx in range(256)}  # Initial vocab maps byte values to bytes
        for (p0, p1), new_id in self.merge_dict.items():
            # Build the new token by concatenating the merged pair
            vocab[new_id] = vocab[p0] + vocab[p1]

        byte_string = b"".join(vocab[id] for id in ids)  # Decode the BPE token IDs back to bytes
        text = byte_string.decode("utf-8", errors="replace")  # Decode bytes to string

        return text

    def show_text_tokenization(self, text):
        """
        Tokenizes a snippet of text into a list of tokens (in their string representation).

        Args:
            text (string): text to be tokenized.

        Returns:
            tokens (List[str]): List of token strings.
        """
        tokens_mapping = get_tokens_mapping(self.merge_dict)
        encoded_text = self.encode(text)
        tokenized_text = [tokens_mapping[id] for id in encoded_text]

        return tokenized_text

    def save_tokenizer(self, file_path):
        """
        Saves the tokenizer's merge dictionary to a file.

        Args:
            file_path (str): Path to the file where the merge dictionary will be saved.
        """
        # Tuple keys aren't JSON-serializable, so encode each (p0, p1) pair as a
        # "p0,p1" string. __init__ parses them back into tuples on load.
        serializable = {f"{p0},{p1}": new_id for (p0, p1), new_id in self.merge_dict.items()}
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=4)
