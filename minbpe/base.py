"""
Contains the base Tokenizer class and a few common helper functions.
The base class also contains the (common) save/load functionality.
It would be possible to be a lot more strict about the interface and
e.g. isolating all regex/pattern parts to the RegexTokenizer, but
some concessions are made for simplicity.
"""

from collections import Counter
from itertools import pairwise

import unicodedata

MIN_VOCAB_SIZE = 256

# -----------------------------------------------------------------------------
# a few helper functions useful for both BasicTokenizer and RegexTokenizer


def get_stats(
    ids: list[int], counts: Counter[tuple[int, int]] | None = None
) -> Counter[tuple[int, int]]:
    """
    Compute frequencies of consecutive integer pairs from a sequence of token IDs.
    
    If `counts` is provided, update it in-place by incrementing the frequency for each adjacent pair found in `ids`; otherwise a new Counter is created and returned.
    
    Parameters:
        ids (list[int]): Sequence of integer token IDs to analyze.
        counts (Counter[tuple[int, int]] | None): Optional Counter to update with pair frequencies.
    
    Returns:
        Counter[tuple[int, int]]: A mapping from each consecutive pair (first, second) to its occurrence count.
    """
    counts = Counter() if counts is None else counts
    for pair in pairwise(ids):  # iterate consecutive elements
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids: list[int], pair: tuple[int, int], idx: int) -> list[int]:
    """
    Merge all occurrences of a consecutive pair of token IDs into a single token ID.
    
    Given a list of token IDs, replaces each adjacent occurrence of `pair` (pair[0], pair[1]) with `idx`.
    Example: ids=[1, 2, 3, 1, 2], pair=(1, 2), idx=4 -> [4, 3, 4]
    
    Returns:
        A new list of token IDs with each matched consecutive pair replaced by `idx`.
    """
    newids = []
    i = 0
    while i < len(ids):
        # if not at the very last position AND the pair matches, replace it
        if ids[i] == pair[0] and i < len(ids) - 1 and ids[i + 1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids


# first two helper functions...
def replace_control_characters(s: str) -> str:
    # we don't want to print control characters
    # which distort the output (e.g. \n or much worse)
    # https://stackoverflow.com/questions/4324790/removing-control-characters-from-a-string-in-python/19016117#19016117
    # http://www.unicode.org/reports/tr44/#GC_Values_Table
    chars = []
    for ch in s:
        if unicodedata.category(ch)[0] != "C":
            chars.append(ch)  # this character is ok
        else:
            chars.append(f"\\u{ord(ch):04x}")  # escape
    return "".join(chars)


def render_token(t: bytes) -> str:
    # pretty print a token, escaping control characters
    s = t.decode("utf-8", errors="replace")
    s = replace_control_characters(s)
    return s


# -----------------------------------------------------------------------------
# the base Tokenizer class


class Tokenizer:
    """Base class for Tokenizers"""

    def __init__(self) -> None:
        # default: vocab size of 256 (all bytes), no merges, no patterns
        """
        Initialize the base Tokenizer with default state.
        
        Sets up an empty merge table, an empty tokenization pattern, no special tokens, and builds the initial vocabulary of 256 single-byte tokens.
        
        Attributes:
            merges (dict[tuple[int, int], int]): Mapping from a pair of token IDs to the merged token ID.
            pattern (str): Tokenization pattern string (empty by default).
            special_tokens (dict[str, int]): Mapping of special token strings to their token IDs.
            vocab (dict[int, bytes]): Deterministic vocabulary mapping token IDs to their byte sequences; initially built from the current merges and special_tokens.
        """
        self.merges: dict[tuple[int, int], int] = {}  # (int, int) -> int
        self.pattern: str = ""  # str
        self.special_tokens: dict[
            str, int
        ] = {}  # str -> int, e.g. {'<|endoftext|>': 100257}
        self.vocab: dict[int, bytes] = self._build_vocab()  # int -> bytes

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        # Tokenizer can train a vocabulary of size vocab_size from text
        """
        Train the tokenizer's vocabulary from the provided text to build a vocabulary of the requested size.
        
        Parameters:
            text (str): Input corpus used to derive token merges and counts.
            vocab_size (int): Target number of unique token types the tokenizer should produce.
            verbose (bool): If True, emit progress or training diagnostics; otherwise remain silent.
        """
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        # Tokenizer can encode a string into a list of integers
        """
        Encode input text into a sequence of token IDs.
        
        Returns:
            list[int]: A list of token IDs representing the input `text`.
        """
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        # Tokenizer can decode a list of integers into a string
        """
        Decode a sequence of token IDs back into a Unicode string.
        
        Parameters:
            ids (list[int]): Sequence of token IDs produced by encode().
        
        Returns:
            str: The decoded Unicode string.
        
        Raises:
            NotImplementedError: Subclasses must implement this method.
        """
        raise NotImplementedError

    def _build_vocab(self) -> dict[int, bytes]:
        # vocab is simply and deterministically derived from merges
        """
        Construct the tokenizer vocabulary from the current merges and special tokens.
        
        Starts with 256 single-byte tokens (IDs 0 through 255). For each entry in
        self.merges, creates a new token whose bytes are the concatenation of the
        two child tokens' byte sequences. Then adds any special tokens encoded as
        UTF-8.
        
        Returns:
            vocab (dict[int, bytes]): Mapping from token ID to its byte sequence.
        """
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in self.merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]
        for special, idx in self.special_tokens.items():
            vocab[idx] = special.encode("utf-8")
        return vocab

    def save(self, file_prefix: str) -> None:
        """
        Saves two files: file_prefix.vocab and file_prefix.model
        This is inspired (but not equivalent to!) sentencepiece's model saving:
        - model file is the critical one, intended for load()
        - vocab file is just a pretty printed version for human inspection only
        """
        # write the model: to be used in load() later
        model_file = file_prefix + ".model"
        with open(model_file, "w") as f:
            # write the version, pattern and merges, that's all that's needed
            f.write("minbpe v1\n")
            f.write(f"{self.pattern}\n")
            # write the special tokens, first the number of them, then each one
            f.write(f"{len(self.special_tokens)}\n")
            for special, idx in self.special_tokens.items():
                f.write(f"{special} {idx}\n")
            # the merges dict
            for idx1, idx2 in self.merges:
                f.write(f"{idx1} {idx2}\n")
        # write the vocab: for the human to look at
        vocab_file = file_prefix + ".vocab"
        inverted_merges = {idx: pair for pair, idx in self.merges.items()}
        with open(vocab_file, "w", encoding="utf-8") as f:
            for idx, token in self.vocab.items():
                # note: many tokens may be partial utf-8 sequences
                # and cannot be decoded into valid strings. Here we're using
                # errors='replace' to replace them with the replacement char �.
                # this also means that we couldn't possibly use .vocab in load()
                # because decoding in this way is a lossy operation!
                s = render_token(token)
                # find the children of this token, if any
                if idx in inverted_merges:
                    # if this token has children, render it nicely as a merge
                    idx0, idx1 = inverted_merges[idx]
                    s0 = render_token(self.vocab[idx0])
                    s1 = render_token(self.vocab[idx1])
                    f.write(f"[{s0}][{s1}] -> [{s}] {idx}\n")
                else:
                    # otherwise this is leaf token, just print it
                    # (this should just be the first 256 tokens, the bytes)
                    f.write(f"[{s}] {idx}\n")

    def load(self, model_file: str) -> None:
        """
        Load tokenizer model data from a ".model" file and update the tokenizer's merges, special_tokens, vocab, and pattern.
        
        Parameters:
            model_file (str): Path to a model file produced by save(); must end with ".model" and follow the "minbpe v1" format.
        
        Notes:
            The method reads the file format produced by save(), reconstructs merges (with new token IDs starting at 256), loads special token mappings, stores the pattern, and rebuilds the vocabulary by calling _build_vocab().
        """
        assert model_file.endswith(".model")
        # read the model file
        merges: dict[tuple[int, int], int] = {}
        special_tokens: dict[str, int] = {}
        idx = 256
        with open(model_file, "r", encoding="utf-8") as f:
            # read the version
            version = f.readline().strip()
            assert version == "minbpe v1"
            # read the pattern
            self.pattern = f.readline().strip()
            # read the special tokens
            num_special = int(f.readline().strip())
            for _ in range(num_special):
                special, special_idx = f.readline().strip().split()
                special_tokens[special] = int(special_idx)
            # read the merges
            for line in f:
                idx1, idx2 = map(int, line.split())
                merges[(idx1, idx2)] = idx
                idx += 1
        self.merges = merges
        self.special_tokens = special_tokens
        self.vocab = self._build_vocab()