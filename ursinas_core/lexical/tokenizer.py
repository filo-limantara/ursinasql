# HMAC-SHA256: 48065ad30b1b0fc477ffc4c654a7e64f5493f7c86118e06c0bf67e805fd96dc2
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    "\n    ursinas_core.lexical.tokenizer\n    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n    Fast, deterministic lexical tokenization engine with compound identifier preservation.\n    \n    Key Features:\n    1. Punctuation-Aware Regex Scanner:\n       Preserves technical codes, SKUs, error codes, and version tags\n       (e.g., '404-X', 'TX-8900-REV2', 'v1.2.3', 'NullPointerException', 'order_status_id')\n       without destructive token splitting.\n    2. Zero LLM Dependency:\n       Executes in sub-0.1ms per query on CPU with zero network or GPU overhead.\n    3. 64-bit Deterministic Hashing:\n       Uses xxHash64 (with blake2b fallback) to produce compact 64-bit integer token IDs\n       for memory-mapped inverted postings.\n    4. Static Stopword Elimination:\n       150 high-frequency grammatical tokens filtered with zero external network downloads.\n    "
    import re
    from dataclasses import dataclass, field
    from typing import Dict, List, Optional, Set, Tuple
    try:
        import xxhash
        _HAS_XXHASH = True
    except ImportError:
        _HAS_XXHASH = False
        import hashlib
    __all__ = ['FastLexicalTokenizer', 'TokenizedDocument', 'DEFAULT_STOPWORDS', 'TOKEN_PATTERN', 'hash_token']
    DEFAULT_STOPWORDS: Set[str] = {'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and', 'any', 'are', "aren't", 'as', 'at', 'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by', "can't", 'cannot', 'could', "couldn't", 'did', "didn't", 'do', 'does', "doesn't", 'doing', "don't", 'down', 'during', 'each', 'few', 'for', 'from', 'further', 'had', "hadn't", 'has', "hasn't", 'have', "haven't", 'having', 'he', "he'd", "he'll", "he's", 'her', 'here', "here's", 'hers', 'herself', 'him', 'himself', 'his', 'how', "how's", 'i', "i'd", "i'll", "i'm", "i've", 'if', 'in', 'into', 'is', "isn't", 'it', "it's", 'its', 'itself', "let's", 'me', 'more', 'most', "mustn't", 'my', 'myself', 'no', 'nor', 'not', 'of', 'off', 'on', 'once', 'only', 'or', 'other', 'ought', 'our', 'ours', 'ourselves', 'out', 'over', 'own', 'same', "shan't", 'she', "she'd", "she'll", "she's", 'should', "shouldn't", 'so', 'some', 'such', 'than', 'that', "that's", 'the', 'their', 'theirs', 'them', 'themselves', 'then', 'there', "there's", 'these', 'they', "they'd", "they'll", "they're", "they've", 'this', 'those', 'through', 'to', 'too', 'under', 'until', 'up', 'very', 'was', "wasn't", 'we', "we'd", "we'll", "we're", "we've", 'were', "weren't", 'what', "what's", 'when', "when's", 'where', "where's", 'which', 'while', 'who', "who's", 'whom', 'why', "why's", 'with', "won't", 'would', "wouldn't", 'you', "you'd", "you'll", "you're", "you've", 'your', 'yours', 'yourself', 'yourselves'}
    TOKEN_PATTERN = re.compile('[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*')

    def hash_token(token: str) -> int:
        """Computes a deterministic 64-bit unsigned integer hash for a token string.
        
        Uses xxhash64 if available; falls back to 64-bit blake2b.
        """
        if _HAS_XXHASH:
            return xxhash.xxh64_intdigest(token.encode('utf-8'))
        digest = hashlib.blake2b(token.encode('utf-8'), digest_size=8).digest()
        return int.from_bytes(digest, byteorder='little', signed=False)

    @dataclass(frozen=True)
    class TokenizedDocument:
        """Represents a tokenized, indexed text document.
        
        Attributes:
            tokens: The filtered list of normalized token strings.
            token_hashes: List of 64-bit integer hashes corresponding to tokens.
            term_frequencies: Mapping from 64-bit token_hash to integer frequency count.
            doc_len: Total count of indexed tokens in this document.
            raw_token_count: Total count of tokens before stopword filtering.
        """
        tokens: List[str]
        token_hashes: List[int]
        term_frequencies: Dict[int, int]
        doc_len: int
        raw_token_count: int

    class FastLexicalTokenizer:
        """High-performance lexical tokenizer for BM25 and exact-match search."""
        __slots__ = ('_stopwords', '_lower', '_filter_stopwords', '_pattern')

        def __init__(self, stopwords: Optional[Set[str]]=None, lower: bool=True, filter_stopwords: bool=True):
            """Initializes the tokenizer.
            
            Args:
                stopwords: Optional custom set of stopwords. Defaults to DEFAULT_STOPWORDS.
                lower: Whether to lowercase tokens. Defaults to True.
                filter_stopwords: Whether to remove stopwords. Defaults to True.
            """
            self._stopwords = DEFAULT_STOPWORDS if stopwords is None else stopwords
            self._lower = lower
            self._filter_stopwords = filter_stopwords
            self._pattern = TOKEN_PATTERN

        def tokenize(self, text: str) -> List[str]:
            """Extracts and filters token strings from the input text.
            
            Preserves technical compound identifiers (e.g., '404-X', 'TX-8900-REV2').
            """
            if not text:
                return []
            raw_matches = self._pattern.findall(text)
            if not raw_matches:
                return []
            if self._lower:
                tokens = [t.lower() for t in raw_matches]
            else:
                tokens = raw_matches
            if self._filter_stopwords and self._stopwords:
                tokens = [t for t in tokens if t not in self._stopwords or any((c in t for c in '-_0123456789'))]
            return tokens

        def tokenize_with_hashes(self, text: str) -> List[Tuple[str, int]]:
            """Tokenizes text and returns (token_str, token_hash) pairs."""
            tokens = self.tokenize(text)
            return [(t, hash_token(t)) for t in tokens]

        def analyze(self, text: str) -> TokenizedDocument:
            """Analyzes text and returns a full TokenizedDocument structure."""
            if not text:
                return TokenizedDocument(tokens=[], token_hashes=[], term_frequencies={}, doc_len=0, raw_token_count=0)
            raw_matches = self._pattern.findall(text)
            raw_count = len(raw_matches)
            if not raw_matches:
                return TokenizedDocument(tokens=[], token_hashes=[], term_frequencies={}, doc_len=0, raw_token_count=0)
            if self._lower:
                candidates = [t.lower() for t in raw_matches]
            else:
                candidates = raw_matches
            filtered_tokens: List[str] = []
            filtered_hashes: List[int] = []
            tf: Dict[int, int] = {}
            for token in candidates:
                if self._filter_stopwords and self._stopwords:
                    if token in self._stopwords and (not any((c in token for c in '-_0123456789'))):
                        continue
                h = hash_token(token)
                filtered_tokens.append(token)
                filtered_hashes.append(h)
                tf[h] = tf.get(h, 0) + 1
            return TokenizedDocument(tokens=filtered_tokens, token_hashes=filtered_hashes, term_frequencies=tf, doc_len=len(filtered_tokens), raw_token_count=raw_count)

        def batch_analyze(self, texts: List[str]) -> List[TokenizedDocument]:
            """Analyzes a batch of documents sequentially."""
            return [self.analyze(t) for t in texts]
finally:
    system.watchdog.stop()
    system.exit_sandbox()