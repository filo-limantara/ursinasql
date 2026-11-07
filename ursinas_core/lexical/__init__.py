# HMAC-SHA256: 8517b5e43a873924e18abf7f4b1f5cf34697269e6bbe64d056ac8eda24c0783c
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    '\n    ursinas_core.lexical\n    ~~~~~~~~~~~~~~~~~~~\n    Lexical tokenization and inverted index data structures for BM25 search.\n    '
    from .tokenizer import FastLexicalTokenizer, TokenizedDocument, DEFAULT_STOPWORDS, TOKEN_PATTERN, hash_token
    __all__ = ['FastLexicalTokenizer', 'TokenizedDocument', 'DEFAULT_STOPWORDS', 'TOKEN_PATTERN', 'hash_token']
finally:
    system.watchdog.stop()
    system.exit_sandbox()