"""
Unit tests for ursina_torch.dataframe.like_engine
Tests the pattern decomposition, encoding, and matching algorithms in isolation.
"""
import pytest
import torch

from ursina_torch.dataframe.like_engine import (
    encode_vocabulary,
    decompose_pattern,
    match_prefix,
    match_suffix,
    match_substring,
    evaluate_like,
    Segment,
    PatternPlan,
)


class TestEncodeVocabulary:
    """Tests for UTF-32 codepoint tensor encoding."""

    def test_empty_vocab(self):
        cp, lengths = encode_vocabulary([])
        assert cp.shape == (0, 0)
        assert lengths.shape == (0,)

    def test_single_string(self):
        cp, lengths = encode_vocabulary(["hello"])
        assert cp.shape == (1, 5)
        assert lengths.tolist() == [5]
        assert cp[0].tolist() == [ord('h'), ord('e'), ord('l'), ord('l'), ord('o')]

    def test_variable_lengths_padded(self):
        cp, lengths = encode_vocabulary(["ab", "abcde", "x"])
        assert cp.shape == (3, 5)  # padded to max_len=5
        assert lengths.tolist() == [2, 5, 1]
        # "ab" should be zero-padded after position 2
        assert cp[0, 2:].tolist() == [0.0, 0.0, 0.0]

    def test_unicode_codepoints(self):
        cp, lengths = encode_vocabulary(["café"])
        assert lengths.tolist() == [4]
        assert cp[0, 3].item() == ord('é')  # 233

    def test_emoji_codepoints(self):
        cp, lengths = encode_vocabulary(["a🎉b"])
        assert lengths.tolist() == [3]  # 3 codepoints, not 4+ bytes
        assert cp[0, 1].item() == ord('🎉')


class TestDecomposePattern:
    """Tests for LIKE pattern decomposition."""

    def test_match_all_percent(self):
        plan = decompose_pattern('%')
        assert plan.plan_type == 'MATCH_ALL'
        assert plan.segments == []

    def test_match_all_double_percent(self):
        plan = decompose_pattern('%%')
        assert plan.plan_type == 'MATCH_ALL'

    def test_exact_no_wildcards(self):
        plan = decompose_pattern('hello')
        assert plan.plan_type == 'EXACT'
        assert len(plan.segments) == 1
        assert plan.segments[0].segment_type == 'EXACT'
        assert all(plan.segments[0].wildcard_mask)

    def test_exact_with_underscore(self):
        plan = decompose_pattern('h_llo')
        assert plan.plan_type == 'EXACT'
        assert plan.segments[0].wildcard_mask == [True, False, True, True, True]

    def test_prefix_only(self):
        plan = decompose_pattern('foo%')
        assert plan.plan_type == 'SEGMENTS'
        assert len(plan.segments) == 1
        assert plan.segments[0].segment_type == 'PREFIX'

    def test_suffix_only(self):
        plan = decompose_pattern('%bar')
        assert plan.plan_type == 'SEGMENTS'
        assert len(plan.segments) == 1
        assert plan.segments[0].segment_type == 'SUFFIX'

    def test_substring(self):
        plan = decompose_pattern('%foo%')
        assert plan.plan_type == 'SEGMENTS'
        assert len(plan.segments) == 1
        assert plan.segments[0].segment_type == 'SUBSTRING'

    def test_prefix_and_suffix(self):
        plan = decompose_pattern('foo%bar')
        assert plan.plan_type == 'SEGMENTS'
        assert len(plan.segments) == 2
        assert plan.segments[0].segment_type == 'PREFIX'
        assert plan.segments[1].segment_type == 'SUFFIX'

    def test_multi_segment(self):
        plan = decompose_pattern('%a%b%c%')
        assert plan.plan_type == 'SEGMENTS'
        assert len(plan.segments) == 3
        assert all(s.segment_type == 'SUBSTRING' for s in plan.segments)

    def test_complex_pattern(self):
        plan = decompose_pattern('f_o%bar%baz')
        assert plan.plan_type == 'SEGMENTS'
        assert len(plan.segments) == 3
        assert plan.segments[0].segment_type == 'PREFIX'
        assert plan.segments[1].segment_type == 'SUBSTRING'
        assert plan.segments[2].segment_type == 'SUFFIX'

    def test_escape_literal_percent(self):
        plan = decompose_pattern('100\\%', escape_char='\\')
        assert plan.plan_type == 'EXACT'
        assert plan.segments[0].text == '100%'

    def test_escape_literal_underscore(self):
        plan = decompose_pattern('a\\_b%', escape_char='\\')
        assert plan.plan_type == 'SEGMENTS'
        assert plan.segments[0].text == 'a_b'
        assert all(plan.segments[0].wildcard_mask)  # no wildcards, _ was escaped


class TestMatchPrefix:
    def test_basic_prefix(self):
        cp, lengths = encode_vocabulary(["hello", "help", "world"])
        seg = Segment(text="hel", codepoints=[ord('h'),ord('e'),ord('l')], 
                       wildcard_mask=[True,True,True], segment_type='PREFIX')
        result = match_prefix(cp, lengths, seg)
        assert result.tolist() == [True, True, False]

    def test_prefix_too_short(self):
        cp, lengths = encode_vocabulary(["hi", "hello"])
        seg = Segment(text="hel", codepoints=[ord('h'),ord('e'),ord('l')],
                       wildcard_mask=[True,True,True], segment_type='PREFIX')
        result = match_prefix(cp, lengths, seg)
        assert result.tolist() == [False, True]


class TestMatchSuffix:
    def test_basic_suffix(self):
        cp, lengths = encode_vocabulary(["world", "hello", "bold"])
        seg = Segment(text="ld", codepoints=[ord('l'),ord('d')],
                       wildcard_mask=[True,True], segment_type='SUFFIX')
        result = match_suffix(cp, lengths, seg)
        assert result.tolist() == [True, False, True]


class TestMatchSubstring:
    def test_basic_substring(self):
        cp, lengths = encode_vocabulary(["hello world", "foo bar", "worldly"])
        seg = Segment(text="world", codepoints=[ord(c) for c in "world"],
                       wildcard_mask=[True]*5, segment_type='SUBSTRING')
        result, end_pos = match_substring(cp, lengths, seg)
        assert result.tolist() == [True, False, True]

    def test_substring_with_wildcard(self):
        cp, lengths = encode_vocabulary(["abcde", "axcde", "abxyz"])
        seg = Segment(text="a_c", codepoints=[ord('a'), 0, ord('c')],
                       wildcard_mask=[True, False, True], segment_type='SUBSTRING')
        result, end_pos = match_substring(cp, lengths, seg)
        assert result[0].item() == True   # "abcde" matches a_c at pos 0
        assert result[1].item() == True   # "axcde" matches a_c at pos 0


class TestEvaluateLike:
    """End-to-end tests for the evaluate_like orchestrator."""

    def test_match_all(self):
        vocab = ["apple", "banana", "cherry"]
        result = evaluate_like(vocab, '%')
        assert result == [0, 1, 2]

    def test_exact_match(self):
        vocab = ["apple", "banana", "cherry"]
        result = evaluate_like(vocab, 'banana')
        assert result == [1]

    def test_exact_no_match(self):
        vocab = ["apple", "banana"]
        result = evaluate_like(vocab, 'grape')
        assert result == []

    def test_prefix(self):
        vocab = ["apple", "application", "banana"]
        result = evaluate_like(vocab, 'app%')
        assert result == [0, 1]

    def test_suffix(self):
        vocab = ["apple", "pineapple", "banana"]
        result = evaluate_like(vocab, '%apple')
        assert result == [0, 1]

    def test_contains(self):
        vocab = ["hello world", "foo bar", "worldly"]
        result = evaluate_like(vocab, '%orld%')
        assert 0 in result  # "hello world"
        assert 2 in result  # "worldly"

    def test_prefix_suffix_combo(self):
        vocab = ["foobar", "foobaz", "food"]
        result = evaluate_like(vocab, 'foo%bar')
        assert result == [0]

    def test_multi_segment_ordering(self):
        # 'abc' must appear BEFORE 'xyz' in the string
        vocab = ["abc_xyz", "xyz_abc", "abcxyz"]
        result = evaluate_like(vocab, '%abc%xyz%')
        assert 0 in result   # "abc_xyz" ✓
        assert 2 in result   # "abcxyz" ✓ 
        assert 1 not in result  # "xyz_abc" ✗ (wrong order)

    def test_underscore_wildcard(self):
        vocab = ["abc", "axc", "adc", "abcd"]
        result = evaluate_like(vocab, 'a_c')
        assert 0 in result  # "abc"
        assert 1 in result  # "axc"
        assert 2 in result  # "adc"
        assert 3 not in result  # "abcd" (length mismatch)

    def test_empty_vocab(self):
        result = evaluate_like([], '%foo%')
        assert result == []

    def test_empty_pattern_exact(self):
        vocab = ["", "a", "ab"]
        result = evaluate_like(vocab, '')
        assert result == [0]  # only empty string matches

    def test_case_sensitive(self):
        vocab = ["Hello", "hello", "HELLO"]
        result = evaluate_like(vocab, 'hello')
        assert result == [1]  # case sensitive by default

    def test_escape_char(self):
        vocab = ["100%", "100x", "100"]
        result = evaluate_like(vocab, '100\\%', escape_char='\\')
        assert result == [0]  # only "100%" matches
