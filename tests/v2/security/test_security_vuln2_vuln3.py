"""
Verification tests for Security Patches: Vuln #2 (DoS Range Headers) & Vuln #3 (SSRF).
"""

import pytest
import os
import sys
import io
import json
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from ursinas_core.vfs_engine import VfsStorageEngine, _http_get_range

class TestSSRF:
    def test_ssrf_blocks_private_ips(self):
        engine = VfsStorageEngine()
        
        # Test a private IP not in ALLOWED_IPS (10.0.0.1)
        with pytest.raises(ValueError, match="SSRF blocked"):
            engine.get_metadata("https://10.0.0.1/meta-data")
        
        # Test AWS Metadata IP (169.254.169.254)
        with pytest.raises(ValueError, match="SSRF blocked"):
            engine.get_metadata("https://169.254.169.254/meta-data")

    def test_ssrf_allows_allowed_ips(self):
        # 127.0.0.1 is in default ALLOWED_IPS
        engine = VfsStorageEngine()
        
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = json.dumps({"schema_version": "2.0"}).encode()
        
        with patch('ursinas_core.vfs_engine.urlopen') as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value = mock_resp
            engine.get_metadata("https://127.0.0.1/manifest.json")
            mock_urlopen.assert_called_once()
            
    def test_ssrf_allows_public_ips(self):
        engine = VfsStorageEngine()
        
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = json.dumps({"schema_version": "2.0"}).encode()
        
        with patch('ursinas_core.vfs_engine.urlopen') as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value = mock_resp
            # Example public domain
            engine.get_metadata("https://example.com/manifest.json")
            mock_urlopen.assert_called_once()


class TestRangeDoS:
    def test_range_honored_206(self):
        # Mock 206 Partial Content
        mock_resp = MagicMock()
        mock_resp.status = 206
        mock_resp.read.side_effect = lambda size=-1: b'A' * size if size > 0 else b'A' * 10
        
        with patch('ursinas_core.vfs_engine.urlopen') as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value = mock_resp
            data = _http_get_range("https://example.com/data", start=10, end=19)
            assert len(data) == 10
            
    def test_range_ignored_200_skip(self):
        # Mock 200 OK
        # Server ignored Range, returning full data. We should skip 'start' bytes and return expected_len
        # So we expect multiple read calls: read(skip_size), then read(expected_len)
        mock_resp = MagicMock()
        mock_resp.status = 200
        
        # Generator for side_effect to simulate read()
        def mock_read(size=-1):
            return b'A' * min(size, 8 * 1024 * 1024) if size > 0 else b''
            
        mock_resp.read.side_effect = mock_read
        
        with patch('ursinas_core.vfs_engine.urlopen') as mock_urlopen:
            mock_urlopen.return_value.__enter__.return_value = mock_resp
            data = _http_get_range("https://example.com/data", start=1000, end=1009)
            assert len(data) == 10

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
