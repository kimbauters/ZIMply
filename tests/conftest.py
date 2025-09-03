"""Shared pytest fixtures for ZIMply testing."""

import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch
import pytest


@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def temp_file():
    """Create a temporary file for testing."""
    fd, temp_path = tempfile.mkstemp()
    os.close(fd)  # Close file descriptor but keep file
    yield Path(temp_path)
    if os.path.exists(temp_path):
        os.unlink(temp_path)


@pytest.fixture
def mock_zim_file(temp_file):
    """Create a mock ZIM file for testing."""
    # Create a minimal ZIM-like file structure for testing
    temp_file.write_bytes(b'\x5a\x49\x4d\x04')  # ZIM magic bytes
    return temp_file


@pytest.fixture
def sample_zim_data():
    """Provide sample ZIM file data for testing."""
    return {
        'title': 'Test Article',
        'url': 'A/Test_Article.html',
        'content': '<html><body><h1>Test Article</h1><p>Test content</p></body></html>',
        'mimetype': 'text/html',
        'namespace': 'A'
    }


@pytest.fixture
def mock_falcon_app():
    """Create a mock Falcon application for testing."""
    with patch('falcon.App') as mock_app:
        mock_instance = Mock()
        mock_app.return_value = mock_instance
        yield mock_instance


@pytest.fixture
def mock_gevent_server():
    """Create a mock gevent server for testing."""
    with patch('gevent.pywsgi.WSGIServer') as mock_server:
        mock_instance = Mock()
        mock_server.return_value = mock_instance
        yield mock_instance


@pytest.fixture
def mock_sqlite_connection():
    """Create a mock SQLite connection for testing."""
    with patch('sqlite3.connect') as mock_connect:
        mock_conn = Mock()
        mock_cursor = Mock()
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        yield mock_conn, mock_cursor


@pytest.fixture
def mock_logger():
    """Create a mock logger for testing."""
    with patch('logging.getLogger') as mock_get_logger:
        mock_logger_instance = Mock()
        mock_get_logger.return_value = mock_logger_instance
        yield mock_logger_instance


@pytest.fixture
def environment_variables():
    """Manage environment variables for testing."""
    original_env = dict(os.environ)
    
    def set_env(**kwargs):
        for key, value in kwargs.items():
            os.environ[key] = str(value)
    
    def clear_env():
        os.environ.clear()
        os.environ.update(original_env)
    
    yield set_env
    clear_env()


@pytest.fixture
def mock_file_system():
    """Mock file system operations for testing."""
    with patch('os.path.exists') as mock_exists, \
         patch('os.path.isfile') as mock_isfile, \
         patch('os.path.isdir') as mock_isdir, \
         patch('os.listdir') as mock_listdir:
        
        mock_exists.return_value = True
        mock_isfile.return_value = True
        mock_isdir.return_value = False
        mock_listdir.return_value = []
        
        yield {
            'exists': mock_exists,
            'isfile': mock_isfile,
            'isdir': mock_isdir,
            'listdir': mock_listdir
        }


@pytest.fixture
def capture_logs(caplog):
    """Capture and provide access to log messages."""
    import logging
    caplog.set_level(logging.DEBUG)
    return caplog


@pytest.fixture
def mock_compression():
    """Mock compression libraries for testing."""
    with patch('lzma.decompress') as mock_lzma, \
         patch('zstandard.ZstdDecompressor') as mock_zstd:
        
        mock_lzma.return_value = b'decompressed content'
        mock_zstd_instance = Mock()
        mock_zstd_instance.decompress.return_value = b'decompressed content'
        mock_zstd.return_value = mock_zstd_instance
        
        yield {
            'lzma': mock_lzma,
            'zstd': mock_zstd,
            'zstd_instance': mock_zstd_instance
        }


@pytest.fixture(autouse=True)
def reset_imports():
    """Reset module imports between tests to avoid state pollution."""
    import sys
    modules_to_reload = [mod for mod in sys.modules.keys() if mod.startswith('zimply')]
    
    yield
    
    # Clean up modules after test
    for module in modules_to_reload:
        if module in sys.modules:
            del sys.modules[module]


@pytest.fixture
def mock_network():
    """Mock network-related operations."""
    with patch('socket.socket') as mock_socket:
        mock_socket_instance = Mock()
        mock_socket.return_value = mock_socket_instance
        yield mock_socket_instance