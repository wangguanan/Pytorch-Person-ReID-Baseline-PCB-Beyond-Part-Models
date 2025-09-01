"""
Shared pytest fixtures for the Person ReID testing suite.
"""
import os
import tempfile
import shutil
from pathlib import Path
import pytest
from unittest.mock import Mock, MagicMock


@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing."""
    temp_path = tempfile.mkdtemp()
    yield temp_path
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def temp_file():
    """Create a temporary file for testing."""
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        temp_path = tmp.name
    yield temp_path
    try:
        os.unlink(temp_path)
    except FileNotFoundError:
        pass


@pytest.fixture
def mock_config():
    """Mock configuration object for testing."""
    config = Mock()
    config.cuda = 'cuda'
    config.mode = 'train'
    config.output_path = '/tmp/test_output'
    config.market_path = '/tmp/market'
    config.duke_path = '/tmp/duke'
    config.train_dataset = 'market'
    config.test_dataset = 'market'
    config.image_size = [384, 192]
    config.mis_align_ratio = 0.05
    config.use_rea = True
    config.p = 18
    config.k = 4
    config.part_num = 6
    config.pid_num = 751
    config.margin = 0.3
    config.milestones = [50, 80, 100]
    config.base_learning_rate = 0.5
    config.total_train_epochs = 120
    config.auto_resume_training_from_lastest_steps = True
    config.max_save_model_num = 1
    config.resume_test_model = '/path/to/model.pth'
    config.test_mode = 'inter-camera'
    config.resume_visualize_model = '/path/to/model.pkl'
    config.visualize_dataset = 'market'
    config.visualize_mode = 'inter-camera'
    config.visualize_output_path = '/tmp/visualization'
    return config


@pytest.fixture
def mock_dataset_paths(temp_dir):
    """Create mock dataset directory structure."""
    market_path = Path(temp_dir) / "market"
    duke_path = Path(temp_dir) / "duke"
    
    # Create basic directory structure
    for dataset_path in [market_path, duke_path]:
        dataset_path.mkdir(exist_ok=True)
        (dataset_path / "bounding_box_train").mkdir(exist_ok=True)
        (dataset_path / "bounding_box_test").mkdir(exist_ok=True)
        (dataset_path / "query").mkdir(exist_ok=True)
    
    return {
        'market': str(market_path),
        'duke': str(duke_path)
    }


@pytest.fixture
def mock_model():
    """Mock neural network model for testing."""
    model = MagicMock()
    model.eval.return_value = model
    model.train.return_value = model
    model.cuda.return_value = model
    model.parameters.return_value = []
    return model


@pytest.fixture
def mock_dataloader():
    """Mock dataloader for testing."""
    loader = MagicMock()
    loader.__iter__ = MagicMock(return_value=iter([]))
    loader.__len__ = MagicMock(return_value=0)
    return loader


@pytest.fixture
def mock_optimizer():
    """Mock optimizer for testing."""
    optimizer = MagicMock()
    optimizer.zero_grad = MagicMock()
    optimizer.step = MagicMock()
    optimizer.state_dict = MagicMock(return_value={})
    optimizer.load_state_dict = MagicMock()
    return optimizer


@pytest.fixture
def mock_logger():
    """Mock logger for testing."""
    logger = MagicMock()
    logger.info = MagicMock()
    logger.error = MagicMock()
    logger.warning = MagicMock()
    return logger


@pytest.fixture(autouse=True)
def reset_environment():
    """Reset environment variables before each test."""
    original_env = os.environ.copy()
    yield
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture
def sample_image_tensor():
    """Create a sample image tensor for testing."""
    try:
        import torch
        return torch.randn(3, 384, 192)
    except ImportError:
        # If torch is not available, return None
        return None


@pytest.fixture
def sample_batch():
    """Create a sample batch of data for testing."""
    try:
        import torch
        return {
            'images': torch.randn(32, 3, 384, 192),
            'pids': torch.randint(0, 751, (32,)),
            'camids': torch.randint(0, 6, (32,))
        }
    except ImportError:
        return {
            'images': None,
            'pids': list(range(32)),
            'camids': list(range(32))
        }