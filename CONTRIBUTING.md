# Contributing to Recommendation System

Thank you for your interest in contributing to this project! We welcome contributions from the community.

## How to Contribute

### Reporting Bugs

If you find a bug, please open an issue on GitHub with:
- A clear description of the problem
- Steps to reproduce the issue
- Expected vs actual behavior
- Your environment (OS, Python version, package versions)
- Any relevant error messages or logs

### Suggesting Enhancements

Enhancement suggestions are welcome! Please open an issue with:
- A clear description of the feature
- Why this feature would be useful
- Examples of how it would work
- Any implementation ideas you have

### Pull Requests

1. **Fork the repository** and create your branch from `main`
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes**
   - Write clear, documented code
   - Follow the existing code style
   - Add tests for new functionality
   - Update documentation as needed

3. **Test your changes**
   ```bash
   # Run tests
   pytest tests/
   
   # Check code style
   black src/ tests/ examples/
   flake8 src/ tests/ examples/
   ```

4. **Commit your changes**
   ```bash
   git commit -m "Add feature: description of your changes"
   ```

5. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```

6. **Open a Pull Request**
   - Provide a clear description of your changes
   - Reference any related issues
   - Ensure all tests pass

## Development Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/recommendation-system.git
   cd recommendation-system
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

4. **Install development dependencies**
   ```bash
   pip install pytest pytest-cov black flake8 mypy
   ```

## Code Style Guidelines

### Python Code Style

We follow PEP 8 with some modifications:

- **Line length**: 88 characters (Black default)
- **Imports**: Group into standard library, third-party, and local
- **Docstrings**: Use Google style docstrings
- **Type hints**: Use type hints for function signatures

Example:
```python
def recommend(
    self,
    user_id: int,
    top_k: int = 10,
    exclude_seen: bool = True
) -> np.ndarray:
    """
    Generate recommendations for a user.
    
    Args:
        user_id: User identifier
        top_k: Number of recommendations
        exclude_seen: Whether to exclude seen items
        
    Returns:
        Array of recommended item IDs
        
    Raises:
        ValueError: If user_id is invalid
    """
    pass
```

### Documentation

- All public functions must have docstrings
- Include examples in docstrings when helpful
- Update README.md for significant changes
- Add comments for complex logic

### Testing

- Write unit tests for new features
- Aim for >80% code coverage
- Test edge cases and error conditions
- Use descriptive test names

Example:
```python
def test_recommendation_excludes_seen_items():
    """Test that seen items are excluded from recommendations"""
    # Setup
    recommender = create_test_recommender()
    recommender.update_user_history(user_id=0, item_ids=[1, 2, 3])
    
    # Execute
    recs = recommender.recommend(user_id=0, top_k=10)
    
    # Assert
    assert 1 not in recs
    assert 2 not in recs
    assert 3 not in recs
```

## Commit Message Guidelines

Use clear, descriptive commit messages:

- **feat**: A new feature
- **fix**: A bug fix
- **docs**: Documentation changes
- **style**: Code style changes (formatting, etc.)
- **refactor**: Code refactoring
- **test**: Adding or updating tests
- **chore**: Maintenance tasks

Examples:
```
feat: Add hybrid recommendation model
fix: Handle edge case in similarity computation
docs: Update API documentation for encoders
test: Add tests for batch recommendations
```

## Review Process

1. All PRs require at least one review
2. Automated tests must pass
3. Code coverage should not decrease
4. Documentation must be updated
5. Changes should align with project goals

## Questions?

If you have questions, feel free to:
- Open an issue for discussion
- Contact the maintainers
- Join our community chat (if available)

## Code of Conduct

Be respectful and inclusive. We value contributions from everyone and strive to maintain a welcoming community.

Thank you for contributing! 🎉
