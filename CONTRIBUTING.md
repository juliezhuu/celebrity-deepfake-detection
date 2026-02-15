# Contributing to Celebrity Deepfake Detection

Thank you for your interest in contributing to this project! This document provides guidelines and information for contributors.

## 🚀 Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/your-username/celebrity-deepfake-detection.git`
3. Create a feature branch: `git checkout -b feature/your-feature-name`
4. Install dependencies: `pip install -r requirements.txt`

## 📁 Project Structure

- **`src/`** — Core Python modules (model, data, training, explainability)
- **`Notebooks/`** — Jupyter notebooks for the full pipeline
- **`assets/`** — Images, diagrams, and visualizations for documentation
- **`data/`** — Dataset directory (not tracked by git)

## 🧪 Development Guidelines

### Code Style
- Follow PEP 8 conventions
- Use type hints for function signatures
- Include docstrings for all public functions and classes

### Notebooks
- Keep notebooks clean and well-documented with markdown cells
- Clear outputs before committing
- Use the modular `src/` package for reusable code

### Commits
- Use clear, descriptive commit messages
- Reference issues when applicable

## 📊 Adding New Explainability Methods

If you'd like to add a new visualization technique (e.g., SHAP, LIME, or layer-wise relevance propagation):

1. Add the implementation to `src/explainability.py`
2. Create a demonstration in `Notebooks/04_explainability.ipynb`
3. Include sample visualizations in `assets/`

## 🐛 Reporting Issues

When reporting bugs, please include:
- Python and package versions
- Steps to reproduce the issue
- Expected vs. actual behavior
- Any error messages or stack traces

## 📄 License

By contributing, you agree that your contributions will be licensed under the MIT License.
