# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Environment Setup
```bash
# Create and activate virtual environment
python -m venv book_recommendation_venv
source book_recommendation_venv/bin/activate

# Install required packages
pip install pandas numpy matplotlib seaborn plotly scipy
```

### Running Analysis and Models
```bash
# Run methodology validation (validates corrected train/test split)
python code/testing/methodology_validation.py

# Run comprehensive analysis (main analysis runner)
python code/analysis/comprehensive_corrected_analysis.py

# Run individual model components
python code/models/baseline/baseline_model.py
python code/models/collaborative_filtering/item_based/item_based_collaborative_filtering.py
```

### Data Analysis
```bash
# Run EDA scripts
python code/eda/run_analysis.py
python code/eda/data_quality/phase1_data_quality.py
python code/eda/user_behavior/phase2_user_behavior.py
python code/eda/comprehensive/final_comprehensive_analysis.py
```

## Architecture Overview

### Core System Components
The codebase implements a book recommendation system with dual evaluation framework:

1. **Cold Start Evaluation**: User-based train/test split for new platform users (28.2% baseline precision@10)
2. **Warm Start Evaluation**: Per-user rating split for existing users with personalized recommendations (6.6% baseline precision@10)

### Critical Implementation Files
- `code/models/corrected_implementation.py` - **MAIN CORRECTED SYSTEM** containing both baseline and item-based collaborative filtering with fixed train/test split methodology
- `code/testing/methodology_validation.py` - Validates corrected methodology works properly
- `code/analysis/comprehensive_corrected_analysis.py` - Main analysis orchestrator

### Data Architecture
- **Dataset**: goodbooks-10k (53,424 users, 10,000 books, 5,976,479 ratings)
- **Data Location**: `data_goodbooks_10k/` directory
- **Results Output**: `results/` directory with timestamped subdirectories

### Model Implementations
- **Baseline**: Popularity-based recommender with weighted scoring (quality + popularity)
- **Item-Based CF**: Collaborative filtering using cosine similarity between books
- **User-Based CF**: Collaborative filtering using user similarity patterns

### Key Fix Applied
The repository contains a critical fix for train/test methodology:
- **Problem**: Original implementation sorted by `book_id` before splitting, causing zero precision
- **Solution**: Proper random shuffle of user ratings before train/test split
- **Files**: Use `corrected_implementation.py` instead of individual model files

### Directory Structure
- `code/models/` - Algorithm implementations (use `corrected_implementation.py`)
- `code/testing/` - Validation and debugging scripts
- `code/analysis/` - Analysis orchestration and evaluation
- `code/eda/` - Exploratory data analysis scripts
- `results/` - Generated outputs (tables, visualizations, reports)
- `specs/` - Project specifications and strategy documents

### Expected Performance
With corrected methodology:
- **Baseline precision@10**: 5-15% (warm start), ~28% (cold start)
- **Item-CF precision@10**: 8-20% (needs optimization)
- **Training time**: ~26 seconds for item-based CF
- **Memory usage**: ~762MB for similarity matrix computation

## Working with This Codebase

### Running the Complete Analysis
1. Activate virtual environment: `source book_recommendation_venv/bin/activate`
2. Validate methodology: `python code/testing/methodology_validation.py`
3. Run full analysis: `python code/analysis/comprehensive_corrected_analysis.py`
4. Check results in `results/corrected_analysis_[timestamp]/`

### Model Development
Always use `code/models/corrected_implementation.py` as the base - it contains the fixed train/test split logic. Legacy individual model files may still contain the book_id sorting issue.

### Data Processing
The system handles 6M+ ratings efficiently through:
- Memory-efficient sparse matrix operations
- Modular processing pipeline
- Comprehensive validation at each step

### Testing Strategy
The codebase uses a dual evaluation framework testing both cold-start (new users) and warm-start (existing users) scenarios, which is critical for real-world recommendation system performance.