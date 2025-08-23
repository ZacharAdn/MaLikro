# Results Directory Organization

This directory contains all analysis results, model outputs, and visualizations from the book recommendation system project, organized into logical subdirectories.

## Directory Structure

### 🤖 `models/` - Model Results & Outputs
Results and outputs from trained recommendation models.

- **`baseline/`** - Baseline model results *(empty - to be populated)*
  
- **`collaborative_filtering/`** - Collaborative filtering model results
  - **`user_based/`** - User-based CF results *(empty - to be populated)*
  - **`item_based/`** - Item-based CF results
    - `item_based_cf_final/` - Final item-based CF model results
      - `summary_report.md` - Model performance summary
      - `tables/` - Performance metrics and statistics
        - `algorithm_comparison.csv` - Comparison with other algorithms
        - `recommendation_examples.csv` - Sample recommendations
        - `similarity_statistics.csv` - Item similarity statistics
      - `visualizations/` - Model performance charts
        - `performance_comparison.png` - Performance vs other models
        - `recommendation_analysis.png` - Recommendation quality analysis
        - `similarity_analysis.png` - Item similarity heatmaps

### 📈 `analysis/` - Analysis Results
Results from various analytical investigations.

- **`model_evaluation/`** - Model performance evaluation
  - `item_based_cf_analysis/` - Detailed item-based CF analysis
    - `tables/` - Analysis data tables *(empty)*
    - `visualizations/` - Analysis charts *(empty)*
    
- **`comprehensive/`** - Comprehensive analysis results
  - `final_comprehensive_analysis/` - Complete system analysis
    - `explanation_zero_precision.md` - Analysis of precision issues
    - `final_summary_report.md` - Overall findings summary
    - `tables/` - Comprehensive data analysis
      - `data_statistics.csv` - Dataset statistics
      - `recommendation_difficulty.csv` - Recommendation difficulty analysis
    - `visualizations/` - Comprehensive charts
      - `data_characteristics.png` - Dataset characteristics visualization
      - `recommendation_difficulty.png` - Difficulty analysis chart
      
- **`visualization/`** - Visual analysis results
  - `visual_testing_analysis/` - Visual testing and diagnosis
    - `diagnosis_report.txt` - Visual analysis findings
    - `tables/` - Visual analysis data
      - `detailed_examples.csv` - Detailed recommendation examples
      - `user_examples_summary.csv` - User behavior examples
    - `visualizations/` - Visual analysis charts
      - `comprehensive_analysis.png` - Complete visual analysis

### 📊 `eda/` - Exploratory Data Analysis *(to be restored)*
*Note: EDA results were lost during reorganization and need to be regenerated*

Expected structure:
- **`data_quality/`** - Data quality analysis results
  - `tables/` - Data quality metrics
  - `visualizations/` - Data quality charts
- **`user_behavior/`** - User behavior analysis
  - `tables/` - User behavior statistics
  - `visualizations/` - User behavior charts
- **`comprehensive/`** - Comprehensive EDA results
  - Complete exploratory analysis outputs

## File Types & Contents

### 📋 **Tables** (`.csv` files)
- Performance metrics and statistics
- Algorithm comparisons
- User and item statistics
- Recommendation examples

### 📊 **Visualizations** (`.png` files)  
- Performance comparison charts
- Data distribution plots
- Recommendation quality analysis
- User behavior visualizations

### 📄 **Reports** (`.md`, `.txt` files)
- Model summaries and findings
- Analysis explanations
- Performance evaluations
- Diagnostic reports

## Usage Guidelines

1. **Model Results**: Check `models/` for trained model outputs
2. **Performance Analysis**: Review `analysis/model_evaluation/` for metrics
3. **Comprehensive Insights**: See `analysis/comprehensive/` for overall findings
4. **Visual Analysis**: Use `analysis/visualization/` for charts and graphs
5. **EDA Results**: Will be stored in `eda/` when regenerated

## Current Status

### ✅ **Available Results**
- Item-based collaborative filtering final results
- Comprehensive analysis with visualizations
- Visual testing analysis
- Model performance comparisons

### ⚠️ **Missing Results**
- Baseline model results (directory exists but empty)
- User-based CF results (directory exists but empty) 
- EDA results (need to be regenerated)
- Some analysis tables (empty directories)

## Regeneration Notes

To restore missing results:
1. **EDA Results**: Run scripts from `code/eda/`
2. **Baseline Results**: Run `code/models/baseline/baseline_model.py`
3. **User-based CF**: Run scripts from `code/models/collaborative_filtering/user_based/`

## File Naming Conventions

- **Model outputs**: `model_name_results/`
- **Analysis results**: `analysis_type_analysis/`
- **Reports**: `summary_report.md`, `final_report.md`
- **Tables**: Descriptive names ending in `.csv`
- **Visualizations**: Descriptive names ending in `.png`

This organization makes it easy to:
- Find specific results quickly
- Understand the analysis pipeline
- Compare different model performances  
- Generate reports and presentations
- Track what analyses have been completed 