# Debugging and Evaluation Insights (21/08/2025)

## Major Findings

### 1. Train/Test Split Bug Discovery
- **Problem**: Precision consistently showing 0.0000%
- **Root Cause**: Train/test split was sorting by `book_id` before splitting, creating artificial separation
- **Impact**: Training data contained low `book_id`s, test data had high `book_id`s
- **Fix**: Implemented random shuffle before splitting (`user_ratings.sample(frac=1, random_state=42)`)

### 2. Dual Evaluation Framework
- **Cold Start Scenario**:
  - Users with no training history
  - Baseline achieves 28.2% precision
  - More lenient evaluation (any highly-rated book counts)
  - Useful for new user recommendations
- **Warm Start Scenario**:
  - Users with partial training history
  - Baseline achieves 6.6% precision
  - Stricter evaluation
  - More realistic for existing users

### 3. Performance Optimization Insights
- Training is surprisingly fast (< 1 min)
- Evaluation was the bottleneck
- Added progress tracking and sampling parameters
- Implemented `max_candidates` and `max_users` for controlled evaluation

### 4. Model Architecture Decisions
- Skipped User-Based CF due to scalability issues
- Chose Item-Based CF over Matrix Factorization despite slower inference
- Reasons:
  - Better explainability
  - More stable results
  - Easier to update with new ratings

## Code Structure Improvements

### 1. Corrected Implementation
```python
def create_corrected_train_test_split(ratings_df, test_ratio=0.2):
    """Create CORRECTED train/test split with proper random sampling."""
    train_data = []
    test_data = []
    user_groups = ratings_df.groupby('user_id')
    
    for user_id, user_ratings in user_groups:
        # ✅ FIXED: Random shuffle instead of sorting by book_id
        user_ratings = user_ratings.sample(frac=1, random_state=42)
        n_ratings = len(user_ratings)
        
        if n_ratings < 10:  # Skip users with too few ratings
            train_data.append(user_ratings)
            continue
            
        n_test = max(2, int(n_ratings * test_ratio))
        n_test = min(n_test, n_ratings - 5)  # Ensure at least 5 for train
        
        train_data.append(user_ratings.iloc[:-n_test])
        test_data.append(user_ratings.iloc[-n_test:])
```

### 2. Evaluation Methods
- Maintained both evaluation approaches:
  1. Original method (cold start)
  2. Corrected method (warm start)
- Added detailed progress tracking
- Implemented simple visual testing with 20 random examples

## Documentation Updates
1. Updated `model_training_strategy.md` with dual evaluation framework
2. Added specific model details to `experiment_results_tracking.csv`
3. Enhanced `data_driven_testing_strategy.md` with visual testing
4. Updated README with new findings and clarifications

## Next Steps
1. Tune Item-Based CF parameters
2. Evaluate Item-Based CF in cold start scenario
3. Implement Matrix Factorization (SVD/NMF)
4. Explore hybrid approaches
5. Consider deep learning methods
6. Optimize for production deployment

## Key Metrics Summary
| Scenario    | Baseline | Item-Based CF |
|------------|----------|---------------|
| Cold Start | 28.2%    | TBD          |
| Warm Start | 6.6%     | 8.9%         |

## Lessons Learned
1. Always validate train/test split methodology
2. Implement progress tracking for long-running operations
3. Maintain multiple evaluation scenarios
4. Document assumptions and decisions
5. Use simple visual testing alongside metrics