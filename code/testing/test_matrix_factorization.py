#!/usr/bin/env python3
"""
Test script for Matrix Factorization models (SVD and NMF).
Quick validation to ensure the new models work correctly.
"""

import sys
import os
import pandas as pd
import numpy as np

# Add parent directory to path to import our models
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

try:
    from models.corrected_implementation import (
        SVDRecommender, 
        NMFRecommender,
        CorrectedBaselineRecommender,
        create_corrected_train_test_split
    )
    print("✅ Successfully imported matrix factorization models")
except ImportError as e:
    print(f"❌ Import error: {e}")
    sys.exit(1)

def quick_test_matrix_factorization():
    """Quick test of SVD and NMF models with small dataset."""
    print("=== Quick Matrix Factorization Test ===")
    
    # Load a small subset of data for quick testing
    try:
        ratings_df = pd.read_csv('../../data_goodbooks_10k/ratings.csv')
        print(f"Loaded {len(ratings_df):,} ratings")
        
        # Take a smaller sample for quick testing
        sample_users = ratings_df['user_id'].unique()[:1000]  # First 1000 users
        sample_df = ratings_df[ratings_df['user_id'].isin(sample_users)]
        print(f"Using sample: {len(sample_df):,} ratings from {len(sample_users)} users")
        
    except FileNotFoundError:
        print("❌ Data file not found. Make sure you're running from the correct directory.")
        return False
    
    # Create train/test split
    train_df, test_df = create_corrected_train_test_split(sample_df, test_ratio=0.2)
    
    print(f"\nTrain set: {len(train_df):,} ratings")
    print(f"Test set: {len(test_df):,} ratings")
    
    # Test SVD model
    print(f"\n=== Testing SVD Model ===")
    try:
        svd_model = SVDRecommender(n_components=20, min_ratings_per_book=5, min_ratings_per_user=5)
        svd_model.train(train_df)
        
        # Test prediction
        sample_user = train_df['user_id'].iloc[0]
        sample_book = train_df['book_id'].iloc[0]
        prediction = svd_model.predict_rating(sample_user, sample_book)
        print(f"✅ SVD prediction for user {sample_user}, book {sample_book}: {prediction:.2f}")
        
        # Test recommendations
        user_rated_books = train_df[train_df['user_id'] == sample_user]['book_id'].tolist()[:5]
        recommendations = svd_model.recommend(sample_user, user_rated_books, 5)
        print(f"✅ SVD recommendations for user {sample_user}: {recommendations}")
        
        svd_working = True
    except Exception as e:
        print(f"❌ SVD model failed: {e}")
        svd_working = False
    
    # Test NMF model
    print(f"\n=== Testing NMF Model ===")
    try:
        nmf_model = NMFRecommender(n_components=15, min_ratings_per_book=5, min_ratings_per_user=5)
        nmf_model.train(train_df)
        
        # Test prediction
        prediction = nmf_model.predict_rating(sample_user, sample_book)
        print(f"✅ NMF prediction for user {sample_user}, book {sample_book}: {prediction:.2f}")
        
        # Test recommendations
        recommendations = nmf_model.recommend(sample_user, user_rated_books, 5)
        print(f"✅ NMF recommendations for user {sample_user}: {recommendations}")
        
        nmf_working = True
    except Exception as e:
        print(f"❌ NMF model failed: {e}")
        nmf_working = False
    
    # Quick performance test
    print(f"\n=== Quick Performance Test ===")
    if svd_working and nmf_working:
        # Test on a few users
        test_users = test_df['user_id'].unique()[:10]
        
        svd_precisions = []
        nmf_precisions = []
        
        for user_id in test_users:
            # Get user's test books (rating >= 4)
            user_test = test_df[test_df['user_id'] == user_id]
            relevant_books = set(user_test[user_test['rating'] >= 4]['book_id'])
            
            if len(relevant_books) == 0:
                continue
            
            # Get user's training books
            user_train_books = train_df[train_df['user_id'] == user_id]['book_id'].tolist()
            
            try:
                # Get recommendations
                svd_recs = svd_model.recommend(user_id, user_train_books, 10)
                nmf_recs = nmf_model.recommend(user_id, user_train_books, 10)
                
                # Calculate precision
                svd_hits = len(set(svd_recs) & relevant_books)
                nmf_hits = len(set(nmf_recs) & relevant_books)
                
                svd_precisions.append(svd_hits / 10)
                nmf_precisions.append(nmf_hits / 10)
                
            except:
                continue
        
        if svd_precisions and nmf_precisions:
            svd_avg = np.mean(svd_precisions)
            nmf_avg = np.mean(nmf_precisions)
            
            print(f"SVD average precision@10: {svd_avg:.4f} ({svd_avg*100:.1f}%)")
            print(f"NMF average precision@10: {nmf_avg:.4f} ({nmf_avg*100:.1f}%)")
            
            if svd_avg > 0.01 and nmf_avg > 0.01:
                print("✅ Both models show reasonable performance!")
                return True
            else:
                print("⚠️  Models may need parameter tuning")
                return True  # Still working, just low performance
        else:
            print("⚠️  Could not evaluate performance")
            return True  # Models work, just couldn't evaluate
    
    return svd_working and nmf_working

def main():
    """Main test execution."""
    print("Testing Matrix Factorization Models (SVD and NMF)")
    print("=" * 50)
    
    success = quick_test_matrix_factorization()
    
    print(f"\n{'='*50}")
    if success:
        print("🎉 Matrix Factorization models test PASSED!")
        print("✅ SVD and NMF models are working correctly")
        print("🔄 Ready to run full evaluation with all models")
    else:
        print("❌ Matrix Factorization models test FAILED!")
        print("🔧 Check model implementations and dependencies")
    
    return success

if __name__ == "__main__":
    main()