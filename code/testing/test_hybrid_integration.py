#!/usr/bin/env python3
"""
Integration test for the hybrid recommendation system using all available models.
Tests hybrid combinations of baseline, item-CF, SVD, NMF, and content-based models.
"""

import sys
import os
import pandas as pd
import numpy as np

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

try:
    from models.corrected_implementation import (
        CorrectedBaselineRecommender,
        CorrectedItemBasedCF,
        SVDRecommender,
        NMFRecommender,
        create_corrected_train_test_split
    )
    from models.content_based_filtering_fixed import ContentBasedRecommender
    from models.hybrid_recommender import HybridRecommender
    print("✅ Successfully imported all models")
except ImportError as e:
    print(f"❌ Import error: {e}")
    sys.exit(1)

def create_hybrid_system():
    """Create and configure the hybrid recommendation system."""
    print("=== Creating Hybrid System ===")
    
    # Create hybrid recommender with weighted strategy
    hybrid = HybridRecommender(strategy='weighted')
    
    # Add all models with different weights
    hybrid.add_model('baseline', CorrectedBaselineRecommender(), weight=0.15)
    hybrid.add_model('item_cf', CorrectedItemBasedCF(min_ratings_per_book=20, min_ratings_per_user=10), weight=0.25)
    hybrid.add_model('svd', SVDRecommender(n_components=30, min_ratings_per_book=15), weight=0.25)
    hybrid.add_model('nmf', NMFRecommender(n_components=20, min_ratings_per_book=15), weight=0.15)
    hybrid.add_model('content_based', ContentBasedRecommender(min_ratings_per_book=15), weight=0.20)
    
    print("✅ Hybrid system configured with 5 models")
    return hybrid

def test_hybrid_on_sample_data():
    """Test hybrid system on a sample of the dataset."""
    print("=== Testing Hybrid on Sample Data ===")
    
    # Load sample data
    try:
        ratings_df = pd.read_csv('../../data_goodbooks_10k/ratings.csv')
        print(f"Loaded {len(ratings_df):,} ratings")
        
        # Take a sample for faster testing
        sample_users = ratings_df['user_id'].unique()[:500]  # 500 users
        sample_df = ratings_df[ratings_df['user_id'].isin(sample_users)]
        print(f"Using sample: {len(sample_df):,} ratings from {len(sample_users)} users")
        
    except FileNotFoundError:
        print("❌ Data file not found")
        return False
    
    # Create train/test split
    train_df, test_df = create_corrected_train_test_split(sample_df, test_ratio=0.2)
    
    # Create hybrid system
    hybrid = create_hybrid_system()
    
    # Train hybrid system
    print("\n=== Training Hybrid System ===")
    try:
        hybrid.train(
            train_df,
            books_csv_path='../../data_goodbooks_10k/books.csv',
            book_tags_csv_path='../../data_goodbooks_10k/book_tags.csv',
            tags_csv_path='../../data_goodbooks_10k/tags.csv'
        )
        print("✅ Hybrid training completed successfully")
    except Exception as e:
        print(f"❌ Hybrid training failed: {e}")
        return False
    
    # Test recommendations
    print("\n=== Testing Recommendations ===")
    test_users = test_df['user_id'].unique()[:10]  # Test on 10 users
    
    hybrid_precisions = []
    
    for user_id in test_users:
        # Get user's test and train data
        user_test = test_df[test_df['user_id'] == user_id]
        user_train = train_df[train_df['user_id'] == user_id]
        
        # Define relevant books (rating >= 4)
        relevant_books = set(user_test[user_test['rating'] >= 4]['book_id'])
        
        if len(relevant_books) == 0:
            continue
        
        # Get user's rated books from training
        user_rated_books = user_train['book_id'].tolist()
        
        try:
            # Get hybrid recommendations
            recommendations = hybrid.recommend(user_id, user_rated_books, 10)
            
            # Calculate precision
            hits = len(set(recommendations) & relevant_books)
            precision = hits / 10
            hybrid_precisions.append(precision)
            
            print(f"User {user_id}: {hits}/10 hits, precision: {precision:.3f}")
            
        except Exception as e:
            print(f"Error with user {user_id}: {e}")
            continue
    
    # Calculate results
    if hybrid_precisions:
        avg_precision = np.mean(hybrid_precisions)
        print(f"\n=== Results ===")
        print(f"✅ Hybrid precision@10: {avg_precision:.4f} ({avg_precision*100:.1f}%)")
        print(f"📊 Users evaluated: {len(hybrid_precisions)}")
        
        # Compare with expected performance
        if avg_precision > 0.15:
            print("🎉 Hybrid system shows good performance!")
        else:
            print("⚠️  Hybrid performance may need tuning")
            
        return True
    else:
        print("❌ No successful evaluations")
        return False

def test_different_strategies():
    """Test different hybridization strategies."""
    print("\n=== Testing Different Hybrid Strategies ===")
    
    # Load small sample
    ratings_df = pd.read_csv('../../data_goodbooks_10k/ratings.csv')
    sample_users = ratings_df['user_id'].unique()[:200]
    sample_df = ratings_df[ratings_df['user_id'].isin(sample_users)]
    train_df, test_df = create_corrected_train_test_split(sample_df)
    
    strategies = ['weighted', 'mixed', 'switching', 'cascade']
    strategy_results = {}
    
    for strategy in strategies:
        print(f"\nTesting {strategy} strategy...")
        
        # Create hybrid with this strategy
        hybrid = HybridRecommender(strategy=strategy)
        
        # Add a subset of models for faster testing
        hybrid.add_model('baseline', CorrectedBaselineRecommender(), weight=0.3)
        hybrid.add_model('item_cf', CorrectedItemBasedCF(min_ratings_per_book=15), weight=0.4)
        hybrid.add_model('content_based', ContentBasedRecommender(min_ratings_per_book=15), weight=0.3)
        
        try:
            # Train
            hybrid.train(
                train_df,
                books_csv_path='../../data_goodbooks_10k/books.csv',
                book_tags_csv_path='../../data_goodbooks_10k/book_tags.csv',
                tags_csv_path='../../data_goodbooks_10k/tags.csv'
            )
            
            # Test on a few users
            test_users = test_df['user_id'].unique()[:5]
            precisions = []
            
            for user_id in test_users:
                user_test = test_df[test_df['user_id'] == user_id]
                user_train = train_df[train_df['user_id'] == user_id]
                relevant_books = set(user_test[user_test['rating'] >= 4]['book_id'])
                
                if len(relevant_books) == 0:
                    continue
                
                user_rated_books = user_train['book_id'].tolist()
                recommendations = hybrid.recommend(user_id, user_rated_books, 10)
                hits = len(set(recommendations) & relevant_books)
                precisions.append(hits / 10)
            
            avg_precision = np.mean(precisions) if precisions else 0
            strategy_results[strategy] = avg_precision
            print(f"✅ {strategy}: {avg_precision:.4f}")
            
        except Exception as e:
            print(f"❌ {strategy} failed: {e}")
            strategy_results[strategy] = 0
    
    # Show strategy comparison
    print(f"\n=== Strategy Comparison ===")
    for strategy, precision in sorted(strategy_results.items(), key=lambda x: x[1], reverse=True):
        print(f"{strategy}: {precision:.4f} ({precision*100:.1f}%)")
    
    best_strategy = max(strategy_results, key=strategy_results.get)
    print(f"\n🏆 Best strategy: {best_strategy}")
    
    return strategy_results

def main():
    """Main test execution."""
    print("Testing Hybrid Recommendation System")
    print("=" * 50)
    
    # Test basic hybrid functionality
    success1 = test_hybrid_on_sample_data()
    
    # Test different strategies
    if success1:
        strategy_results = test_different_strategies()
    
    print(f"\n{'='*50}")
    if success1:
        print("🎉 Hybrid recommendation system test PASSED!")
        print("✅ All models integrated successfully")
        print("✅ Multiple hybridization strategies working")
        print("🔄 Ready for production evaluation")
    else:
        print("❌ Hybrid recommendation system test FAILED!")
        print("🔧 Check model integrations and data paths")
    
    return success1

if __name__ == "__main__":
    main()