#!/usr/bin/env python3
"""
Visual Testing: 20 Random Examples - Hybrid Recommendation System
Implementation of the visual testing strategy from specs/data_driven_testing_strategy.md
"""

import sys
import os
import pandas as pd
import numpy as np
import time
from collections import Counter

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

try:
    from models.corrected_implementation import (
        CorrectedBaselineRecommender,
        CorrectedItemBasedCF,
        SVDRecommender,
        create_corrected_train_test_split
    )
    from models.content_based_filtering_fixed import ContentBasedRecommender
    from models.hybrid_recommender import HybridRecommender
    print("✅ Successfully imported all models")
except ImportError as e:
    print(f"❌ Import error: {e}")
    sys.exit(1)

def get_book_info(book_id, books_df):
    """Get readable book information."""
    try:
        book = books_df[books_df['book_id'] == book_id].iloc[0]
        return {
            'id': book_id,
            'title': book['title'][:50] + "..." if len(book['title']) > 50 else book['title'],
            'authors': book['authors'][:30] + "..." if len(book['authors']) > 30 else book['authors'],
            'avg_rating': book['average_rating'],
            'rating_count': book['ratings_count']
        }
    except:
        return {
            'id': book_id,
            'title': f'Book {book_id}',
            'authors': 'Unknown',
            'avg_rating': 0,
            'rating_count': 0
        }

def create_models():
    """Create and configure all models."""
    models = {}
    
    # Individual models
    models['Baseline'] = CorrectedBaselineRecommender()
    models['Item-CF'] = CorrectedItemBasedCF(min_ratings_per_book=15)
    models['SVD'] = SVDRecommender(n_components=30, min_ratings_per_book=15)
    models['Content'] = ContentBasedRecommender(min_ratings_per_book=15)
    
    # Hybrid system
    hybrid = HybridRecommender(strategy='weighted')
    hybrid.add_model('baseline', CorrectedBaselineRecommender(), weight=0.15)
    hybrid.add_model('item_cf', CorrectedItemBasedCF(min_ratings_per_book=15), weight=0.25)
    hybrid.add_model('svd', SVDRecommender(n_components=30, min_ratings_per_book=15), weight=0.30)
    hybrid.add_model('content', ContentBasedRecommender(min_ratings_per_book=15), weight=0.30)
    
    models['Hybrid'] = hybrid
    
    return models

def train_models(models, train_df):
    """Train all models."""
    print("Training all models...")
    
    for name, model in models.items():
        print(f"  Training {name}...")
        try:
            if name == 'Hybrid':
                model.train(
                    train_df,
                    books_csv_path='data_goodbooks_10k/books.csv',
                    book_tags_csv_path='data_goodbooks_10k/book_tags.csv',
                    tags_csv_path='data_goodbooks_10k/tags.csv'
                )
            elif name == 'Content':
                model.train(
                    train_df,
                    'data_goodbooks_10k/books.csv',
                    'data_goodbooks_10k/book_tags.csv',
                    'data_goodbooks_10k/tags.csv'
                )
            else:
                model.train(train_df)
            print(f"    ✅ {name} completed")
        except Exception as e:
            print(f"    ❌ {name} failed: {e}")
    
    return models

def analyze_user(user_id, train_df, test_df, models, books_df):
    """Analyze a single user and get recommendations from all models."""
    # Get user's training books
    user_train = train_df[train_df['user_id'] == user_id]
    user_test = test_df[test_df['user_id'] == user_id]
    
    if len(user_train) == 0 or len(user_test) == 0:
        return None
    
    # User profile
    user_rated_books = user_train['book_id'].tolist()
    avg_rating = user_train['rating'].mean()
    
    # Get favorite books
    top_rated = user_train.nlargest(3, 'rating')
    favorite_books = []
    for _, row in top_rated.iterrows():
        book_info = get_book_info(row['book_id'], books_df)
        book_info['user_rating'] = row['rating']
        favorite_books.append(book_info)
    
    # Test relevant books (rating >= 4)
    test_relevant = user_test[user_test['rating'] >= 4]['book_id'].tolist()
    
    # Get recommendations from each model
    recommendations = {}
    evaluations = {}
    
    for model_name, model in models.items():
        try:
            recs = model.recommend(user_id, user_rated_books, 10)
            
            # Get book details
            rec_books = [get_book_info(book_id, books_df) for book_id in recs]
            
            # Calculate metrics
            hits = len(set(recs) & set(test_relevant))
            precision = hits / 10 if recs else 0
            
            recommendations[model_name] = rec_books[:5]  # Top 5 for display
            evaluations[model_name] = {
                'precision': precision,
                'hits': hits
            }
            
        except Exception as e:
            recommendations[model_name] = []
            evaluations[model_name] = {'precision': 0, 'hits': 0}
    
    return {
        'user_id': user_id,
        'profile': {
            'books_count': len(user_train),
            'avg_rating': avg_rating,
            'favorites': favorite_books
        },
        'test_relevant': [get_book_info(book_id, books_df) for book_id in test_relevant],
        'recommendations': recommendations,
        'evaluations': evaluations
    }

def run_visual_testing():
    """Main visual testing execution."""
    print("Visual Testing: 20 Random Examples - Hybrid System")
    print("=" * 60)
    
    # Load data
    print("Loading data...")
    ratings_df = pd.read_csv('data_goodbooks_10k/ratings.csv')
    books_df = pd.read_csv('data_goodbooks_10k/books.csv')
    
    # Sample for faster testing
    sample_users = ratings_df['user_id'].unique()[:1000]
    sample_df = ratings_df[ratings_df['user_id'].isin(sample_users)]
    
    print(f"Using {len(sample_df):,} ratings from {len(sample_users)} users")
    
    # Create train/test split
    train_df, test_df = create_corrected_train_test_split(sample_df)
    
    # Create and train models
    models = create_models()
    models = train_models(models, train_df)
    
    # Select test users
    test_users = test_df['user_id'].unique()
    train_users = train_df['user_id'].unique()
    common_users = list(set(test_users) & set(train_users))
    
    # Filter for users with sufficient data
    eligible_users = []
    for user_id in common_users:
        train_count = len(train_df[train_df['user_id'] == user_id])
        test_count = len(test_df[test_df['user_id'] == user_id])
        if train_count >= 10 and test_count >= 3:
            eligible_users.append(user_id)
    
    # Random selection of 20 users
    np.random.seed(42)
    selected_users = np.random.choice(eligible_users, min(20, len(eligible_users)), replace=False)
    
    print(f"\nTesting on {len(selected_users)} users...")
    
    # Analyze each user
    results = []
    model_performances = {name: [] for name in models.keys()}
    
    for i, user_id in enumerate(selected_users, 1):
        print(f"\n[{i:2d}/20] User {user_id}")
        
        result = analyze_user(user_id, train_df, test_df, models, books_df)
        if result:
            results.append(result)
            
            # Collect performance metrics
            for model_name, evaluation in result['evaluations'].items():
                model_performances[model_name].append(evaluation['precision'])
            
            # Print user summary
            profile = result['profile']
            print(f"  Profile: {profile['books_count']} books, {profile['avg_rating']:.1f} avg rating")
            print(f"  Relevant test books: {len(result['test_relevant'])}")
            
            # Print model performances
            for model_name, evaluation in result['evaluations'].items():
                print(f"    {model_name}: {evaluation['precision']:.3f} ({evaluation['hits']}/10)")
    
    # Create summary report
    print(f"\n{'='*60}")
    print("VISUAL TESTING SUMMARY")
    print(f"{'='*60}")
    
    print(f"\nAnalyzed {len(results)} users successfully")
    print("\nModel Performance Comparison:")
    print("Model        | Avg Precision | Std Dev | Min   | Max")
    print("-------------|---------------|---------|-------|-------")
    
    summary_stats = {}
    for model_name, precisions in model_performances.items():
        if precisions:
            avg_prec = np.mean(precisions)
            std_prec = np.std(precisions)
            min_prec = np.min(precisions)
            max_prec = np.max(precisions)
            
            summary_stats[model_name] = {
                'avg': avg_prec,
                'std': std_prec,
                'min': min_prec,
                'max': max_prec
            }
            
            print(f"{model_name:12s} | {avg_prec:13.4f} | {std_prec:7.4f} | {min_prec:.3f} | {max_prec:.3f}")
    
    # Find best model
    if summary_stats:
        best_model = max(summary_stats.keys(), key=lambda k: summary_stats[k]['avg'])
        best_score = summary_stats[best_model]['avg']
        
        print(f"\n🏆 Best Model: {best_model}")
        print(f"📈 Best Performance: {best_score:.4f} precision@10")
        
        # Calculate improvement over baseline
        baseline_score = summary_stats.get('Baseline', {}).get('avg', 0)
        if baseline_score > 0:
            improvement = (best_score / baseline_score - 1) * 100
            print(f"📊 Improvement over Baseline: {improvement:.1f}%")
    
    # Show detailed examples
    print(f"\n{'='*60}")
    print("DETAILED EXAMPLES (First 5 Users)")
    print(f"{'='*60}")
    
    for i, result in enumerate(results[:5], 1):
        user_id = result['user_id']
        profile = result['profile']
        
        print(f"\n--- Example {i}: User {user_id} ---")
        print(f"Profile: {profile['books_count']} books rated, {profile['avg_rating']:.1f} avg rating")
        
        print("Favorite Books:")
        for book in profile['favorites']:
            print(f"  • {book['title']} (rated {book['user_rating']}/5)")
        
        print("Test Books They Liked:")
        for book in result['test_relevant'][:3]:
            print(f"  • {book['title']}")
        
        print("Recommendations Comparison:")
        for model_name, rec_books in result['recommendations'].items():
            evaluation = result['evaluations'][model_name]
            top_recs = [book['title'] for book in rec_books[:3]]
            print(f"  {model_name}: {evaluation['precision']:.3f} precision | {'; '.join(top_recs)}")
    
    print(f"\n{'='*60}")
    print("✅ Visual Testing Complete!")
    print(f"The {best_model if 'best_model' in locals() else 'Hybrid'} system shows the best performance.")
    print(f"{'='*60}")
    
    return results, summary_stats

if __name__ == "__main__":
    results, stats = run_visual_testing()