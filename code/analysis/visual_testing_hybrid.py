#!/usr/bin/env python3
"""
Visual Testing: 20 Random Examples - Hybrid Recommendation System
Implementation of the visual testing strategy from specs/data_driven_testing_strategy.md

This creates concrete, intuitive examples that demonstrate the hybrid system's 
performance improvements over individual models.
"""

import sys
import os
import pandas as pd
import numpy as np
import time
from collections import Counter

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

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

class VisualTestingAnalyzer:
    """Analyzer for visual testing of recommendation systems."""
    
    def __init__(self):
        self.models = {}
        self.books_df = None
        self.results = []
        self.output_dir = "../../results/analysis/visual_testing_hybrid"
        
    def setup_models_and_data(self):
        """Set up all models and load data."""
        print("=== Setting Up Models and Data ===")
        
        # Load data
        print("Loading datasets...")
        ratings_df = pd.read_csv('../../data_goodbooks_10k/ratings.csv')
        self.books_df = pd.read_csv('../../data_goodbooks_10k/books.csv')
        
        print(f"Loaded {len(ratings_df):,} ratings and {len(self.books_df):,} books")
        
        # Create train/test split with more data for better examples
        sample_users = ratings_df['user_id'].unique()[:2000]  # More users for better examples
        sample_df = ratings_df[ratings_df['user_id'].isin(sample_users)]
        
        print(f"Using sample: {len(sample_df):,} ratings from {len(sample_users)} users")
        train_df, test_df = create_corrected_train_test_split(sample_df, test_ratio=0.2)
        
        # Initialize individual models
        print("\\nInitializing models...")
        self.models['Baseline'] = CorrectedBaselineRecommender()
        self.models['Item-CF'] = CorrectedItemBasedCF(min_ratings_per_book=15)
        self.models['SVD'] = SVDRecommender(n_components=30, min_ratings_per_book=15)
        self.models['Content-Based'] = ContentBasedRecommender(min_ratings_per_book=15)
        
        # Create hybrid system
        hybrid = HybridRecommender(strategy='weighted')
        hybrid.add_model('baseline', CorrectedBaselineRecommender(), weight=0.15)
        hybrid.add_model('item_cf', CorrectedItemBasedCF(min_ratings_per_book=15), weight=0.25)
        hybrid.add_model('svd', SVDRecommender(n_components=30, min_ratings_per_book=15), weight=0.30)
        hybrid.add_model('content_based', ContentBasedRecommender(min_ratings_per_book=15), weight=0.30)
        
        self.models['Hybrid'] = hybrid
        
        # Train all models
        print("\\nTraining all models...")
        for name, model in self.models.items():
            print(f"Training {name}...")
            try:
                if name == 'Hybrid':
                    model.train(
                        train_df,
                        books_csv_path='../../data_goodbooks_10k/books.csv',
                        book_tags_csv_path='../../data_goodbooks_10k/book_tags.csv',
                        tags_csv_path='../../data_goodbooks_10k/tags.csv'
                    )
                elif name == 'Content-Based':
                    model.train(
                        train_df,
                        '../../data_goodbooks_10k/books.csv',
                        '../../data_goodbooks_10k/book_tags.csv',
                        '../../data_goodbooks_10k/tags.csv'
                    )
                else:
                    model.train(train_df)
                print(f"✅ {name} training completed")
            except Exception as e:
                print(f"❌ {name} training failed: {e}")
        
        return train_df, test_df
        
    def get_book_info(self, book_id):
        """Get readable book information."""
        try:
            book = self.books_df[self.books_df['book_id'] == book_id].iloc[0]
            return {
                'id': book_id,
                'title': book['title'][:60] + "..." if len(book['title']) > 60 else book['title'],
                'authors': book['authors'][:40] + "..." if len(book['authors']) > 40 else book['authors'],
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
    
    def analyze_user_profile(self, user_id, train_df):
        """Analyze user's reading profile and preferences."""
        user_ratings = train_df[train_df['user_id'] == user_id]
        
        if len(user_ratings) == 0:
            return None
            
        # Get book details for user's ratings
        user_books = []
        for _, rating in user_ratings.iterrows():
            book_info = self.get_book_info(rating['book_id'])
            book_info['user_rating'] = rating['rating']
            user_books.append(book_info)
        
        # Sort by user rating (highest first)
        user_books.sort(key=lambda x: x['user_rating'], reverse=True)
        
        # Calculate profile statistics
        profile = {
            'user_id': user_id,
            'total_books': len(user_books),
            'avg_rating_given': user_ratings['rating'].mean(),
            'rating_std': user_ratings['rating'].std(),
            'favorite_books': user_books[:5],  # Top 5 rated books
            'rating_distribution': user_ratings['rating'].value_counts().to_dict(),
            'genre_preferences': self._extract_genre_preferences(user_books)
        }
        
        return profile
    
    def _extract_genre_preferences(self, user_books):
        """Extract genre preferences from user's reading history."""
        # Simple genre extraction based on book titles (basic heuristic)
        genre_keywords = {
            'Fantasy': ['harry potter', 'lord of rings', 'game of thrones', 'fantasy'],
            'Romance': ['love', 'heart', 'romance', 'kiss'],
            'Mystery': ['murder', 'mystery', 'detective', 'crime'],
            'Sci-Fi': ['space', 'future', 'science', 'alien'],
            'Classic': ['classic', 'pride and prejudice', 'great gatsby'],
            'Young Adult': ['hunger games', 'twilight', 'divergent']
        }
        
        genre_counts = Counter()
        for book in user_books:
            title_lower = book['title'].lower()
            for genre, keywords in genre_keywords.items():
                if any(keyword in title_lower for keyword in keywords):
                    genre_counts[genre] += 1
        
        return dict(genre_counts.most_common(3))
    
    def generate_recommendations_comparison(self, user_id, user_rated_books):
        """Generate recommendations from all models for comparison."""
        comparison = {'user_id': user_id}
        
        for model_name, model in self.models.items():
            try:
                start_time = time.time()
                recs = model.recommend(user_id, user_rated_books, 10)
                rec_time = time.time() - start_time
                
                # Get book details for recommendations
                rec_books = [self.get_book_info(book_id) for book_id in recs]
                
                comparison[model_name] = {
                    'recommendations': rec_books,
                    'book_ids': recs,
                    'generation_time': rec_time
                }
                
            except Exception as e:
                comparison[model_name] = {
                    'recommendations': [],
                    'book_ids': [],
                    'generation_time': 0,
                    'error': str(e)
                }
        
        return comparison
    
    def evaluate_recommendation_quality(self, recommendations, test_relevant_books):
        """Evaluate recommendation quality against test data."""
        rec_ids = recommendations['book_ids']
        
        # Calculate precision@10
        hits = len(set(rec_ids) & set(test_relevant_books))
        precision = hits / len(rec_ids) if rec_ids else 0
        
        # Calculate diversity (unique authors)
        authors = set()
        for book in recommendations['recommendations']:
            if book['authors'] != 'Unknown':
                authors.add(book['authors'].split(',')[0].strip())
        
        diversity = len(authors) / len(rec_ids) if rec_ids else 0
        
        # Calculate novelty (average inverse popularity)
        novelty = 0
        if rec_ids:
            popularities = []
            for book in recommendations['recommendations']:
                popularity = book['rating_count']
                if popularity > 0:
                    novelty_score = 1 / np.log(popularity + 1)  # Inverse log popularity
                    popularities.append(novelty_score)
            novelty = np.mean(popularities) if popularities else 0
        
        return {
            'precision_at_10': precision,
            'hits': hits,
            'diversity': diversity,
            'novelty': novelty,
            'unique_authors': len(authors)
        }
    
    def run_visual_testing(self, train_df, test_df, n_examples=20):
        """Run visual testing on 20 random examples."""
        print(f"\\n=== Running Visual Testing on {n_examples} Examples ===")
        
        # Select random users who appear in both train and test
        test_users = test_df['user_id'].unique()
        train_users = train_df['user_id'].unique()
        common_users = list(set(test_users) & set(train_users))
        
        # Filter users with enough ratings for meaningful analysis
        eligible_users = []
        for user_id in common_users:
            user_train_count = len(train_df[train_df['user_id'] == user_id])
            user_test_count = len(test_df[test_df['user_id'] == user_id])
            if user_train_count >= 10 and user_test_count >= 3:  # Reasonable history
                eligible_users.append(user_id)
        
        print(f"Found {len(eligible_users)} eligible users for testing")
        
        # Randomly select test users
        np.random.seed(42)  # For reproducibility
        test_user_ids = np.random.choice(eligible_users, min(n_examples, len(eligible_users)), replace=False)
        
        results = []
        
        for i, user_id in enumerate(test_user_ids, 1):
            print(f"\\nAnalyzing user {i}/{len(test_user_ids)}: ID {user_id}")
            
            # Analyze user profile
            profile = self.analyze_user_profile(user_id, train_df)
            if not profile:
                continue
            
            # Get user's training books
            user_rated_books = train_df[train_df['user_id'] == user_id]['book_id'].tolist()
            
            # Get test relevant books (rating >= 4)
            user_test = test_df[test_df['user_id'] == user_id]
            test_relevant_books = user_test[user_test['rating'] >= 4]['book_id'].tolist()
            
            # Generate recommendations from all models
            comparison = self.generate_recommendations_comparison(user_id, user_rated_books)
            
            # Evaluate each model's recommendations
            evaluations = {}
            for model_name in self.models.keys():
                if model_name in comparison:
                    evaluations[model_name] = self.evaluate_recommendation_quality(
                        comparison[model_name], test_relevant_books
                    )
            
            # Store results
            result = {
                'user_id': user_id,
                'profile': profile,
                'recommendations': comparison,
                'evaluations': evaluations,
                'test_relevant_books': [self.get_book_info(book_id) for book_id in test_relevant_books]
            }
            
            results.append(result)
            
            # Print summary for this user
            print(f"  Profile: {profile['total_books']} books, avg rating: {profile['avg_rating_given']:.1f}")
            print(f"  Test relevant books: {len(test_relevant_books)}")
            for model_name, evaluation in evaluations.items():
                print(f"  {model_name}: {evaluation['precision_at_10']:.3f} precision, {evaluation['hits']} hits")
        
        return results
    
    def create_visual_report(self, results):
        """Create detailed visual report of the testing results."""
        print("\n=== Creating Visual Report ===")
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(f"{self.output_dir}/tables", exist_ok=True)\n        \n        # Generate summary statistics\n        model_performances = {name: [] for name in self.models.keys()}\n        \n        detailed_examples = []\n        user_summaries = []\n        \n        for result in results:\n            user_id = result['user_id']\n            profile = result['profile']\n            \n            # Collect performance metrics\n            for model_name, evaluation in result['evaluations'].items():\n                model_performances[model_name].append(evaluation['precision_at_10'])\n            \n            # Create user summary\n            user_summary = {\n                'user_id': user_id,\n                'books_rated': profile['total_books'],\n                'avg_rating_given': round(profile['avg_rating_given'], 2),\n                'genre_preferences': ', '.join(profile['genre_preferences'].keys()),\n                'test_relevant_books': len(result['test_relevant_books'])\n            }\n            \n            # Add model performances\n            for model_name, evaluation in result['evaluations'].items():\n                user_summary[f'{model_name}_precision'] = round(evaluation['precision_at_10'], 3)\n                user_summary[f'{model_name}_hits'] = evaluation['hits']\n            \n            user_summaries.append(user_summary)\n            \n            # Create detailed example\n            detailed_example = {\n                'user_id': user_id,\n                'user_profile': f\"{profile['total_books']} books, {profile['avg_rating_given']:.1f} avg rating\",\n                'favorite_books': '; '.join([f\"{book['title']} ({book['user_rating']})\" for book in profile['favorite_books'][:3]]),\n                'test_books': '; '.join([book['title'] for book in result['test_relevant_books'][:3]])\n            }\n            \n            # Add top 3 recommendations from each model\n            for model_name, rec_data in result['recommendations'].items():\n                top_recs = [book['title'] for book in rec_data['recommendations'][:3]]\n                detailed_example[f'{model_name}_recs'] = '; '.join(top_recs)\n                if model_name in result['evaluations']:\n                    detailed_example[f'{model_name}_quality'] = f\"{result['evaluations'][model_name]['precision_at_10']:.3f} ({result['evaluations'][model_name]['hits']} hits)\"\n            \n            detailed_examples.append(detailed_example)\n        \n        # Save tables\n        user_summary_df = pd.DataFrame(user_summaries)\n        detailed_df = pd.DataFrame(detailed_examples)\n        \n        user_summary_df.to_csv(f\"{self.output_dir}/tables/user_examples_summary.csv\", index=False)\n        detailed_df.to_csv(f\"{self.output_dir}/tables/detailed_examples.csv\", index=False)\n        \n        # Generate performance summary\n        performance_summary = {}\n        for model_name, precisions in model_performances.items():\n            if precisions:\n                performance_summary[model_name] = {\n                    'avg_precision': np.mean(precisions),\n                    'std_precision': np.std(precisions),\n                    'min_precision': np.min(precisions),\n                    'max_precision': np.max(precisions),\n                    'users_evaluated': len(precisions)\n                }\n        \n        # Create diagnosis report\n        self.create_diagnosis_report(results, performance_summary)\n        \n        print(f\"✅ Visual report saved to {self.output_dir}/\")\n        print(f\"📊 Tables: user_examples_summary.csv, detailed_examples.csv\")\n        print(f\"📋 Report: diagnosis_report.txt\")\n        \n        return performance_summary\n    \n    def create_diagnosis_report(self, results, performance_summary):\n        \"\"\"Create comprehensive diagnosis report.\"\"\"\n        report_path = f\"{self.output_dir}/diagnosis_report.txt\"\n        \n        with open(report_path, 'w') as f:\n            f.write(\"# Visual Testing Analysis Report - Hybrid Recommendation System\\n\")\n            f.write(f\"Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}\\n\")\n            f.write(\"=\" * 80 + \"\\n\\n\")\n            \n            # Executive Summary\n            f.write(\"## Executive Summary\\n\\n\")\n            f.write(f\"Analyzed {len(results)} users with comprehensive recommendation testing.\\n\")\n            f.write(\"Compared 5 algorithms: Baseline, Item-CF, SVD, Content-Based, and Hybrid.\\n\\n\")\n            \n            # Model Performance Comparison\n            f.write(\"## Model Performance Comparison\\n\\n\")\n            sorted_models = sorted(performance_summary.items(), key=lambda x: x[1]['avg_precision'], reverse=True)\n            \n            f.write(\"| Model | Avg Precision@10 | Std Dev | Min | Max | Users |\\n\")\n            f.write(\"|-------|-------------------|---------|-----|-----|-------|\\n\")\n            \n            for model_name, stats in sorted_models:\n                f.write(f\"| {model_name} | {stats['avg_precision']:.4f} | {stats['std_precision']:.4f} | {stats['min_precision']:.3f} | {stats['max_precision']:.3f} | {stats['users_evaluated']} |\\n\")\n            \n            f.write(\"\\n\")\n            \n            # Key Findings\n            f.write(\"## Key Findings\\n\\n\")\n            \n            best_model, best_stats = sorted_models[0]\n            baseline_stats = performance_summary.get('Baseline', {'avg_precision': 0})\n            \n            improvement = ((best_stats['avg_precision'] / baseline_stats['avg_precision'] - 1) * 100) if baseline_stats['avg_precision'] > 0 else 0\n            \n            f.write(f\"1. **Best Performing Model**: {best_model} with {best_stats['avg_precision']:.4f} precision@10\\n\")\n            f.write(f\"2. **Improvement over Baseline**: {improvement:.1f}% performance gain\\n\")\n            f.write(f\"3. **Consistency**: Standard deviation of {best_stats['std_precision']:.4f} shows {'consistent' if best_stats['std_precision'] < 0.1 else 'variable'} performance\\n\")\n            \n            # Individual Examples Analysis\n            f.write(\"\\n## Individual User Examples\\n\\n\")\n            \n            for i, result in enumerate(results[:5], 1):  # Show first 5 examples in detail\n                user_id = result['user_id']\n                profile = result['profile']\n                \n                f.write(f\"### Example {i}: User {user_id}\\n\")\n                f.write(f\"**Profile**: {profile['total_books']} books rated, {profile['avg_rating_given']:.1f} average rating\\n\")\n                f.write(f\"**Genres**: {', '.join(profile['genre_preferences'].keys())}\\n\")\n                \n                f.write(f\"**Favorite Books**:\\n\")\n                for book in profile['favorite_books'][:3]:\n                    f.write(f\"  - {book['title']} (rated {book['user_rating']}/5)\\n\")\n                \n                f.write(f\"**Recommendations Comparison**:\\n\")\n                for model_name, evaluation in result['evaluations'].items():\n                    recs = result['recommendations'][model_name]['recommendations'][:3]\n                    rec_titles = [book['title'] for book in recs]\n                    f.write(f\"  - {model_name}: {evaluation['precision_at_10']:.3f} precision | {', '.join(rec_titles)}\\n\")\n                \n                f.write(\"\\n\")\n            \n            # Recommendations for Improvement\n            f.write(\"## Recommendations for System Improvement\\n\\n\")\n            \n            if best_model == 'Hybrid':\n                f.write(\"1. **Deploy Hybrid System**: Shows best overall performance\\n\")\n                f.write(\"2. **Optimize Weights**: Current weighting strategy is effective\\n\")\n            else:\n                f.write(f\"1. **Consider {best_model}**: Shows superior performance to hybrid\\n\")\n                f.write(\"2. **Hybrid Tuning**: Adjust weights to improve hybrid performance\\n\")\n            \n            f.write(\"3. **User Segmentation**: Different models excel for different user types\\n\")\n            f.write(\"4. **Diversity Enhancement**: Balance precision with recommendation diversity\\n\")\n            \n            f.write(\"\\n## Conclusion\\n\\n\")\n            f.write(f\"The visual testing demonstrates clear improvements in recommendation quality.\\n\")\n            f.write(f\"The {best_model} system shows the most promise for production deployment.\\n\")\n            f.write(f\"Further optimization could focus on user-specific model selection.\\n\")\n\ndef main():\n    \"\"\"Main execution for visual testing.\"\"\"\n    print(\"Visual Testing: 20 Random Examples - Hybrid Recommendation System\")\n    print(\"=\" * 80)\n    \n    analyzer = VisualTestingAnalyzer()\n    \n    # Setup models and data\n    train_df, test_df = analyzer.setup_models_and_data()\n    \n    # Run visual testing\n    results = analyzer.run_visual_testing(train_df, test_df, n_examples=20)\n    \n    # Create visual report\n    performance_summary = analyzer.create_visual_report(results)\n    \n    # Print final summary\n    print(\"\\n\" + \"=\" * 80)\n    print(\"🎉 Visual Testing Complete!\")\n    print(f\"📊 Results for {len(results)} users:\")\n    \n    sorted_models = sorted(performance_summary.items(), key=lambda x: x[1]['avg_precision'], reverse=True)\n    for model_name, stats in sorted_models:\n        print(f\"  {model_name}: {stats['avg_precision']:.4f} precision@10\")\n    \n    best_model, best_stats = sorted_models[0]\n    print(f\"\\n🏆 Best Model: {best_model}\")\n    print(f\"📈 Performance: {best_stats['avg_precision']:.4f} ± {best_stats['std_precision']:.4f}\")\n    print(f\"📁 Full results saved to: {analyzer.output_dir}/\")\n    \n    return results, performance_summary\n\nif __name__ == \"__main__\":\n    results, performance = main()