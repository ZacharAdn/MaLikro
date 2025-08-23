#!/usr/bin/env python3
"""
Hybrid Recommendation System combining collaborative filtering and content-based approaches.
Implements multiple hybridization strategies: weighted, mixed, and switching.
"""

import pandas as pd
import numpy as np
from collections import defaultdict, Counter
import time

class HybridRecommender:
    """
    Hybrid recommender that combines multiple recommendation algorithms.
    Supports weighted, mixed, and switching hybridization strategies.
    """
    
    def __init__(self, strategy='weighted'):
        """
        Initialize hybrid recommender.
        
        Args:
            strategy: 'weighted', 'mixed', 'switching', or 'cascade'
        """
        self.strategy = strategy
        self.models = {}
        self.model_weights = {}
        self.trained = False
        self.all_books = []
        
    def add_model(self, name, model, weight=1.0):
        """Add a model to the hybrid system."""
        self.models[name] = model
        self.model_weights[name] = weight
        print(f"Added model '{name}' with weight {weight}")
        
    def set_weights(self, weights_dict):
        """Set or update model weights."""
        for name, weight in weights_dict.items():
            if name in self.models:
                self.model_weights[name] = weight
                print(f"Updated weight for '{name}': {weight}")
            else:
                print(f"Warning: Model '{name}' not found")
    
    def train(self, ratings_df, **kwargs):
        """Train all component models."""
        print("Training Hybrid Recommender...")
        start_time = time.time()
        
        # Collect all books from all models after training
        all_book_sets = []
        
        for name, model in self.models.items():
            print(f"\nTraining {name} model...")
            try:
                # Pass appropriate arguments to each model
                if hasattr(model, 'train'):
                    if 'books_csv_path' in kwargs and hasattr(model, 'load_book_metadata'):
                        # Content-based model
                        model.train(
                            ratings_df, 
                            kwargs.get('books_csv_path'),
                            kwargs.get('book_tags_csv_path'),
                            kwargs.get('tags_csv_path')
                        )
                    else:
                        # Collaborative filtering model
                        model.train(ratings_df)
                    
                    # Collect books from this model
                    if hasattr(model, 'all_books'):
                        all_book_sets.append(set(model.all_books))
                    
                    print(f"✓ {name} training completed")
                else:
                    print(f"Warning: Model {name} has no train method")
            except Exception as e:
                print(f"Error training {name}: {e}")
        
        # Find common books across all models
        if all_book_sets:
            self.all_books = sorted(list(set.intersection(*all_book_sets)))
            print(f"Common books across all models: {len(self.all_books)}")
        else:
            print("Warning: No books found from models")
        
        training_time = time.time() - start_time
        self.trained = True
        print(f"\n✓ Hybrid training completed in {training_time:.2f}s")
        print(f"✓ Available models: {list(self.models.keys())}")
        
    def _weighted_recommendations(self, user_id, user_rated_books, n_recommendations=10):
        """Generate recommendations using weighted combination."""
        candidate_scores = defaultdict(float)
        total_weight = 0
        
        for name, model in self.models.items():
            weight = self.model_weights[name]
            try:
                # Get recommendations from this model
                model_recs = model.recommend(user_id, user_rated_books, n_recommendations * 2)
                
                # Assign scores based on rank (higher rank = higher score)
                for rank, book_id in enumerate(model_recs):
                    if book_id not in set(user_rated_books):
                        score = (len(model_recs) - rank) / len(model_recs)  # Normalized rank score
                        candidate_scores[book_id] += weight * score
                
                total_weight += weight
                
            except Exception as e:
                print(f"Error getting recommendations from {name}: {e}")
                continue
        
        # Normalize scores and sort
        if total_weight > 0:
            for book_id in candidate_scores:
                candidate_scores[book_id] /= total_weight
        
        # Sort by score and return top N
        sorted_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
        return [book_id for book_id, _ in sorted_candidates[:n_recommendations]]
    
    def _mixed_recommendations(self, user_id, user_rated_books, n_recommendations=10):
        """Generate recommendations by mixing results from different models."""
        all_recommendations = []
        
        # Get recommendations from each model
        model_recs = {}
        for name, model in self.models.items():
            try:
                recs = model.recommend(user_id, user_rated_books, n_recommendations)
                model_recs[name] = recs
            except Exception as e:
                print(f"Error getting recommendations from {name}: {e}")
                model_recs[name] = []
        
        # Interleave recommendations
        max_len = max(len(recs) for recs in model_recs.values()) if model_recs else 0
        
        for i in range(max_len):
            for name in self.models.keys():
                if i < len(model_recs.get(name, [])):
                    book_id = model_recs[name][i]
                    if book_id not in all_recommendations and book_id not in set(user_rated_books):
                        all_recommendations.append(book_id)
                        if len(all_recommendations) >= n_recommendations:
                            break
            if len(all_recommendations) >= n_recommendations:
                break
        
        return all_recommendations[:n_recommendations]
    
    def _switching_recommendations(self, user_id, user_rated_books, n_recommendations=10):
        """Switch between models based on user profile characteristics."""
        # Simple switching logic: use content-based for users with few ratings,
        # collaborative filtering for users with many ratings
        
        threshold_ratings = 20
        
        if len(user_rated_books) < threshold_ratings:
            # Use content-based for new users
            preferred_models = ['content_based', 'baseline']
        else:
            # Use collaborative filtering for experienced users
            preferred_models = ['item_cf', 'svd', 'nmf', 'baseline']
        
        # Try models in order of preference
        for model_name in preferred_models:
            if model_name in self.models:
                try:
                    recommendations = self.models[model_name].recommend(
                        user_id, user_rated_books, n_recommendations
                    )
                    if recommendations:  # If model returns recommendations, use them
                        return recommendations
                except Exception as e:
                    print(f"Error with {model_name}: {e}")
                    continue
        
        # Fallback to any available model
        for name, model in self.models.items():
            try:
                return model.recommend(user_id, user_rated_books, n_recommendations)
            except:
                continue
        
        return []
    
    def _cascade_recommendations(self, user_id, user_rated_books, n_recommendations=10):
        """Generate recommendations using cascade approach."""
        recommendations = []
        remaining_slots = n_recommendations
        
        # Model priority order (can be customized)
        model_priority = ['item_cf', 'svd', 'content_based', 'nmf', 'baseline']
        
        for model_name in model_priority:
            if model_name in self.models and remaining_slots > 0:
                try:
                    # Get recommendations from this model
                    model_recs = self.models[model_name].recommend(
                        user_id, user_rated_books, remaining_slots * 2
                    )
                    
                    # Add new recommendations not already selected
                    for book_id in model_recs:
                        if (book_id not in recommendations and 
                            book_id not in set(user_rated_books) and 
                            remaining_slots > 0):
                            recommendations.append(book_id)
                            remaining_slots -= 1
                    
                except Exception as e:
                    print(f"Error with cascade model {model_name}: {e}")
                    continue
        
        return recommendations
    
    def recommend(self, user_id, user_rated_books, n_recommendations=10):
        """Generate hybrid recommendations based on the selected strategy."""
        if not self.trained:
            raise ValueError("Hybrid recommender must be trained first")
        
        if not self.models:
            raise ValueError("No models added to hybrid recommender")
        
        if self.strategy == 'weighted':
            return self._weighted_recommendations(user_id, user_rated_books, n_recommendations)
        elif self.strategy == 'mixed':
            return self._mixed_recommendations(user_id, user_rated_books, n_recommendations)
        elif self.strategy == 'switching':
            return self._switching_recommendations(user_id, user_rated_books, n_recommendations)
        elif self.strategy == 'cascade':
            return self._cascade_recommendations(user_id, user_rated_books, n_recommendations)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
    
    def explain_recommendation(self, recommended_book_id, user_id, user_rated_books):
        """Explain hybrid recommendation by showing contribution from each model."""
        explanations = {}
        
        for name, model in self.models.items():
            try:
                if hasattr(model, 'explain_recommendation'):
                    explanation = model.explain_recommendation(recommended_book_id, user_rated_books)
                    explanations[name] = explanation
                else:
                    # Simple explanation based on whether model would recommend this book
                    model_recs = model.recommend(user_id, user_rated_books, 20)
                    if recommended_book_id in model_recs:
                        rank = model_recs.index(recommended_book_id) + 1
                        explanations[name] = f"Ranked #{rank} by {name} model"
                    else:
                        explanations[name] = f"Not recommended by {name} model"
            except Exception as e:
                explanations[name] = f"Error explaining with {name}: {e}"
        
        hybrid_explanation = f"Hybrid recommendation ({self.strategy} strategy):\n"
        for name, explanation in explanations.items():
            weight = self.model_weights.get(name, 1.0)
            hybrid_explanation += f"- {name} (weight: {weight}): {explanation}\n"
        
        return hybrid_explanation
    
    def evaluate_components(self, test_users, train_df, test_df, n_recommendations=10):
        """Evaluate individual model components for analysis."""
        component_results = {}
        
        for name, model in self.models.items():
            print(f"Evaluating {name} component...")
            precisions = []
            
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
                    # Get recommendations
                    recommendations = model.recommend(user_id, user_rated_books, n_recommendations)
                    
                    # Calculate precision
                    hits = len(set(recommendations) & relevant_books)
                    precision = hits / n_recommendations
                    precisions.append(precision)
                    
                except Exception as e:
                    continue
            
            component_results[name] = {
                'precision': np.mean(precisions) if precisions else 0,
                'evaluations': len(precisions)
            }
        
        return component_results

def test_hybrid_recommender():
    """Test the hybrid recommendation system."""
    print("=== Testing Hybrid Recommender ===")
    
    # This would normally import the actual models
    # For testing, we'll create mock models
    class MockModel:
        def __init__(self, name):
            self.name = name
            self.all_books = list(range(1, 101))  # Mock books 1-100
            
        def train(self, ratings_df):
            print(f"Training {self.name}...")
            
        def recommend(self, user_id, user_rated_books, n_recommendations=10):
            # Simple mock: return books not in user's history
            available_books = [b for b in self.all_books if b not in set(user_rated_books)]
            return available_books[:n_recommendations]
    
    # Create hybrid system
    hybrid = HybridRecommender(strategy='weighted')
    
    # Add mock models
    hybrid.add_model('collaborative', MockModel('Collaborative'), weight=0.6)
    hybrid.add_model('content', MockModel('Content'), weight=0.4)
    
    # Create mock data
    mock_ratings = pd.DataFrame({
        'user_id': [1, 1, 2, 2],
        'book_id': [1, 2, 1, 3],
        'rating': [5, 4, 3, 5]
    })
    
    # Train hybrid system
    hybrid.train(mock_ratings)
    
    # Test recommendations
    test_user_books = [1, 2]
    recommendations = hybrid.recommend(1, test_user_books, 5)
    
    print(f"\nHybrid recommendations: {recommendations}")
    
    # Test explanation
    if recommendations:
        explanation = hybrid.explain_recommendation(recommendations[0], 1, test_user_books)
        print(f"\nExplanation:\n{explanation}")
    
    print("✓ Hybrid recommender test completed")
    
    return hybrid

if __name__ == "__main__":
    test_hybrid_recommender()