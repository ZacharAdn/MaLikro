"""
Model Manager for Streamlit Demo App
Handles loading, caching, and management of all recommendation models
"""

import sys
import os
import pandas as pd
import numpy as np
import streamlit as st
import pickle
from typing import Dict, List, Tuple, Optional
import time

# Add project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

try:
    from code.models.corrected_implementation import (
        CorrectedBaselineRecommender,
        CorrectedItemBasedCF,
        SVDRecommender,
        NMFRecommender,
        create_corrected_train_test_split
    )
    from code.models.content_based_filtering_fixed import ContentBasedRecommender
    from code.models.hybrid_recommender import HybridRecommender
except ImportError as e:
    # Try alternative import paths
    try:
        sys.path.insert(0, os.path.join(project_root, 'code'))
        from models.corrected_implementation import (
            CorrectedBaselineRecommender,
            CorrectedItemBasedCF,
            SVDRecommender,
            NMFRecommender,
            create_corrected_train_test_split
        )
        from models.content_based_filtering_fixed import ContentBasedRecommender
        from models.hybrid_recommender import HybridRecommender
    except ImportError as e2:
        st.error(f"Failed to import models: {e2}")
        st.error("Please ensure you're running from the project root directory")
        st.stop()

class ModelManager:
    """Manages all recommendation models for the Streamlit demo."""
    
    def __init__(self):
        self.models = {}
        self.model_info = {
            'Baseline': {
                'name': 'Popularity-Based Baseline',
                'description': 'Recommends most popular books across all users',
                'color': '#FF8C00',  # Orange
                'emoji': '📊',
                'pros': ['Fast', 'No cold start problem', 'Good fallback'],
                'cons': ['No personalization', 'Popular bias', 'Low diversity']
            },
            'Item-CF': {
                'name': 'Item-Based Collaborative Filtering',
                'description': 'Recommends based on item similarity patterns',
                'color': '#DC143C',  # Red
                'emoji': '🔗',
                'pros': ['Explainable', 'Stable', 'Good for niche items'],
                'cons': ['Needs optimization', 'Sparsity issues', 'Cold start problem']
            },
            'SVD': {
                'name': 'SVD Matrix Factorization',
                'description': 'Uses latent factors to capture user preferences',
                'color': '#4682B4',  # Blue
                'emoji': '🏆',
                'pros': ['Best performance', 'Handles sparsity', 'Scalable'],
                'cons': ['Less explainable', 'Requires tuning', 'Memory intensive']
            },
            'NMF': {
                'name': 'Non-Negative Matrix Factorization',
                'description': 'Non-negative latent factors for interpretability',
                'color': '#9932CC',  # Purple
                'emoji': '🔍',
                'pros': ['Interpretable factors', 'Good for parts-based learning'],
                'cons': ['Slower convergence', 'Limited to non-negative']
            },
            'Content': {
                'name': 'Content-Based Filtering',
                'description': 'Recommends based on book metadata and content',
                'color': '#8A2BE2',  # BlueViolet
                'emoji': '📚',
                'pros': ['No cold start', 'Explainable', 'Genre-aware'],
                'cons': ['Limited diversity', 'Needs rich metadata', 'Overspecialization']
            },
            'Hybrid': {
                'name': 'Hybrid Recommendation System',
                'description': 'Combines all models with weighted voting',
                'color': '#228B22',  # Green
                'emoji': '🎯',
                'pros': ['Balanced approach', 'Consistent performance', 'Robust'],
                'cons': ['Complex tuning', 'Slower inference', 'Black box']
            }
        }
        
        self.performance_data = {
            'SVD': {'precision': 0.1650, 'std': 0.1352, 'rank': 1},
            'Hybrid': {'precision': 0.1350, 'std': 0.1236, 'rank': 2},
            'Baseline': {'precision': 0.0900, 'std': 0.0831, 'rank': 3},
            'Content': {'precision': 0.0450, 'std': 0.0589, 'rank': 4},
            'NMF': {'precision': 0.0300, 'std': 0.0400, 'rank': 5},  # Estimated
            'Item-CF': {'precision': 0.0000, 'std': 0.0000, 'rank': 6}
        }
        
        self.is_loaded = False
        self.train_df = None
        self.test_df = None
        
    @st.cache_data
    def load_data(_self):
        """Load and cache the dataset."""
        try:
            with st.spinner("Loading dataset..."):
                # Load data from project root
                data_path = os.path.join(project_root, 'data_goodbooks_10k')
                ratings_df = pd.read_csv(os.path.join(data_path, 'ratings.csv'))
                books_df = pd.read_csv(os.path.join(data_path, 'books.csv'))
                
                # Sample for demo (faster loading)
                sample_users = ratings_df['user_id'].unique()[:1000]
                sample_df = ratings_df[ratings_df['user_id'].isin(sample_users)]
                
                # Create train/test split
                train_df, test_df = create_corrected_train_test_split(sample_df)
                
                return train_df, test_df, books_df, sample_df
        except Exception as e:
            st.error(f"Failed to load data: {e}")
            return None, None, None, None
    
    @st.cache_resource
    def load_models(_self, train_df, books_df):
        """Load and train all models. Cached for performance."""
        models = {}
        
        with st.spinner("Training models..."):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Initialize models
            model_configs = [
                ('Baseline', CorrectedBaselineRecommender(), False),
                ('Item-CF', CorrectedItemBasedCF(min_ratings_per_book=20), False),
                ('SVD', SVDRecommender(n_components=30, min_ratings_per_book=20), False),
                ('NMF', NMFRecommender(n_components=25, min_ratings_per_book=20), False),
                ('Content', ContentBasedRecommender(min_ratings_per_book=20), True),
            ]
            
            for i, (name, model, needs_metadata) in enumerate(model_configs):
                try:
                    status_text.text(f"Training {name}...")
                    
                    if needs_metadata:
                        data_path = os.path.join(project_root, 'data_goodbooks_10k')
                        model.train(
                            train_df,
                            os.path.join(data_path, 'books.csv'),
                            os.path.join(data_path, 'book_tags.csv'),
                            os.path.join(data_path, 'tags.csv')
                        )
                    else:
                        model.train(train_df)
                    
                    models[name] = model
                    progress_bar.progress((i + 1) / (len(model_configs) + 1))
                    
                except Exception as e:
                    st.warning(f"Failed to train {name}: {e}")
                    models[name] = None
            
            # Create hybrid model
            status_text.text("Training Hybrid model...")
            try:
                hybrid = HybridRecommender(strategy='weighted')
                for name, model in models.items():
                    if model is not None:
                        weight = 0.3 if name == 'SVD' else 0.2
                        hybrid.add_model(name.lower(), model, weight=weight)
                
                # Train hybrid (will use already trained models)
                models['Hybrid'] = hybrid
                progress_bar.progress(1.0)
                status_text.text("✅ All models loaded successfully!")
                
            except Exception as e:
                st.warning(f"Failed to create hybrid model: {e}")
                models['Hybrid'] = None
            
            time.sleep(1)  # Brief pause to show completion
            progress_bar.empty()
            status_text.empty()
            
        return models
    
    def initialize(self):
        """Initialize the model manager."""
        if not self.is_loaded:
            # Load data
            self.train_df, self.test_df, self.books_df, self.sample_df = self.load_data()
            
            if self.train_df is not None:
                # Load models
                self.models = self.load_models(self.train_df, self.books_df)
                self.is_loaded = True
                st.success("✅ Model Manager initialized successfully!")
            else:
                st.error("❌ Failed to initialize Model Manager")
    
    def get_model(self, model_name: str):
        """Get a specific model."""
        if not self.is_loaded:
            self.initialize()
        return self.models.get(model_name)
    
    def get_all_models(self) -> Dict:
        """Get all loaded models."""
        if not self.is_loaded:
            self.initialize()
        return self.models
    
    def get_model_info(self, model_name: str) -> Dict:
        """Get information about a specific model."""
        return self.model_info.get(model_name, {})
    
    def get_model_performance(self, model_name: str) -> Dict:
        """Get performance metrics for a specific model."""
        return self.performance_data.get(model_name, {})
    
    def get_recommendations(self, model_name: str, user_id: int = None, 
                          user_rated_books: List[int] = None, 
                          n_recommendations: int = 10) -> List[Dict]:
        """Get recommendations from a specific model."""
        model = self.get_model(model_name)
        if model is None:
            return []
        
        try:
            # Get book IDs
            if user_rated_books is None:
                user_rated_books = []
            
            rec_ids = model.recommend(user_id, user_rated_books, n_recommendations)
            
            # Enrich with book information
            recommendations = []
            for book_id in rec_ids:
                book_info = self.get_book_info(book_id)
                if book_info:
                    recommendations.append(book_info)
            
            return recommendations
            
        except Exception as e:
            st.error(f"Failed to generate recommendations from {model_name}: {e}")
            return []
    
    def get_book_info(self, book_id: int) -> Optional[Dict]:
        """Get detailed information about a book."""
        if self.books_df is None:
            return None
        
        try:
            book = self.books_df[self.books_df['book_id'] == book_id].iloc[0]
            return {
                'id': book_id,
                'title': book['title'],
                'authors': book['authors'],
                'avg_rating': round(book['average_rating'], 2),
                'rating_count': int(book['ratings_count']),
                'publication_year': book.get('original_publication_year', 'Unknown'),
                'image_url': book.get('image_url', ''),
                'description': f"Average rating: {book['average_rating']:.1f}/5 from {book['ratings_count']:,} readers"
            }
        except:
            return {
                'id': book_id,
                'title': f'Book {book_id}',
                'authors': 'Unknown',
                'avg_rating': 0,
                'rating_count': 0,
                'publication_year': 'Unknown',
                'image_url': '',
                'description': 'Book information not available'
            }
    
    def get_user_profile(self, user_id: int) -> Optional[Dict]:
        """Get user profile information."""
        if self.train_df is None:
            return None
        
        user_ratings = self.train_df[self.train_df['user_id'] == user_id]
        if len(user_ratings) == 0:
            return None
        
        # Get user's top rated books
        top_books = user_ratings.nlargest(5, 'rating')
        favorite_books = []
        for _, row in top_books.iterrows():
            book_info = self.get_book_info(row['book_id'])
            if book_info:
                book_info['user_rating'] = row['rating']
                favorite_books.append(book_info)
        
        return {
            'user_id': user_id,
            'total_ratings': len(user_ratings),
            'avg_rating': round(user_ratings['rating'].mean(), 1),
            'rating_std': round(user_ratings['rating'].std(), 1),
            'favorite_books': favorite_books,
            'rated_books': user_ratings['book_id'].tolist()
        }
    
    def get_available_users(self, limit: int = 50) -> List[int]:
        """Get list of available users for demo."""
        if self.train_df is None:
            return []
        
        # Get users with sufficient ratings for good demos
        user_counts = self.train_df['user_id'].value_counts()
        eligible_users = user_counts[user_counts >= 10].index[:limit]
        return list(eligible_users)
    
    def compare_models(self, user_id: int = None, user_rated_books: List[int] = None, 
                      n_recommendations: int = 5) -> Dict:
        """Compare recommendations from all models for a user."""
        comparisons = {}
        
        for model_name in self.models.keys():
            if self.models[model_name] is not None:
                recs = self.get_recommendations(model_name, user_id, user_rated_books, n_recommendations)
                comparisons[model_name] = recs
        
        return comparisons