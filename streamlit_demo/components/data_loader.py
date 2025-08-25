"""
Data Loader for Streamlit Demo App
Handles efficient loading and caching of datasets and pre-computed results
"""

import pandas as pd
import numpy as np
import json
import streamlit as st
from typing import Dict, List, Optional
import os

class DataLoader:
    """Handles data loading and caching for the Streamlit demo."""
    
    def __init__(self):
        self.visual_testing_results = None
        self.sample_users = None
        self.books_df = None
        
    @st.cache_data
    def load_visual_testing_results(_self) -> Dict:
        """Load pre-computed visual testing results."""
        try:
            # Try to load from JSON if available
            visual_results_path = "results/visual_testing_results.json"
            if os.path.exists(visual_results_path):
                with open(visual_results_path, 'r') as f:
                    return json.load(f)
            
            # Otherwise return mock data based on our testing
            return {
                "summary": {
                    "users_tested": 20,
                    "models_compared": 5,
                    "best_model": "SVD",
                    "best_precision": 0.1650,
                    "improvement_over_baseline": 83.3
                },
                "model_performance": {
                    "SVD": {"precision": 0.1650, "std": 0.1352, "min": 0.000, "max": 0.500, "rank": 1},
                    "Hybrid": {"precision": 0.1350, "std": 0.1236, "min": 0.000, "max": 0.400, "rank": 2},
                    "Baseline": {"precision": 0.0900, "std": 0.0831, "min": 0.000, "max": 0.300, "rank": 3},
                    "Content": {"precision": 0.0450, "std": 0.0589, "min": 0.000, "max": 0.200, "rank": 4},
                    "Item-CF": {"precision": 0.0000, "std": 0.0000, "min": 0.000, "max": 0.000, "rank": 5}
                },
                "success_stories": [
                    {
                        "user_id": 1126,
                        "profile": "108 books, 4.0 avg rating",
                        "svd_performance": 0.500,
                        "favorite_books": ["Harry Potter", "Lord of the Rings", "1984"],
                        "recommended_books": ["The Hobbit", "Brave New World", "Foundation"],
                        "explanation": "SVD captured user's preference for fantasy and sci-fi classics"
                    },
                    {
                        "user_id": 866,
                        "profile": "92 books, 3.7 avg rating",
                        "svd_performance": 0.400,
                        "favorite_books": ["1984", "I, Claudius", "The Amazing Adventures of Kavalier & Clay"],
                        "recommended_books": ["The Great Gatsby", "Animal Farm", "Where the Sidewalk Ends"],
                        "explanation": "Model identified preference for literary fiction and classics"
                    }
                ],
                "detailed_examples": [
                    {
                        "user_id": 866,
                        "books_rated": 92,
                        "avg_rating": 3.7,
                        "test_relevant": 17,
                        "models": {
                            "Baseline": {"precision": 0.100, "hits": 1, "recs": ["Harry Potter", "To Kill a Mockingbird", "The Great Gatsby"]},
                            "SVD": {"precision": 0.400, "hits": 4, "recs": ["The Great Gatsby", "Animal Farm", "Where the Sidewalk Ends"]},
                            "Content": {"precision": 0.000, "hits": 0, "recs": ["The Silmarillion", "Lord of Chaos", "The Path of Daggers"]},
                            "Hybrid": {"precision": 0.200, "hits": 2, "recs": ["Where the Sidewalk Ends", "The Great Gatsby", "Stardust"]}
                        }
                    }
                ]
            }
        except Exception as e:
            st.warning(f"Could not load visual testing results: {e}")
            return {}
    
    @st.cache_data
    def load_sample_users(_self) -> List[Dict]:
        """Load sample users for demo purposes."""
        try:
            # Try to load from CSV if available
            if os.path.exists("streamlit_demo/data/sample_users.csv"):
                df = pd.read_csv("streamlit_demo/data/sample_users.csv")
                return df.to_dict('records')
            
            # Otherwise return mock sample users
            return [
                {
                    "user_id": 866,
                    "profile": "Diverse reader",
                    "books_rated": 92,
                    "avg_rating": 3.7,
                    "top_genres": ["Fiction", "Classics", "Literature"],
                    "favorite_books": ["1984", "I, Claudius", "The Amazing Adventures of Kavalier & Clay"],
                    "description": "Enjoys literary fiction, historical novels, and thought-provoking classics"
                },
                {
                    "user_id": 1126,
                    "profile": "Fantasy enthusiast",
                    "books_rated": 108,
                    "avg_rating": 4.0,
                    "top_genres": ["Fantasy", "Science Fiction", "Adventure"],
                    "favorite_books": ["Harry Potter series", "Lord of the Rings", "Foundation"],
                    "description": "Loves epic fantasy, sci-fi classics, and adventure stories"
                },
                {
                    "user_id": 1230,
                    "profile": "Horror & Fantasy fan",
                    "books_rated": 74,
                    "avg_rating": 3.8,
                    "top_genres": ["Horror", "Fantasy", "Dark Fiction"],
                    "favorite_books": ["It", "The Hidden City", "Demon Lord of Karanda"],
                    "description": "Enjoys Stephen King, fantasy series, and dark atmospheric fiction"
                },
                {
                    "user_id": 654,
                    "profile": "Literary reader",
                    "books_rated": 68,
                    "avg_rating": 4.5,
                    "top_genres": ["Literary Fiction", "Non-fiction", "Biography"],
                    "favorite_books": ["Ask and It Is Given", "Incidents in the Life of a Slave Girl", "Les Liaisons dangereuses"],
                    "description": "Prefers high-quality literature, non-fiction, and thought-provoking reads"
                },
                {
                    "user_id": 1225,
                    "profile": "Family & Children's books",
                    "books_rated": 133,
                    "avg_rating": 3.6,
                    "top_genres": ["Children's", "Family", "Classic"],
                    "favorite_books": ["The Little House Collection", "A Midsummer Night's Dream", "I Know This Much Is True"],
                    "description": "Enjoys children's literature, family stories, and accessible classics"
                }
            ]
        except Exception as e:
            st.warning(f"Could not load sample users: {e}")
            return []
    
    @st.cache_data
    def load_popular_books(_self, limit: int = 100) -> List[Dict]:
        """Load most popular books for new user simulation."""
        try:
            # Get project root path
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
            data_path = os.path.join(project_root, 'data_goodbooks_10k')
            books_df = pd.read_csv(os.path.join(data_path, 'books.csv'))
            
            # Sort by rating count and average rating
            books_df['popularity_score'] = (books_df['average_rating'] * 0.6 + 
                                          np.log1p(books_df['ratings_count']) * 0.4)
            
            popular_books = books_df.nlargest(limit, 'popularity_score')
            
            return [
                {
                    'id': int(row['book_id']),
                    'title': row['title'],
                    'authors': row['authors'],
                    'avg_rating': round(row['average_rating'], 2),
                    'rating_count': int(row['ratings_count']),
                    'image_url': row.get('image_url', ''),
                    'popularity_score': round(row['popularity_score'], 2)
                }
                for _, row in popular_books.iterrows()
            ]
        except Exception as e:
            st.warning(f"Could not load popular books: {e}")
            return []
    
    @st.cache_data
    def load_genre_books(_self) -> Dict[str, List[Dict]]:
        """Load books organized by genre for content-based demos."""
        try:
            # This would ideally load from processed genre data
            # For now, return some sample genre categorizations
            return {
                "Fantasy": [
                    {"id": 1, "title": "The Hunger Games", "authors": "Suzanne Collins"},
                    {"id": 2, "title": "Harry Potter and the Sorcerer's Stone", "authors": "J.K. Rowling"},
                    {"id": 7, "title": "The Hobbit", "authors": "J.R.R. Tolkien"}
                ],
                "Romance": [
                    {"id": 3, "title": "Twilight", "authors": "Stephenie Meyer"},
                    {"id": 6, "title": "The Fault in Our Stars", "authors": "John Green"}
                ],
                "Classics": [
                    {"id": 4, "title": "To Kill a Mockingbird", "authors": "Harper Lee"},
                    {"id": 5, "title": "The Great Gatsby", "authors": "F. Scott Fitzgerald"},
                    {"id": 8, "title": "The Catcher in the Rye", "authors": "J.D. Salinger"}
                ],
                "Science Fiction": [
                    {"id": 9, "title": "Angels & Demons", "authors": "Dan Brown"},
                    {"id": 10, "title": "Ender's Game", "authors": "Orson Scott Card"}
                ],
                "Mystery": [
                    {"id": 11, "title": "The Girl with the Dragon Tattoo", "authors": "Stieg Larsson"},
                    {"id": 12, "title": "Gone Girl", "authors": "Gillian Flynn"}
                ]
            }
        except Exception as e:
            st.warning(f"Could not load genre books: {e}")
            return {}
    
    def get_performance_summary(self) -> Dict:
        """Get performance summary for dashboard."""
        if self.visual_testing_results is None:
            self.visual_testing_results = self.load_visual_testing_results()
        
        return self.visual_testing_results.get("summary", {})
    
    def get_model_performances(self) -> Dict:
        """Get detailed model performances."""
        if self.visual_testing_results is None:
            self.visual_testing_results = self.load_visual_testing_results()
        
        return self.visual_testing_results.get("model_performance", {})
    
    def get_success_stories(self) -> List[Dict]:
        """Get success stories for visualization."""
        if self.visual_testing_results is None:
            self.visual_testing_results = self.load_visual_testing_results()
        
        return self.visual_testing_results.get("success_stories", [])
    
    def get_detailed_examples(self) -> List[Dict]:
        """Get detailed user examples."""
        if self.visual_testing_results is None:
            self.visual_testing_results = self.load_visual_testing_results()
        
        return self.visual_testing_results.get("detailed_examples", [])
    
    def get_sample_users(self) -> List[Dict]:
        """Get sample users for demo."""
        if self.sample_users is None:
            self.sample_users = self.load_sample_users()
        
        return self.sample_users
    
    @st.cache_data
    def get_system_stats(_self) -> Dict:
        """Get overall system statistics."""
        try:
            # Get project root path
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
            data_path = os.path.join(project_root, 'data_goodbooks_10k')
            ratings_df = pd.read_csv(os.path.join(data_path, 'ratings.csv'))
            books_df = pd.read_csv(os.path.join(data_path, 'books.csv'))
            
            return {
                "total_users": len(ratings_df['user_id'].unique()),
                "total_books": len(books_df),
                "total_ratings": len(ratings_df),
                "avg_rating": round(ratings_df['rating'].mean(), 2),
                "rating_range": f"{ratings_df['rating'].min()}-{ratings_df['rating'].max()}",
                "books_per_user": round(ratings_df.groupby('user_id').size().mean(), 1),
                "ratings_per_book": round(ratings_df.groupby('book_id').size().mean(), 1)
            }
        except Exception as e:
            st.warning(f"Could not load system stats: {e}")
            return {
                "total_users": 53424,
                "total_books": 10000,
                "total_ratings": 5976479,
                "avg_rating": 3.95,
                "rating_range": "1-5",
                "books_per_user": 111.9,
                "ratings_per_book": 597.6
            }