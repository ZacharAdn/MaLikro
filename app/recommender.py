#!/usr/bin/env python3
"""
Simplified recommendation engine for BookMatch app.
Adapted from corrected_implementation.py for cold-start scenarios.
"""

import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
import os
from pathlib import Path

class BookMatchRecommender:
    """
    Simplified recommender for cold-start scenarios.
    Given a list of books a user likes, recommend similar books.
    """

    def __init__(self, data_path=None):
        self.ratings_df = None
        self.books_df = None
        self.item_similarity_matrix = None
        self.book_id_to_idx = {}
        self.idx_to_book_id = {}
        self.book_means = {}
        self.book_popularity = {}
        self.all_books = []

        if data_path:
            self.load_data(data_path)

    def load_data(self, data_path):
        """Load ratings and books data."""
        print(f"Loading data from {data_path}...")

        # Load ratings
        ratings_path = Path(data_path) / "ratings.csv"
        self.ratings_df = pd.read_csv(ratings_path)
        print(f"Loaded {len(self.ratings_df):,} ratings")

        # Load books
        books_path = Path(data_path) / "books.csv"
        self.books_df = pd.read_csv(books_path)
        print(f"Loaded {len(self.books_df):,} books")

        # Calculate book statistics
        self.book_means = self.ratings_df.groupby('book_id')['rating'].mean().to_dict()
        self.book_popularity = self.ratings_df['book_id'].value_counts().to_dict()

    def build_similarity_matrix(self, min_ratings=20):
        """Build item-item similarity matrix."""
        print("Building item similarity matrix...")

        # Filter books with enough ratings
        book_counts = self.ratings_df['book_id'].value_counts()
        valid_books = book_counts[book_counts >= min_ratings].index

        filtered_df = self.ratings_df[self.ratings_df['book_id'].isin(valid_books)].copy()
        print(f"Using {len(valid_books):,} books with >= {min_ratings} ratings")

        # Create mappings
        unique_books = sorted(filtered_df['book_id'].unique())
        self.book_id_to_idx = {book_id: idx for idx, book_id in enumerate(unique_books)}
        self.idx_to_book_id = {idx: book_id for book_id, idx in self.book_id_to_idx.items()}
        self.all_books = unique_books

        # Create user-item matrix
        user_indices = filtered_df['user_id'].map(lambda x: hash(x) % 100000)  # Simple hash
        book_indices = filtered_df['book_id'].map(self.book_id_to_idx)
        ratings = filtered_df['rating'].values

        n_users = user_indices.max() + 1
        n_books = len(unique_books)

        user_item_matrix = csr_matrix(
            (ratings, (user_indices, book_indices)),
            shape=(n_users, n_books)
        )

        # Compute item-item similarity
        print("Computing cosine similarity...")
        self.item_similarity_matrix = cosine_similarity(user_item_matrix.T, dense_output=False)
        print(f"✓ Similarity matrix built: {self.item_similarity_matrix.shape}")

    def get_book_info(self, book_id):
        """Get book metadata."""
        book_row = self.books_df[self.books_df['book_id'] == book_id]
        if len(book_row) == 0:
            return None

        book = book_row.iloc[0]
        return {
            'book_id': book_id,
            'title': book.get('title', 'Unknown'),
            'authors': book.get('authors', 'Unknown'),
            'average_rating': self.book_means.get(book_id, 0),
            'ratings_count': self.book_popularity.get(book_id, 0),
            'image_url': book.get('image_url', ''),
            'isbn': book.get('isbn', ''),
            'isbn13': book.get('isbn13', '')
        }

    def recommend_cold_start(self, liked_book_ids, n_recommendations=20, min_similarity=0.1):
        """
        Recommend books based on a list of books the user likes.
        This is for cold-start scenarios where we don't know the user.

        Args:
            liked_book_ids: List of book IDs the user likes
            n_recommendations: Number of recommendations to return
            min_similarity: Minimum similarity threshold

        Returns:
            List of dicts with book info and recommendation score
        """
        if not liked_book_ids:
            # Return popular books
            return self._get_popular_books(n_recommendations)

        # Filter out books not in our dataset
        valid_liked_books = [bid for bid in liked_book_ids if bid in self.book_id_to_idx]

        if not valid_liked_books:
            print("No valid books found in dataset, returning popular books")
            return self._get_popular_books(n_recommendations)

        print(f"Generating recommendations based on {len(valid_liked_books)} books...")

        # Get indices of liked books
        liked_indices = [self.book_id_to_idx[bid] for bid in valid_liked_books]

        # Calculate similarity scores for all books
        similarity_scores = np.zeros(len(self.all_books))

        for liked_idx in liked_indices:
            # Get similarity row for this liked book
            sim_row = self.item_similarity_matrix[liked_idx].toarray().flatten()
            similarity_scores += sim_row

        # Average the similarities
        similarity_scores /= len(liked_indices)

        # Get candidate books (exclude already liked books)
        liked_set = set(valid_liked_books)
        candidates = []

        for idx, score in enumerate(similarity_scores):
            book_id = self.idx_to_book_id[idx]

            # Skip if already liked or similarity too low
            if book_id in liked_set or score < min_similarity:
                continue

            candidates.append({
                'book_id': book_id,
                'similarity_score': score,
                'avg_rating': self.book_means.get(book_id, 0),
                'popularity': self.book_popularity.get(book_id, 0)
            })

        # Sort by similarity score and rating
        candidates.sort(key=lambda x: (x['similarity_score'], x['avg_rating']), reverse=True)

        # Get top N recommendations with full book info
        recommendations = []
        for candidate in candidates[:n_recommendations]:
            book_info = self.get_book_info(candidate['book_id'])
            if book_info:
                book_info['similarity_score'] = candidate['similarity_score']
                book_info['explanation'] = self._generate_explanation(
                    candidate['book_id'],
                    valid_liked_books
                )
                recommendations.append(book_info)

        print(f"✓ Generated {len(recommendations)} recommendations")
        return recommendations

    def _get_popular_books(self, n=20):
        """Get popular highly-rated books as fallback."""
        # Combine rating and popularity
        scored_books = []
        for book_id in self.all_books:
            avg_rating = self.book_means.get(book_id, 0)
            popularity = self.book_popularity.get(book_id, 0)

            # Weighted score: rating is more important, but popularity counts
            score = avg_rating * 0.7 + (min(popularity, 10000) / 10000) * 0.3 * 5
            scored_books.append((book_id, score))

        scored_books.sort(key=lambda x: x[1], reverse=True)

        recommendations = []
        for book_id, score in scored_books[:n]:
            book_info = self.get_book_info(book_id)
            if book_info:
                book_info['similarity_score'] = score / 5  # Normalize to 0-1
                book_info['explanation'] = "Highly rated by the community"
                recommendations.append(book_info)

        return recommendations

    def _generate_explanation(self, recommended_book_id, liked_book_ids):
        """Generate human-readable explanation for recommendation."""
        # Find which liked book is most similar
        if recommended_book_id not in self.book_id_to_idx:
            return "Popular book in your preferred genres"

        rec_idx = self.book_id_to_idx[recommended_book_id]

        best_similarity = 0
        best_liked_book = None

        for liked_id in liked_book_ids:
            if liked_id not in self.book_id_to_idx:
                continue
            liked_idx = self.book_id_to_idx[liked_id]
            similarity = self.item_similarity_matrix[rec_idx, liked_idx]

            if similarity > best_similarity:
                best_similarity = similarity
                best_liked_book = liked_id

        if best_liked_book:
            liked_info = self.get_book_info(best_liked_book)
            if liked_info:
                return f"Readers who loved \"{liked_info['title']}\" also loved this"

        return "Similar to books you selected"

    def search_books(self, query, limit=10):
        """Search for books by title or author."""
        if not query:
            return []

        query = query.lower()
        matches = []

        for _, book in self.books_df.iterrows():
            title = str(book.get('title', '')).lower()
            authors = str(book.get('authors', '')).lower()

            if query in title or query in authors:
                book_info = self.get_book_info(book['book_id'])
                if book_info:
                    matches.append(book_info)

            if len(matches) >= limit:
                break

        return matches


# Global instance (will be loaded once)
_recommender_instance = None

def get_recommender(data_path=None):
    """Get or create recommender instance."""
    global _recommender_instance

    if _recommender_instance is None:
        if data_path is None:
            # Default path
            data_path = Path(__file__).parent.parent / "data_goodbooks_10k"

        _recommender_instance = BookMatchRecommender(data_path)
        _recommender_instance.build_similarity_matrix()

    return _recommender_instance
