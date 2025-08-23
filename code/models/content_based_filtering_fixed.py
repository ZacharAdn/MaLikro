#!/usr/bin/env python3
"""
Content-Based Filtering for Book Recommendations.
Uses book metadata (authors, titles, tags) to calculate content similarity.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
import time
import re

class ContentBasedRecommender:
    """Content-based recommender using book metadata."""
    
    def __init__(self, min_ratings_per_book=10):
        self.min_ratings_per_book = min_ratings_per_book
        self.content_similarity_matrix = None
        self.book_id_to_idx = {}
        self.idx_to_book_id = {}
        self.books_df = None
        self.all_books = []
        self.book_features = None
        self.tfidf_vectorizer = None
        
    def load_book_metadata(self, books_csv_path, book_tags_csv_path=None, tags_csv_path=None):
        """Load and process book metadata."""
        print("Loading book metadata...")
        
        # Load books data
        self.books_df = pd.read_csv(books_csv_path)
        print(f"Loaded {len(self.books_df)} books")
        
        # Clean and process text fields
        self.books_df = self.books_df.fillna('')
        
        # Process authors (handle multiple authors)
        self.books_df['processed_authors'] = self.books_df['authors'].apply(self._process_authors)
        
        # Process titles
        self.books_df['processed_title'] = self.books_df['title'].apply(self._clean_text)
        self.books_df['processed_original_title'] = self.books_df['original_title'].apply(self._clean_text)
        
        # Load tags if provided
        if book_tags_csv_path and tags_csv_path:
            try:
                book_tags_df = pd.read_csv(book_tags_csv_path)
                tags_df = pd.read_csv(tags_csv_path)
                
                # Get content-relevant tags (filter out status tags)
                content_tags = self._filter_content_tags(tags_df)
                
                # Process book tags
                book_content_tags = book_tags_df[book_tags_df['tag_id'].isin(content_tags['tag_id'])]
                book_content_tags = book_content_tags.merge(content_tags, on='tag_id')
                
                # Aggregate tags per book
                book_tags_grouped = book_content_tags.groupby('goodreads_book_id')['tag_name'].apply(
                    lambda x: ' '.join(x.astype(str))
                ).reset_index()
                
                # Merge with books data
                self.books_df = self.books_df.merge(
                    book_tags_grouped, 
                    left_on='goodreads_book_id', 
                    right_on='goodreads_book_id', 
                    how='left'
                )
                self.books_df['tag_name'] = self.books_df['tag_name'].fillna('')
                
                print(f"Loaded tags for {len(book_tags_grouped)} books")
                
            except Exception as e:
                print(f"Warning: Could not load tags - {e}")
                self.books_df['tag_name'] = ''
        else:
            self.books_df['tag_name'] = ''
        
        # Create combined content features
        self.books_df['content_features'] = (
            self.books_df['processed_authors'] + ' ' +
            self.books_df['processed_title'] + ' ' +
            self.books_df['processed_original_title'] + ' ' +
            self.books_df['tag_name']
        ).apply(self._clean_text)
        
        print("✓ Book metadata processed")
        
    def _process_authors(self, authors_str):
        """Process author names for better matching."""
        if pd.isna(authors_str) or authors_str == '':
            return ''
        
        # Split multiple authors and clean names
        authors = re.split(r'[,&]', str(authors_str))
        processed_authors = []
        
        for author in authors:
            # Remove common prefixes/suffixes and clean
            author = re.sub(r'\b(Jr\.|Sr\.|Dr\.|Prof\.)\b', '', author)
            author = re.sub(r'[^a-zA-Z\s]', '', author)
            author = ' '.join(author.split())
            if author.strip():
                processed_authors.append(author.strip().lower())
        
        return ' '.join(processed_authors)
    
    def _clean_text(self, text):
        """Clean and normalize text."""
        if pd.isna(text) or text == '':
            return ''
        
        # Convert to string and lowercase
        text = str(text).lower()
        
        # Remove special characters, keep only alphanumeric and spaces
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def _filter_content_tags(self, tags_df):
        """Filter tags to keep only content-relevant ones."""
        # Define patterns for content tags (genres, themes, etc.)
        content_patterns = [
            r'fiction', r'fantasy', r'romance', r'mystery', r'thriller',
            r'science', r'historical', r'horror', r'adventure', r'biography',
            r'memoir', r'philosophy', r'religion', r'poetry', r'drama',
            r'crime', r'detective', r'magic', r'love', r'war', r'family',
            r'friendship', r'coming-of-age', r'dystopian', r'utopian',
            r'contemporary', r'classic', r'literary', r'humor', r'comedy',
            r'action', r'suspense', r'paranormal', r'supernatural',
            r'realistic', r'historical-fiction', r'urban-fantasy'
        ]
        
        # Status/personal tags to exclude
        exclude_patterns = [
            r'to-read', r'currently-reading', r'read', r'owned', r'library',
            r'kindle', r'audiobook', r'paperback', r'hardcover', r'ebook',
            r'borrowed', r'buy', r'wish', r'want', r'need', r'shelf',
            r'collection', r'series-\d+', r'book-\d+', r'page-\d+',
            r'year-\d+', r'rating-\d+', r'star'
        ]
        
        # Filter content tags
        content_mask = tags_df['tag_name'].str.contains(
            '|'.join(content_patterns), case=False, na=False
        )
        
        exclude_mask = tags_df['tag_name'].str.contains(
            '|'.join(exclude_patterns), case=False, na=False
        )
        
        content_tags = tags_df[content_mask & ~exclude_mask]
        
        print(f"Found {len(content_tags)} content-relevant tags out of {len(tags_df)} total tags")
        
        return content_tags
    
    def train(self, ratings_df, books_csv_path, book_tags_csv_path=None, tags_csv_path=None):
        """Train content-based model."""
        print("Training Content-Based Recommender...")
        start_time = time.time()
        
        # Load metadata
        self.load_book_metadata(books_csv_path, book_tags_csv_path, tags_csv_path)
        
        # Filter books with sufficient ratings
        book_counts = ratings_df['book_id'].value_counts()
        valid_books = book_counts[book_counts >= self.min_ratings_per_book].index
        
        # Filter books that exist in both ratings and metadata
        valid_books_in_metadata = self.books_df[self.books_df['book_id'].isin(valid_books)]
        
        print(f"Using {len(valid_books_in_metadata)} books with sufficient ratings and metadata")
        
        # Create mappings
        self.all_books = sorted(valid_books_in_metadata['book_id'].tolist())
        self.book_id_to_idx = {book_id: idx for idx, book_id in enumerate(self.all_books)}
        self.idx_to_book_id = {idx: book_id for book_id, idx in self.book_id_to_idx.items()}
        
        # Get content features for valid books
        book_features_df = valid_books_in_metadata.set_index('book_id').loc[self.all_books]
        content_features = book_features_df['content_features'].tolist()
        
        # Create TF-IDF vectors
        print("Computing TF-IDF vectors...")
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8
        )
        
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(content_features)
        
        # Compute content similarity matrix
        print("Computing content similarity matrix...")
        self.content_similarity_matrix = cosine_similarity(tfidf_matrix)
        
        # Store features for debugging
        self.book_features = book_features_df
        
        training_time = time.time() - start_time
        print(f"✓ Content-based training completed in {training_time:.2f}s")
        print(f"✓ Feature vocabulary size: {len(self.tfidf_vectorizer.vocabulary_)}")
        
    def get_similar_books(self, book_id, n_similar=10):
        """Get books similar to given book based on content."""
        if book_id not in self.book_id_to_idx:
            return []
        
        book_idx = self.book_id_to_idx[book_id]
        similarities = self.content_similarity_matrix[book_idx]
        
        # Get most similar books (excluding the book itself)
        similar_indices = np.argsort(similarities)[::-1][1:n_similar+1]
        similar_books = [self.idx_to_book_id[idx] for idx in similar_indices]
        
        return similar_books
    
    def recommend(self, user_id, user_rated_books, n_recommendations=10):
        """Generate content-based recommendations."""
        if len(user_rated_books) == 0:
            # Return popular books if no history
            return self.all_books[:n_recommendations]
        
        # Get books similar to user's rated books
        candidate_scores = {}
        
        for rated_book in user_rated_books:
            if rated_book in self.book_id_to_idx:
                similar_books = self.get_similar_books(rated_book, n_similar=20)
                
                # Add similarity scores for candidates
                book_idx = self.book_id_to_idx[rated_book]
                for similar_book in similar_books:
                    if similar_book not in set(user_rated_books):
                        similar_idx = self.book_id_to_idx[similar_book]
                        similarity = self.content_similarity_matrix[book_idx, similar_idx]
                        
                        if similar_book in candidate_scores:
                            candidate_scores[similar_book] += similarity
                        else:
                            candidate_scores[similar_book] = similarity
        
        # Sort by aggregated similarity score
        sorted_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
        recommendations = [book_id for book_id, _ in sorted_candidates[:n_recommendations]]
        
        # Fill with popular books if not enough recommendations
        if len(recommendations) < n_recommendations:
            popular_books = [book_id for book_id in self.all_books if book_id not in set(user_rated_books + recommendations)]
            recommendations.extend(popular_books[:n_recommendations - len(recommendations)])
        
        return recommendations[:n_recommendations]
    
    def explain_recommendation(self, recommended_book_id, user_rated_books, top_features=5):
        """Explain why a book was recommended based on content similarity."""
        if recommended_book_id not in self.book_id_to_idx:
            return "Book not found in content model"
        
        recommended_idx = self.book_id_to_idx[recommended_book_id]
        
        # Find most similar books from user's history
        similarities = []
        for rated_book in user_rated_books:
            if rated_book in self.book_id_to_idx:
                rated_idx = self.book_id_to_idx[rated_book]
                similarity = self.content_similarity_matrix[recommended_idx, rated_idx]
                similarities.append((rated_book, similarity))
        
        if not similarities:
            return "No content similarity found"
        
        # Find most similar book from history
        most_similar_book, max_similarity = max(similarities, key=lambda x: x[1])
        
        # Get book information
        rec_book_info = self.book_features.loc[recommended_book_id]
        sim_book_info = self.book_features.loc[most_similar_book]
        
        explanation = f"Recommended because it's similar to '{sim_book_info['title']}' " + \
                     f"(similarity: {max_similarity:.3f}).\n" + \
                     f"Similar features: {rec_book_info['processed_authors']}, " + \
                     f"genre tags: {rec_book_info['tag_name'][:100]}..."
        
        return explanation

def test_content_based_filtering():
    """Test the content-based filtering implementation."""
    print("=== Testing Content-Based Filtering ===")
    
    # Load sample data
    ratings_df = pd.read_csv('../../data_goodbooks_10k/ratings.csv')
    
    # Initialize and train model
    content_model = ContentBasedRecommender(min_ratings_per_book=20)
    content_model.train(
        ratings_df,
        '../../data_goodbooks_10k/books.csv',
        '../../data_goodbooks_10k/book_tags.csv',
        '../../data_goodbooks_10k/tags.csv'
    )
    
    # Test recommendations
    sample_user_books = [1, 2, 3]  # Sample rated books
    recommendations = content_model.recommend(None, sample_user_books, 5)
    
    print(f"\nSample recommendations: {recommendations}")
    
    # Test explanation
    if recommendations:
        explanation = content_model.explain_recommendation(recommendations[0], sample_user_books)
        print(f"\nExplanation: {explanation}")
    
    print("✓ Content-based filtering test completed")
    
    return content_model

if __name__ == "__main__":
    test_content_based_filtering()