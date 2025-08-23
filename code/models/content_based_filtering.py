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
                processed_authors.append(author.strip().lower())\n        \n        return ' '.join(processed_authors)\n    \n    def _clean_text(self, text):\n        \"\"\"Clean and normalize text.\"\"\"\n        if pd.isna(text) or text == '':\n            return ''\n        \n        # Convert to string and lowercase\n        text = str(text).lower()\n        \n        # Remove special characters, keep only alphanumeric and spaces\n        text = re.sub(r'[^a-zA-Z0-9\\s]', ' ', text)\n        \n        # Remove extra whitespace\n        text = ' '.join(text.split())\n        \n        return text\n    \n    def _filter_content_tags(self, tags_df):\n        \"\"\"Filter tags to keep only content-relevant ones.\"\"\"\n        # Define patterns for content tags (genres, themes, etc.)\n        content_patterns = [\n            r'fiction', r'fantasy', r'romance', r'mystery', r'thriller',\n            r'science', r'historical', r'horror', r'adventure', r'biography',\n            r'memoir', r'philosophy', r'religion', r'poetry', r'drama',\n            r'crime', r'detective', r'magic', r'love', r'war', r'family',\n            r'friendship', r'coming-of-age', r'dystopian', r'utopian',\n            r'contemporary', r'classic', r'literary', r'humor', r'comedy',\n            r'action', r'suspense', r'paranormal', r'supernatural',\n            r'realistic', r'historical-fiction', r'urban-fantasy'\n        ]\n        \n        # Status/personal tags to exclude\n        exclude_patterns = [\n            r'to-read', r'currently-reading', r'read', r'owned', r'library',\n            r'kindle', r'audiobook', r'paperback', r'hardcover', r'ebook',\n            r'borrowed', r'buy', r'wish', r'want', r'need', r'shelf',\n            r'collection', r'series-\\d+', r'book-\\d+', r'page-\\d+',\n            r'year-\\d+', r'rating-\\d+', r'star'\n        ]\n        \n        # Filter content tags\n        content_mask = tags_df['tag_name'].str.contains(\n            '|'.join(content_patterns), case=False, na=False\n        )\n        \n        exclude_mask = tags_df['tag_name'].str.contains(\n            '|'.join(exclude_patterns), case=False, na=False\n        )\n        \n        content_tags = tags_df[content_mask & ~exclude_mask]\n        \n        print(f\"Found {len(content_tags)} content-relevant tags out of {len(tags_df)} total tags\")\n        \n        return content_tags\n    \n    def train(self, ratings_df, books_csv_path, book_tags_csv_path=None, tags_csv_path=None):\n        \"\"\"Train content-based model.\"\"\"\n        print(\"Training Content-Based Recommender...\")\n        start_time = time.time()\n        \n        # Load metadata\n        self.load_book_metadata(books_csv_path, book_tags_csv_path, tags_csv_path)\n        \n        # Filter books with sufficient ratings\n        book_counts = ratings_df['book_id'].value_counts()\n        valid_books = book_counts[book_counts >= self.min_ratings_per_book].index\n        \n        # Filter books that exist in both ratings and metadata\n        valid_books_in_metadata = self.books_df[self.books_df['book_id'].isin(valid_books)]\n        \n        print(f\"Using {len(valid_books_in_metadata)} books with sufficient ratings and metadata\")\n        \n        # Create mappings\n        self.all_books = sorted(valid_books_in_metadata['book_id'].tolist())\n        self.book_id_to_idx = {book_id: idx for idx, book_id in enumerate(self.all_books)}\n        self.idx_to_book_id = {idx: book_id for book_id, idx in self.book_id_to_idx.items()}\n        \n        # Get content features for valid books\n        book_features_df = valid_books_in_metadata.set_index('book_id').loc[self.all_books]\n        content_features = book_features_df['content_features'].tolist()\n        \n        # Create TF-IDF vectors\n        print(\"Computing TF-IDF vectors...\")\n        self.tfidf_vectorizer = TfidfVectorizer(\n            max_features=5000,\n            stop_words='english',\n            ngram_range=(1, 2),\n            min_df=2,\n            max_df=0.8\n        )\n        \n        tfidf_matrix = self.tfidf_vectorizer.fit_transform(content_features)\n        \n        # Compute content similarity matrix\n        print(\"Computing content similarity matrix...\")\n        self.content_similarity_matrix = cosine_similarity(tfidf_matrix)\n        \n        # Store features for debugging\n        self.book_features = book_features_df\n        \n        training_time = time.time() - start_time\n        print(f\"✓ Content-based training completed in {training_time:.2f}s\")\n        print(f\"✓ Feature vocabulary size: {len(self.tfidf_vectorizer.vocabulary_)}\")\n        \n    def get_similar_books(self, book_id, n_similar=10):\n        \"\"\"Get books similar to given book based on content.\"\"\"\n        if book_id not in self.book_id_to_idx:\n            return []\n        \n        book_idx = self.book_id_to_idx[book_id]\n        similarities = self.content_similarity_matrix[book_idx]\n        \n        # Get most similar books (excluding the book itself)\n        similar_indices = np.argsort(similarities)[::-1][1:n_similar+1]\n        similar_books = [self.idx_to_book_id[idx] for idx in similar_indices]\n        \n        return similar_books\n    \n    def recommend(self, user_id, user_rated_books, n_recommendations=10):\n        \"\"\"Generate content-based recommendations.\"\"\"\n        if len(user_rated_books) == 0:\n            # Return popular books if no history\n            return self.all_books[:n_recommendations]\n        \n        # Get books similar to user's rated books\n        candidate_scores = {}\n        \n        for rated_book in user_rated_books:\n            if rated_book in self.book_id_to_idx:\n                similar_books = self.get_similar_books(rated_book, n_similar=20)\n                \n                # Add similarity scores for candidates\n                book_idx = self.book_id_to_idx[rated_book]\n                for similar_book in similar_books:\n                    if similar_book not in set(user_rated_books):\n                        similar_idx = self.book_id_to_idx[similar_book]\n                        similarity = self.content_similarity_matrix[book_idx, similar_idx]\n                        \n                        if similar_book in candidate_scores:\n                            candidate_scores[similar_book] += similarity\n                        else:\n                            candidate_scores[similar_book] = similarity\n        \n        # Sort by aggregated similarity score\n        sorted_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)\n        recommendations = [book_id for book_id, _ in sorted_candidates[:n_recommendations]]\n        \n        # Fill with popular books if not enough recommendations\n        if len(recommendations) < n_recommendations:\n            popular_books = [book_id for book_id in self.all_books if book_id not in set(user_rated_books + recommendations)]\n            recommendations.extend(popular_books[:n_recommendations - len(recommendations)])\n        \n        return recommendations[:n_recommendations]\n    \n    def explain_recommendation(self, recommended_book_id, user_rated_books, top_features=5):\n        \"\"\"Explain why a book was recommended based on content similarity.\"\"\"\n        if recommended_book_id not in self.book_id_to_idx:\n            return \"Book not found in content model\"\n        \n        recommended_idx = self.book_id_to_idx[recommended_book_id]\n        \n        # Find most similar books from user's history\n        similarities = []\n        for rated_book in user_rated_books:\n            if rated_book in self.book_id_to_idx:\n                rated_idx = self.book_id_to_idx[rated_book]\n                similarity = self.content_similarity_matrix[recommended_idx, rated_idx]\n                similarities.append((rated_book, similarity))\n        \n        if not similarities:\n            return \"No content similarity found\"\n        \n        # Find most similar book from history\n        most_similar_book, max_similarity = max(similarities, key=lambda x: x[1])\n        \n        # Get book information\n        rec_book_info = self.book_features.loc[recommended_book_id]\n        sim_book_info = self.book_features.loc[most_similar_book]\n        \n        explanation = f\"Recommended because it's similar to '{sim_book_info['title']}' \" +\\\n                     f\"(similarity: {max_similarity:.3f}).\\n\" +\\\n                     f\"Similar features: {rec_book_info['processed_authors']}, \" +\\\n                     f\"genre tags: {rec_book_info['tag_name'][:100]}...\"\n        \n        return explanation

def test_content_based_filtering():
    \"\"\"Test the content-based filtering implementation.\"\"\"\n    print(\"=== Testing Content-Based Filtering ===\")\n    \n    # Load sample data\n    ratings_df = pd.read_csv('../../data_goodbooks_10k/ratings.csv')\n    \n    # Initialize and train model\n    content_model = ContentBasedRecommender(min_ratings_per_book=20)\n    content_model.train(\n        ratings_df,\n        '../../data_goodbooks_10k/books.csv',\n        '../../data_goodbooks_10k/book_tags.csv',\n        '../../data_goodbooks_10k/tags.csv'\n    )\n    \n    # Test recommendations\n    sample_user_books = [1, 2, 3]  # Sample rated books\n    recommendations = content_model.recommend(None, sample_user_books, 5)\n    \n    print(f\"\\nSample recommendations: {recommendations}\")\n    \n    # Test explanation\n    if recommendations:\n        explanation = content_model.explain_recommendation(recommendations[0], sample_user_books)\n        print(f\"\\nExplanation: {explanation}\")\n    \n    print(\"✓ Content-based filtering test completed\")\n    \n    return content_model

if __name__ == \"__main__\":\n    test_content_based_filtering()