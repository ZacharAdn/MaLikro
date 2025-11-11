#!/usr/bin/env python3
"""
Book mapping utilities to connect external book searches to internal dataset.
Uses fuzzy matching on title + author to find matches in goodbooks-10k.
"""

from typing import Optional, List, Dict, Tuple
from difflib import SequenceMatcher
import re


class BookMapper:
    """Maps external book data to internal goodbooks-10k dataset."""

    def __init__(self, books_df):
        """
        Initialize with books dataframe.

        Args:
            books_df: pandas DataFrame with goodbooks-10k books
        """
        self.books_df = books_df
        # Pre-process for faster matching
        self._build_search_index()

    def _build_search_index(self):
        """Build normalized search index for faster matching."""
        self.search_index = []

        for idx, book in self.books_df.iterrows():
            normalized = {
                'book_id': book['book_id'],
                'title_norm': self._normalize_string(book.get('title', '')),
                'authors_norm': self._normalize_string(book.get('authors', '')),
                'title_orig': book.get('title', ''),
                'authors_orig': book.get('authors', '')
            }
            self.search_index.append(normalized)

        print(f"Built search index with {len(self.search_index)} books")

    @staticmethod
    def _normalize_string(s: str) -> str:
        """Normalize string for matching (lowercase, remove punctuation)."""
        s = str(s).lower()
        # Remove punctuation and extra spaces
        s = re.sub(r'[^\w\s]', ' ', s)
        s = re.sub(r'\s+', ' ', s)
        return s.strip()

    def _similarity_score(self, str1: str, str2: str) -> float:
        """Calculate similarity score between two strings (0-1)."""
        return SequenceMatcher(None, str1, str2).ratio()

    def find_match(self, title: str, author: str, min_score: float = 0.7) -> Optional[int]:
        """
        Find best matching book_id from internal dataset.

        Args:
            title: Book title
            author: Author name
            min_score: Minimum similarity score (0-1)

        Returns:
            book_id if match found, None otherwise
        """
        title_norm = self._normalize_string(title)
        author_norm = self._normalize_string(author)

        best_score = 0
        best_book_id = None

        for book in self.search_index:
            # Calculate title similarity
            title_sim = self._similarity_score(title_norm, book['title_norm'])

            # Calculate author similarity
            author_sim = self._similarity_score(author_norm, book['authors_norm'])

            # Combined score (title is more important)
            combined_score = title_sim * 0.7 + author_sim * 0.3

            if combined_score > best_score:
                best_score = combined_score
                best_book_id = book['book_id']

        if best_score >= min_score:
            return best_book_id

        return None

    def batch_match(self, books: List[Dict], min_score: float = 0.7) -> List[Tuple[Dict, Optional[int]]]:
        """
        Match multiple books at once.

        Args:
            books: List of book dicts with 'title' and 'authors' fields
            min_score: Minimum similarity score

        Returns:
            List of (book_dict, book_id) tuples
        """
        results = []

        for book in books:
            title = book.get('title', '')
            authors = book.get('authors', '')
            book_id = self.find_match(title, authors, min_score)
            results.append((book, book_id))

        return results

    def search_internal(self, query: str, limit: int = 10) -> List[Dict]:
        """
        Search internal dataset directly.

        Args:
            query: Search query
            limit: Max results

        Returns:
            List of matching books with metadata
        """
        query_norm = self._normalize_string(query)
        matches = []

        for book in self.search_index:
            # Check if query matches title or author
            title_match = query_norm in book['title_norm']
            author_match = query_norm in book['authors_norm']

            if title_match or author_match:
                matches.append({
                    'book_id': book['book_id'],
                    'title': book['title_orig'],
                    'authors': book['authors_orig']
                })

            if len(matches) >= limit:
                break

        return matches


def create_mapper(books_df):
    """Create BookMapper instance."""
    return BookMapper(books_df)
