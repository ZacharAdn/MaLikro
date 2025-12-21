"""
Preference Matcher - Match extracted preferences to books in the dataset.
"""

from typing import Dict, List
import pandas as pd


class PreferenceMatcher:
    """Match user preferences (book titles, authors) to books in the dataset."""

    def __init__(self, mapper, recommender):
        """
        Initialize PreferenceMatcher.

        Args:
            mapper: BookMapper instance for searching books
            recommender: BookMatchRecommender instance for book info
        """
        self.mapper = mapper
        self.recommender = recommender

    def match_preferences(self, preferences: Dict[str, List[str]], limit: int = 5, include_similar: bool = True) -> List[Dict]:
        """
        Match extracted preferences to actual books in the dataset.

        Args:
            preferences: Dict with 'book_titles' and 'author_names' lists
            limit: Maximum number of books to return
            include_similar: If True and matched books < limit, add similar books

        Returns:
            List of book info dicts, max length = limit

        Examples:
            >>> preferences = {'book_titles': ['Dune'], 'author_names': ['Stephen King']}
            >>> matcher.match_preferences(preferences, limit=5)
            [{'book_id': 1, 'title': 'Dune', ...}, ...]
        """
        matched_books = []
        seen_book_ids = set()
        directly_matched_book_ids = []

        # Match book titles first (highest priority)
        book_titles = preferences.get('book_titles', [])
        for title in book_titles:
            books = self._match_book_titles([title])
            for book in books:
                if book['book_id'] not in seen_book_ids:
                    matched_books.append(book)
                    seen_book_ids.add(book['book_id'])
                    directly_matched_book_ids.append(book['book_id'])
                    if len(matched_books) >= limit:
                        return matched_books

        # Then match authors
        author_names = preferences.get('author_names', [])
        for author in author_names:
            books = self._match_authors([author])
            for book in books:
                if book['book_id'] not in seen_book_ids:
                    matched_books.append(book)
                    seen_book_ids.add(book['book_id'])
                    if len(matched_books) >= limit:
                        return matched_books

        # If we don't have enough books and include_similar is True, find similar books
        if include_similar and len(matched_books) < limit and directly_matched_book_ids:
            similar_books = self._find_similar_books(directly_matched_book_ids, limit - len(matched_books))
            for book in similar_books:
                if book['book_id'] not in seen_book_ids:
                    matched_books.append(book)
                    seen_book_ids.add(book['book_id'])
                    if len(matched_books) >= limit:
                        break

        return matched_books

    def _match_book_titles(self, titles: List[str]) -> List[Dict]:
        """
        Match book titles to books in dataset.

        Args:
            titles: List of book title strings

        Returns:
            List of book info dicts
        """
        matched_books = []

        for title in titles:
            if not title:
                continue

            # Use mapper's search functionality
            search_results = self.mapper.search_internal(title, limit=3)

            for result in search_results:
                book_info = self.recommender.get_book_info(result['book_id'])
                if book_info:
                    matched_books.append(book_info)

        return matched_books

    def _match_authors(self, authors: List[str]) -> List[Dict]:
        """
        Match author names to books in dataset.

        Args:
            authors: List of author name strings

        Returns:
            List of book info dicts (top-rated books by those authors)
        """
        matched_books = []

        if self.recommender.books_df is None:
            return matched_books

        for author in authors:
            if not author:
                continue

            # Normalize author name for comparison
            author_lower = author.lower()

            # Search for books by this author
            author_books = self.recommender.books_df[
                self.recommender.books_df['authors'].str.lower().str.contains(
                    author_lower,
                    na=False,
                    regex=False
                )
            ]

            if author_books.empty:
                continue

            # Get book IDs for these books
            book_ids = author_books['book_id'].tolist()

            # Get ratings for ranking
            books_with_ratings = []
            for book_id in book_ids:
                book_info = self.recommender.get_book_info(book_id)
                if book_info:
                    books_with_ratings.append(book_info)

            # Sort by average rating (descending)
            books_with_ratings.sort(
                key=lambda x: x.get('average_rating', 0),
                reverse=True
            )

            # Take top 3 books per author
            matched_books.extend(books_with_ratings[:3])

        return matched_books

    def _find_similar_books(self, book_ids: List[int], limit: int) -> List[Dict]:
        """
        Find books similar to the given book IDs using similarity matrix.

        Args:
            book_ids: List of book IDs to find similar books for
            limit: Maximum number of similar books to return

        Returns:
            List of similar book info dicts
        """
        if not hasattr(self.recommender, 'item_similarity_matrix') or self.recommender.item_similarity_matrix is None:
            return []

        similar_books = []
        seen_book_ids = set(book_ids)
        similarity_scores = {}

        # For each matched book, get similar books
        for book_id in book_ids:
            if book_id not in self.recommender.book_id_to_idx:
                continue

            book_idx = self.recommender.book_id_to_idx[book_id]
            sim_row = self.recommender.item_similarity_matrix[book_idx].toarray().flatten()

            # Aggregate similarity scores
            for idx, score in enumerate(sim_row):
                other_book_id = self.recommender.idx_to_book_id[idx]
                if other_book_id not in seen_book_ids and score > 0.1:
                    if other_book_id not in similarity_scores:
                        similarity_scores[other_book_id] = 0
                    similarity_scores[other_book_id] += score

        # Sort by similarity and get top books
        sorted_books = sorted(similarity_scores.items(), key=lambda x: x[1], reverse=True)

        for book_id, score in sorted_books[:limit]:
            book_info = self.recommender.get_book_info(book_id)
            if book_info:
                similar_books.append(book_info)

        return similar_books


if __name__ == "__main__":
    # Simple test
    from book_mapper import create_mapper
    from recommender import BookMatchRecommender
    from pathlib import Path

    # Initialize components
    data_path = Path(__file__).parent.parent / "data_goodbooks_10k"
    recommender = BookMatchRecommender(str(data_path))
    recommender.build_similarity_matrix()  # Build similarity matrix for _find_similar_books

    mapper = create_mapper(recommender.books_df)

    # Create matcher
    matcher = PreferenceMatcher(mapper, recommender)

    # Test cases with include_similar=True
    test_cases = [
        {
            'book_titles': ['The Old Man and the Sea', 'Anna Karenina'],
            'author_names': []
        },
        {
            'book_titles': ['Dune'],
            'author_names': []
        }
    ]

    for preferences in test_cases:
        print(f"\n{'='*60}")
        print(f"Preferences: {preferences}")
        matches = matcher.match_preferences(preferences, limit=5, include_similar=True)
        print(f"Found {len(matches)} total suggestions (including similar books):")
        for idx, book in enumerate(matches, 1):
            print(f"  {idx}. {book['title'][:50]} by {book['authors'][:30]}")
